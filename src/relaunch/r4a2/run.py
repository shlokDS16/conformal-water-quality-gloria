"""R4A2 run (PREREG_R4_A2.md; G1_DECISION s.3). Transported-residual conformal (TRC) and all baselines on paired GLORIA-Sentinel-2 match-ups.

Usage (from the project root):
  python -m src.relaunch.r4a2.run --input sen2cor --protocol loose --scheme random --reps 20 --jobs 6 --targets Chla,TSS --out dev_sen2cor_v0
  python -m src.relaunch.r4a2.run --input acolite --acolite-file <pixel table> --out acolite       (ONLY after the prereg SHA is frozen)
  python -m src.relaunch.r4a2.run --input aquacorr --out aquacorr_dev_v0

Resumable per (target, repetition, fold): results/relaunch_r4a2/<out>/reps/<protocol>_<scheme>/<target>_r<rep>_f<fold>.pkl.
Inputs: sen2cor (pair_table_v0.csv; development), acolite (a pixel table joined by GLORIA_ID; see load_pairs), aquacorr (3-band large-n replicate).
"""
from __future__ import annotations

import argparse, json, pickle, time
from functools import lru_cache
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from src import config
from src.conformal.core import conformal_quantile, group_subsample
from src.models.lgbm import LGBM_PARAMS, lgbm_matrix
from src.relaunch.methods import SoftOWT, mondrian_quantile
from src.relaunch.r4.run import free_gb
from src.relaunch.r4a2.qmodel import TransportQ, lowbo_lambda

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results" / "relaunch_r4a2"
PAIRS = ROOT / "results" / "relaunch_pilot_v0" / "pair_table_v0.csv"
GLORIA = ROOT / "data" / "processed" / "gloria.parquet"
ALPHA = 0.1
NAUG = 10
K = 10
MS = (10, 20, 40)
NDRAW = 10
BANDS6 = [f"B{k}" for k in range(1, 7)]
TID = {"Chla": 0, "TSS": 1}
NJ_LGB = 1
BASE_FIXED = dict(deterministic=True, force_col_wise=True, verbose=-1)
SIGMA_PARAMS = dict(LGBM_PARAMS, n_estimators=300, num_leaves=15, min_child_samples=30)
HOLD_REGIONS = ["Oceania", "North America", "Europe"]


def wait_ok(need_gb=4.0, poll=60):
    while free_gb() < need_gb:
        print(f"waiting {poll}s: free RAM {free_gb():.1f} GB (need {need_gb})", flush=True); time.sleep(poll)


# ------------------------------------------------------------------------------------------------------ data
def load_pairs(inp: str, acolite_file: str | None = None, acolite_rhow: bool = False) -> pd.DataFrame:
    """Standardised pair table. Columns: GLORIA_ID, wb, scene, lag, region, region_ho, ctr, strict_flag, nvalid, cvb3, y_Chla, y_TSS, ins_B1..B6, sat_B1..B6.
    sen2cor: sat from pair_table_v0.csv (Rrs = rho/pi already). acolite: --acolite-file is a csv/parquet with GLORIA_ID and either sat_msi_B1..B6 or
    acolite_B1..B6 (remote-sensing reflectance; with --acolite-rhow the values are rhow and are divided by pi), optional n_valid, lag_h, cv_B3, scene_id."""
    p = pd.read_csv(PAIRS)
    g = pd.read_parquet(GLORIA, columns=["GLORIA_ID", "region", "Dataset_ID"])
    p = p.merge(g.drop_duplicates("GLORIA_ID"), on="GLORIA_ID", how="left")
    d = pd.DataFrame({"GLORIA_ID": p["GLORIA_ID"], "wb": p["wb_group"], "scene": p["scene_id"], "lag": p["adt"], "region": p["region"], "ctr": p["Dataset_ID"],
                      "strict_flag": p["strict"].astype(bool), "nvalid": np.where(p["all_valid"], 9.0, np.nan), "cvb3": np.nan,
                      "y_Chla": p["log10_Chla"], "y_TSS": p["log10_TSS"]})
    d["region_ho"] = np.where(d["region"].isin(HOLD_REGIONS), d["region"], "other")
    for k in range(1, 7):
        d[f"ins_B{k}"] = p[f"ins_msi_B{k}"].to_numpy()
        d[f"sat_B{k}"] = p[f"sat_msi_B{k}"].to_numpy()
    if inp == "acolite":
        a = pd.read_parquet(acolite_file) if str(acolite_file).endswith(".parquet") else pd.read_csv(acolite_file)
        a = a.drop_duplicates("GLORIA_ID").set_index("GLORIA_ID")
        d = d[d["GLORIA_ID"].isin(a.index)].reset_index(drop=True)
        for k in range(1, 7):
            col = f"acolite_B{k}" if f"acolite_B{k}" in a.columns else f"sat_msi_B{k}"
            v = a.loc[d["GLORIA_ID"], col].to_numpy(float)
            d[f"sat_B{k}"] = v / np.pi if acolite_rhow else v
        for src, dst in (("n_valid", "nvalid"), ("lag_h", "lag"), ("cv_B3", "cvb3")):
            if src in a.columns:
                d[dst] = a.loc[d["GLORIA_ID"], src].to_numpy(float)
        if "scene_id" in a.columns:
            d["scene"] = a.loc[d["GLORIA_ID"], "scene_id"].to_numpy()
    elif inp != "sen2cor":
        raise ValueError(inp)
    pos = np.all([d[f"{s}_B{k}"] > 0 for s in ("ins", "sat") for k in range(1, 7)], axis=0)
    d.attrs["n_dropped_nonpositive"] = int((~pos).sum())
    return d[pos].reset_index(drop=True)


def protocol_mask(d: pd.DataFrame, protocol: str, inp: str) -> np.ndarray:
    """loose: lag <= 24 h and (ACOLITE) >= 5 of 9 valid pixels. strict: lag <= 3 h and (ACOLITE) 9/9 valid and CV(B3) <= 0.15.
    Sen2Cor development: only the time lag and the existing `strict` flag are available (no pixel counts / CV in pair_table_v0)."""
    if protocol == "loose":
        m = d["lag"] <= 24
        if inp == "acolite":
            m &= d["nvalid"] >= 5
    else:
        m = d["lag"] <= 3
        m &= (d["nvalid"] == 9) & (d["cvb3"] <= 0.15) if inp == "acolite" else d["strict_flag"]
    return m.to_numpy()


@lru_cache(maxsize=4)
def gloria_insitu(target: str) -> pd.DataFrame:
    g = pd.read_parquet(GLORIA)
    cols = [f"msi_{b}" for b in BANDS6]; yc = f"log10_{target}"
    d = g[g[config.PRIMARY_POPULATION[target]].astype(bool) & g[cols].notna().all(axis=1) & g[yc].notna()]
    d = d[(d[cols] > 0).all(axis=1)]
    return d[["GLORIA_ID", "wb_group"] + cols + [yc]].rename(columns={yc: "y"}).reset_index(drop=True)


class Ctx:
    def __init__(self, inp, protocol, acolite_file=None, acolite_rhow=False):
        self.inp, self.protocol = inp, protocol
        allp = load_pairs(inp, acolite_file, acolite_rhow)
        self.n_pairs_all = len(allp)
        self.pairs = allp[protocol_mask(allp, protocol, inp)].reset_index(drop=True)
        self.wrong = None
        if inp == "acolite":   # wrong-processor pool: Sen2Cor residuals on the same pairs
            s = load_pairs("sen2cor")
            self.wrong = s[s["GLORIA_ID"].isin(self.pairs["GLORIA_ID"])].reset_index(drop=True)


_CTX: dict = {}


def get_ctx(args) -> Ctx:
    key = (args["input"], args["protocol"], args.get("acolite_file"), args.get("acolite_rhow", False))
    if key not in _CTX:
        _CTX[key] = Ctx(*key)
    return _CTX[key]


def tuned(target: str, nb: int) -> dict:
    j = json.loads((OUT / "tuned_params.json").read_text())[f"{target}_{'b16' if nb == 6 else 'b234'}"]["params"]
    return dict(j, **BASE_FIXED)


# ------------------------------------------------------------------------------------------------------ folds and tasks
def plan_folds(ctx: Ctx, target: str, scheme: str, rep: int, nfold: int = 5) -> list[list[str]]:
    lab = ctx.pairs[ctx.pairs[f"y_{target}"].notna()]
    info = lab.groupby("wb").agg(region=("region_ho", "first"), ctr=("ctr", lambda s: s.mode().iloc[0])).reset_index()
    if scheme == "random":
        rng = np.random.default_rng(10007 * rep + TID[target])
        folds = [[] for _ in range(nfold)]; off = int(rng.integers(nfold))
        for r, gdf in info.groupby("region"):
            w = gdf["wb"].to_numpy().copy(); rng.shuffle(w)
            for j, x in enumerate(w):
                folds[(j + off) % nfold].append(x)
            off = (off + len(w)) % nfold
        return folds
    key = "region" if scheme == "region" else "ctr"
    out = []
    for _, gdf in info.groupby(key):
        if scheme == "contrib" and len(gdf) < 3:
            continue
        out.append(gdf["wb"].tolist())
    return out


def arr(d, pre, cols):
    return d[[f"{pre}_{c}" for c in cols]].to_numpy(float)


def build_task(ctx: Ctx, target: str, F: list, seed: int) -> dict:
    ycol = f"y_{target}"
    Fp = ctx.pairs[ctx.pairs["wb"].isin(F)]
    test = Fp[Fp[ycol].notna()]
    P = ctx.pairs[~ctx.pairs["wb"].isin(F) & ~ctx.pairs["scene"].isin(set(Fp["scene"]))]
    G = gloria_insitu(target); Gn = G[~G["wb_group"].isin(F)]
    tr_i, ca_i = next(GroupShuffleSplit(1, test_size=0.4, random_state=seed).split(Gn, groups=Gn["wb_group"]))
    Tdf, Cdf = Gn.iloc[tr_i], Gn.iloc[ca_i]
    Cdf = Cdf.iloc[group_subsample(Cdf["wb_group"].to_numpy(), np.random.default_rng(seed + 7))]
    # leakage asserts (fail the run)
    sets = dict(F=set(F), T=set(Tdf["wb_group"]), C=set(Cdf["wb_group"]), P=set(P["wb"]))
    for a, b in (("F", "T"), ("F", "C"), ("F", "P"), ("T", "C")):   # P may share water bodies with T and C (own-WB exclusion handles it)
        assert not (sets[a] & sets[b]), f"leak {a}&{b}: {sorted(sets[a] & sets[b])[:3]}"
    assert not (set(test["scene"]) & set(P["scene"])), "test scene in pool"
    assert set(test["wb"]) <= set(F) and Cdf["wb_group"].is_unique
    mk = lambda d: dict(wb=d["wb"].to_numpy(), scene=d["scene"].to_numpy(), ins=arr(d, "ins", BANDS6), sat=arr(d, "sat", BANDS6), y=d[ycol].to_numpy(float), gid=d["GLORIA_ID"].to_numpy())
    gc = [f"msi_{b}" for b in BANDS6]
    task = dict(target=target, bnames=BANDS6, T=dict(X=Tdf[gc].to_numpy(float), y=Tdf["y"].to_numpy(float), wb=Tdf["wb_group"].to_numpy()),
                C=dict(X=Cdf[gc].to_numpy(float), y=Cdf["y"].to_numpy(float), wb=Cdf["wb_group"].to_numpy()), P=mk(P), F=mk(Fp), test=mk(test),
                test_meta=test[["GLORIA_ID", "region", "region_ho", "ctr"]].reset_index(drop=True), W=None, mode="paired")
    if ctx.wrong is not None:
        W = ctx.wrong[ctx.wrong["GLORIA_ID"].isin(P["GLORIA_ID"])]
        task["W"] = mk(W)
    return task


# ------------------------------------------------------------------------------------------------------ base model
class Base:
    """LightGBM f with tuned params; sigma = LightGBM on 3-fold by-water-body out-of-fold |residuals| (floored at 0.1 mean), as r4a1.Base."""

    def __init__(self, names, params, seed):
        self.names, self.p, self.seed = list(names), params, seed
        self.sensor = "msi" if len(names) == 6 else "msi_b234"

    def M(self, X):
        return lgbm_matrix(pd.DataFrame(np.asarray(X, float), columns=[f"msi_{b}" for b in self.names]), self.sensor)

    def _lgb(self, p=None, **kw):
        return lgb.LGBMRegressor(random_state=self.seed, n_jobs=NJ_LGB, **(p or self.p), **kw)

    def fit(self, X, y, g):
        M = self.M(X)
        self.f_ = self._lgb(objective="regression").fit(M, y)
        oof = np.zeros(len(y))
        for a, b in GroupKFold(3).split(M, groups=g):
            oof[b] = np.abs(y[b] - self._lgb(objective="regression").fit(M[a], y[a]).predict(M[b]))
        self.s_ = self._lgb(dict(SIGMA_PARAMS, **BASE_FIXED), objective="regression").fit(M, oof)
        self.floor_ = 0.1 * float(oof.mean())
        return self

    def f(self, X):
        return self.f_.predict(self.M(X))

    def sigma(self, X):
        return np.maximum(self.s_.predict(self.M(X)), self.floor_)


class Rec:
    def __init__(self):
        self.parts = []

    @staticmethod
    def _m(lo, hi, y):
        inf = ~np.isfinite(hi - lo)
        cov = (y >= lo) & (y <= hi)
        w = np.where(inf, 0.0, hi - lo)
        isc = np.where(inf, 0.0, w + (2 / ALPHA) * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0)))
        return cov.astype(float), inf.astype(float), w, isc

    def add(self, base, method, lo, hi, y):
        lo, hi = np.broadcast_to(np.asarray(lo, float), y.shape), np.broadcast_to(np.asarray(hi, float), y.shape)
        c, i, w, s = self._m(lo, hi, y)
        self.parts.append(pd.DataFrame({"i": np.arange(len(y), dtype=np.int16), "base": base, "method": method, "cov": c.astype(np.float32), "inf": i.astype(np.float32),
                                        "w": w.astype(np.float32), "isc": s.astype(np.float32)}))

    def add_draws(self, base, method, LO, HI, y):
        """LO, HI: (d, n). Coverage and infinite share averaged over draws; width and score averaged over the finite draws."""
        C, I, W, S = zip(*[self._m(LO[d], HI[d], y) for d in range(len(LO))])
        C, I, W, S = map(np.array, (C, I, W, S)); fin = (1 - I).sum(0)
        w = np.where(fin > 0, (W * (1 - I)).sum(0) / np.maximum(fin, 1), 0.0); s = np.where(fin > 0, (S * (1 - I)).sum(0) / np.maximum(fin, 1), 0.0)
        self.parts.append(pd.DataFrame({"i": np.arange(len(y), dtype=np.int16), "base": base, "method": method, "cov": C.mean(0).astype(np.float32), "inf": I.mean(0).astype(np.float32),
                                        "w": w.astype(np.float32), "isc": s.astype(np.float32)}))

    def frame(self):
        d = pd.concat(self.parts, ignore_index=True)
        for c in ("base", "method"):
            d[c] = d[c].astype("category")
        return d


def cq(S):
    return conformal_quantile(S, ALPHA)[0]


def ks_stat(a, b):
    a, b = np.sort(a), np.sort(b)
    z = np.concatenate([a, b])
    return float(np.max(np.abs(np.searchsorted(a, z, "right") / len(a) - np.searchsorted(b, z, "right") / len(b))))


def weighted_q(S, w, w_test):
    """Tibshirani weighted conformal quantile with the test point's mass at +inf; vectorised over test weights."""
    o = np.argsort(S); S, w = S[o], w[o]; cw = np.cumsum(w); W = cw[-1]
    idx = np.searchsorted(cw, (1 - ALPHA) * (W + w_test), side="left")
    return np.where(idx >= len(S), np.inf, S[np.minimum(idx, len(S) - 1)])


# ------------------------------------------------------------------------------------------------------ core
def core(task: dict, seed: int, bases: list, extras: bool = True, with_f3: bool = True):
    """task: T, C (in situ), P (pool), F (all pairs of the test WBs), test, W (wrong-processor pool or None).
    bases: list of (name, cidx, aug, group); group 'A' = full set of methods and extras, 'B' = core methods only. Returns rows, test table, info, ks scores."""
    target = task["target"]; T, C, P, te = task["T"], task["C"], task["P"], task["test"]
    bn = task["bnames"]; paired = task["mode"] == "paired"
    y = te["y"]; yC = C["y"]; wbC = C["wb"]; wbT = T["wb"]
    rec = Rec(); info = []; ksd = {}
    rng_sel = np.random.default_rng(seed + 1)
    cuts_true = task.get("cuts_true")
    tt = task["test_meta"].copy(); tt["i"] = np.arange(len(y), dtype=np.int16); tt["wb"] = te["wb"]; tt["scene"] = te["scene"]; tt["y"] = y
    if cuts_true is not None:
        tt["terc_true"] = np.searchsorted(cuts_true, y).astype(np.int8)
    groups = {}
    for name, cidx, aug, grp in bases:
        groups.setdefault(tuple(cidx), []).append((name, aug, grp))
    fitted = {}
    wait_ok()
    for cidx, lst in groups.items():
        cidx = list(cidx); names = [bn[i] for i in cidx]
        XT, XC = T["X"][:, cidx], C["X"][:, cidx]
        Pi, Ps = P["ins"][:, cidx], P["sat"][:, cidx]
        prm = tuned(target, len(cidx))
        tq = TransportQ(K).fit(Pi, Ps, P["wb"], P["scene"])
        rC = np.random.default_rng(seed + 11)
        nbC = tq.neighbours(XC, wbC)
        XtC = tq.perturb(XC, wbC, rC, nb=nbC)                      # one TRC draw per calibration unit, shared by all bases of this band set
        nbT = tq.neighbours(XT, wbT)
        for name, aug, grp in lst:
            t0 = time.time()
            if not aug:
                m = Base(names, prm, seed).fit(XT, T["y"], wbT)
            else:
                rA = np.random.default_rng(seed + 13)
                Xa = np.vstack([XT] + [tq.perturb(XT, wbT, rA, nb=nbT) for _ in range(NAUG)])
                m = Base(names, prm, seed).fit(Xa, np.tile(T["y"], NAUG + 1), np.tile(wbT, NAUG + 1))
            fitted[name] = (m, cidx, grp, XT, XC, XtC, tq, nbC, round(time.time() - t0, 1))
    # label-free base choice within the full-band group (R4A1 rule: median AE on TRC-perturbed calibration spectra)
    sel = {}
    for cidx, lst in groups.items():
        sc = {name: float(np.median(np.abs(yC - fitted[name][0].f(fitted[name][5])))) for name, aug, grp in lst}
        sel[cidx] = min(sc, key=lambda k: (sc[k], k)) if len(lst) > 1 else lst[0][0]
        for k, v in sc.items():
            info.append(dict(kind="select", base=k, medae_pert_cal=v, selected=int(k == sel[cidx])))
    owt_cache = {}
    # B7 CQR (LightGBM 0.05/0.95 quantiles on T, conformalised on C), once per band set of the group A bases
    for cidx, lst in groups.items():
        if not any(g == "A" for _, _, g in lst):
            continue
        cidx = list(cidx); names = [bn[i] for i in cidx]; prm = tuned(target, len(cidx)); bq = Base(names, prm, seed)
        MT = bq.M(T["X"][:, cidx]); mq = [bq._lgb(objective="quantile", alpha=a_).fit(MT, T["y"]) for a_ in (0.05, 0.95)]
        pc = [q_.predict(bq.M(C["X"][:, cidx])) for q_ in mq]
        qc = cq(np.maximum(pc[0] - yC, yC - pc[1]))
        ps = [q_.predict(bq.M(te["sat"][:, cidx])) for q_ in mq]
        rec.add("qr", "B7", ps[0] - qc, ps[1] + qc, y)
    # reference methods (base-free)
    rec.add("ref", "B0", np.quantile(T["y"], 0.05), np.quantile(T["y"], 0.95), y)
    for name, (m, cidx, grp, XT, XC, XtC, tq, nbC, tfit) in fitted.items():
        Xs = te["sat"][:, cidx]; Xi = te["ins"][:, cidx] if paired else None
        fC, sC = m.f(XC), m.sigma(XC)
        S_ins = np.abs(yC - fC) / sC
        q2 = cq(S_ins)
        fs, ss = m.f(Xs), m.sigma(Xs)
        fT = m.f(XT)
        cuts_p = np.quantile(fT, [1 / 3, 2 / 3]); tt[f"tp_{name}"] = np.searchsorted(cuts_p, fs).astype(np.int8)
        # TRC with the shared draw
        ftC, stC = m.f(XtC), m.sigma(XtC)
        S_tr = np.abs(yC - ftC) / stC
        q_tr = cq(S_tr)
        ycen = lambda q, f=fs, s=ss: (f - q * s, f + q * s)
        rec.add(name, "B2", *ycen(q2), y)
        rec.add(name, "TRC", *ycen(q_tr), y)
        c1 = cq(np.abs(yC - fC))
        rec.add(name, "B1", fs - c1, fs + c1, y)
        S_sat = np.abs(y - fs) / ss
        row = dict(kind="base", base=name, group=grp, selected=int(name == sel[tuple(cidx)]), q_b2=q2, q_trc=q_tr, mae_sat=float(np.mean(np.abs(y - fs))), mae_const=float(np.mean(np.abs(y - np.median(T["y"])))),
                   n_cal=len(yC), n_test=len(y), n_P=len(P["wb"]), fit_s=tfit, d_ks=ks_stat(S_tr, S_sat), cov_sat_b2=float(np.mean(S_sat <= q2)))
        if paired:
            fi, si = m.f(Xi), m.sigma(Xi)
            rec.add(name, "B2_ins", fi - q2 * si, fi + q2 * si, y)
            row["mae_ins"] = float(np.mean(np.abs(y - fi)))
        info.append(row)
        ksd[name] = dict(S_tilde=S_tr.astype(np.float32), wbC=wbC, S_sat=S_sat.astype(np.float32), S_ins=S_ins.astype(np.float32))
        if grp != "A":
            continue
        # B3 Mondrian (hard GMM class on training spectra)
        ck = tuple(cidx)
        if ck not in owt_cache:
            owt_cache[ck] = SoftOWT(ks=(3,), seed=seed).fit(XT)
        owt = owt_cache[ck]
        qm, _ = mondrian_quantile(S_ins, owt.hard(XC), owt.hard(Xs), ALPHA, min_units=int(np.ceil(1 / ALPHA)))
        rec.add(name, "B3", fs - qm * ss, fs + qm * ss, y)
        # B8 weighted conformal: logistic density ratio on z(x) of C (in situ) vs unlabelled satellite spectra of P
        Lc, Lp = np.log(XC), np.log(np.maximum(P["sat"][:, cidx], 1e-9))
        mu_, sd_ = Lc.mean(0), Lc.std(0) + 1e-9
        clf = LogisticRegression(C=1.0, max_iter=1000).fit(np.vstack([(Lc - mu_) / sd_, (Lp - mu_) / sd_]), np.r_[np.zeros(len(Lc)), np.ones(len(Lp))])
        wf = lambda L: np.clip(np.clip(clf.predict_proba((L - mu_) / sd_)[:, 1], 0.01, 0.99) / (1 - np.clip(clf.predict_proba((L - mu_) / sd_)[:, 1], 0.01, 0.99)), 1e-3, 1e3) * len(Lc) / len(Lp)
        q8 = weighted_q(S_ins, wf(Lc), wf(np.log(Xs)))
        rec.add(name, "B8", fs - q8 * ss, fs + q8 * ss, y)
        # ablations of q on the same pool (own draws)
        for var in ("iid", "gauss"):
            tv = TransportQ(K, var).fit(P["ins"][:, cidx], P["sat"][:, cidx], P["wb"], P["scene"])
            xt = tv.perturb(XC, wbC, np.random.default_rng(seed + 21), nb=nbC)
            rec.add(name, f"TRC_{var}", *ycen(cq(np.abs(yC - m.f(xt)) / m.sigma(xt))), y)
        lam, lamcov = lowbo_lambda(P["ins"][:, cidx], np.log(P["sat"][:, cidx] / P["ins"][:, cidx]), P["wb"])
        tl = TransportQ(K, "lam", lam).fit(P["ins"][:, cidx], P["sat"][:, cidx], P["wb"], P["scene"])
        xt = tl.perturb(XC, wbC, np.random.default_rng(seed + 22), nb=nbC)
        rec.add(name, "TRC_lam", *ycen(cq(np.abs(yC - m.f(xt)) / m.sigma(xt))), y)
        info[-1]["lam"] = lam
        if task["W"] is not None and extras:
            W = task["W"]
            tw = TransportQ(K).fit(W["ins"][:, cidx], W["sat"][:, cidx], W["wb"], W["scene"])
            xt = tw.perturb(XC, wbC, np.random.default_rng(seed + 23))
            rec.add(name, "TRC_wrongproc", *ycen(cq(np.abs(yC - m.f(xt)) / m.sigma(xt))), y)
        if not extras:
            continue
        # oracle: pool = all pairs of the test water bodies, excluding the test sample's own scene
        Fp = task["F"]; qo = np.full(len(y), np.nan)
        for s in np.unique(te["scene"]):
            keep = Fp["scene"] != s
            if keep.sum() == 0:
                continue
            to = TransportQ(K).fit(Fp["ins"][keep][:, cidx], Fp["sat"][keep][:, cidx], Fp["wb"][keep], Fp["scene"][keep])
            xt = to.perturb(XC, wbC, np.random.default_rng(seed + 24))
            qo[te["scene"] == s] = cq(np.abs(yC - m.f(xt)) / m.sigma(xt))
        rec.add(name, "TRC_o", fs - qo * ss, fs + qo * ss, y)
        # matched budget: labelled water bodies of P only
        lab = ~np.isnan(P["y"])
        labwb = np.unique(P["wb"][lab])
        fP, sP = m.f(P["sat"][:, cidx]), m.sigma(P["sat"][:, cidx])
        S_satP = np.abs(P["y"] - fP) / sP
        fPi, sPi = m.f(P["ins"][:, cidx]), m.sigma(P["ins"][:, cidx])
        S_insP = np.abs(P["y"] - fPi) / sPi
        for mm in list(MS) + ["all"]:
            if mm != "all" and len(labwb) < mm:
                continue
            nd = NDRAW if mm != "all" else 1
            L = {k: ([], []) for k in ("TRC", "B4", "B4all", "B11")}
            for d in range(nd):
                rs = np.random.default_rng(seed * 1000 + d * 7 + (0 if mm == "all" else mm))
                chosen = rs.choice(labwb, mm, replace=False) if mm != "all" else labwb
                msk = lab & np.isin(P["wb"], chosen)
                tm = TransportQ(K).fit(P["ins"][msk][:, cidx], P["sat"][msk][:, cidx], P["wb"][msk], P["scene"][msk])
                xt = tm.perturb(XC, wbC, rs)
                qs = {"TRC": cq(np.abs(yC - m.f(xt)) / m.sigma(xt))}
                idx = np.flatnonzero(msk)
                one = idx[group_subsample(P["wb"][idx], rs)]
                qs["B4"] = cq(S_satP[one]); qs["B4all"] = cq(S_satP[idx])
                qs["B11"] = q2 * float(np.quantile(S_satP[idx], 0.9) / max(np.quantile(S_insP[idx], 0.9), 1e-9))
                for k, q in qs.items():
                    L[k][0].append(fs - q * ss); L[k][1].append(fs + q * ss)
            for k, (lo, hi) in L.items():
                rec.add_draws(name, f"{k}_m{mm}", np.array(lo), np.array(hi), y)
    tt["fstar"] = next(sel[tuple(c)] for c, lst in groups.items() if any(g == "A" for _, _, g in lst))
    return rec, tt, info, ksd, sel


def fold_bases(with_f3=True):
    b = [("f0", list(range(6)), False, "A"), ("f_aug10", list(range(6)), True, "A")]
    if with_f3:
        b.append(("f3", [1, 2, 3], False, "B"))
    return b


def run_task(args: dict, target: str, rep: int, fold: int, F: list, tag: str):
    path = Path(args["outdir"]) / "reps" / tag / f"{target}_r{rep:02d}_f{fold}.pkl"
    if path.exists():
        return str(path)
    t0 = time.time(); ctx = get_ctx(args)
    seed = 1000 * rep + 10 * fold + TID[target]
    task = build_task(ctx, target, F, seed)
    allyl = ctx.pairs[f"y_{target}"].dropna().to_numpy()
    task["cuts_true"] = np.quantile(allyl, [1 / 3, 2 / 3])
    if len(task["test"]["y"]) < 3:
        return "skip"
    rec, tt, info, ksd, sel = core(task, seed, fold_bases(), True)
    out = dict(rows=rec.frame().assign(rep=np.int8(rep), fold=np.int8(fold)), tt=tt.assign(rep=np.int8(rep), fold=np.int8(fold)),
               info=pd.DataFrame(info).assign(rep=rep, fold=fold, target=target), ks=ksd,
               leak=dict(n_T=len(set(task["T"]["wb"])), n_C=len(task["C"]["wb"]), n_P_wb=len(set(task["P"]["wb"])), n_P=len(task["P"]["wb"]), n_test=len(task["test"]["y"]), n_F=len(F), asserts="ok"), sel={str(k): v for k, v in sel.items()})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp"); pickle.dump(out, open(tmp, "wb")); tmp.replace(path)
    print(f"[{target}] rep {rep} fold {fold} done in {time.time() - t0:.0f}s (free RAM {free_gb():.1f} GB)", flush=True)
    return str(path)


# ------------------------------------------------------------------------------------------------------ AquaCorr 3-band replicate
def run_aquacorr_rep(args: dict, target: str, rep: int, tag: str):
    path = Path(args["outdir"]) / "reps" / tag / f"{target}_r{rep:02d}_f0.pkl"
    if path.exists():
        return str(path)
    t0 = time.time(); ctx = get_ctx(args)
    Tq, _ = _aq_test(target)
    seed = 1000 * rep + TID[target]
    rr = np.random.default_rng(7000 + rep)
    Tr = Tq.iloc[rr.permutation(len(Tq))].drop_duplicates("cluster").reset_index(drop=True)
    G = gloria_insitu(target)
    tr_i, ca_i = next(GroupShuffleSplit(1, test_size=0.4, random_state=seed).split(G, groups=G["wb_group"]))
    Tdf, Cdf = G.iloc[tr_i], G.iloc[ca_i]
    Cdf = Cdf.iloc[group_subsample(Cdf["wb_group"].to_numpy(), np.random.default_rng(seed + 7))]
    sets = dict(T=set(Tdf["wb_group"]), C=set(Cdf["wb_group"]))
    assert not (sets["T"] & sets["C"])
    P = ctx.pairs; b3 = ["B2", "B3", "B4"]; gc = [f"msi_{b}" for b in b3]
    task = dict(target=target, bnames=b3, T=dict(X=Tdf[gc].to_numpy(float), y=Tdf["y"].to_numpy(float), wb=Tdf["wb_group"].to_numpy()),
                C=dict(X=Cdf[gc].to_numpy(float), y=Cdf["y"].to_numpy(float), wb=Cdf["wb_group"].to_numpy()),
                P=dict(wb=P["wb"].to_numpy(), scene=P["scene"].to_numpy(), ins=arr(P, "ins", b3), sat=arr(P, "sat", b3), y=np.full(len(P), np.nan), gid=P["GLORIA_ID"].to_numpy()),
                F=None, test=dict(wb=Tr["cluster"].astype(str).to_numpy(), scene=Tr["cluster"].astype(str).to_numpy(), ins=None, sat=Tr[[f"msi_{b}" for b in b3]].to_numpy(float), y=Tr["y"].to_numpy(float)),
                test_meta=pd.DataFrame({"GLORIA_ID": Tr["site_id"], "region": "", "region_ho": "", "ctr": ""}), W=None, mode="satonly")
    task["cuts_true"] = np.quantile(Tq["y"], [1 / 3, 2 / 3])
    bases = [("f3", [0, 1, 2], False, "A"), ("f3_aug10", [0, 1, 2], True, "A")]
    rec, tt, info, ksd, sel = _core_sat(task, seed, bases)
    out = dict(rows=rec.frame().assign(rep=np.int8(rep), fold=np.int8(0)), tt=tt.assign(rep=np.int8(rep), fold=np.int8(0)), info=pd.DataFrame(info).assign(rep=rep, fold=0, target=target), ks=ksd,
               leak=dict(n_T=len(sets["T"]), n_C=len(task["C"]["wb"]), n_P=len(P), n_test=len(Tr), asserts="ok"), sel={str(k): v for k, v in sel.items()})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp"); pickle.dump(out, open(tmp, "wb")); tmp.replace(path)
    print(f"[aq {target}] rep {rep} done in {time.time() - t0:.0f}s", flush=True)
    return str(path)


@lru_cache(maxsize=2)
def _aq_test(target):
    from src.relaunch.r4.data import base_rows, build_test
    return build_test(target, base_rows())


def _core_sat(task, seed, bases):
    """AquaCorr arm: no in situ twin and no matched-budget labels; core methods (B0-B3, B8, TRC and q-ablations) only."""
    task = dict(task); task["F"] = dict(wb=np.array([]), scene=np.array([]), ins=np.zeros((0, 3)), sat=np.zeros((0, 3)))
    r = core(task, seed, bases, extras=False)
    return r


# ------------------------------------------------------------------------------------------------------ main
def _dispatch(args, tag, kind, t, r, k, F):
    return run_aquacorr_rep(args, t, r, tag) if kind == "aq" else run_task(args, t, r, k, F, tag)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="sen2cor", choices=["sen2cor", "acolite", "aquacorr"])
    ap.add_argument("--protocol", default="loose", choices=["loose", "strict"])
    ap.add_argument("--scheme", default="random", choices=["random", "region", "contrib"])
    ap.add_argument("--reps", type=int, default=20); ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--targets", default="Chla,TSS"); ap.add_argument("--out", default="dev_sen2cor_v0")
    ap.add_argument("--pool-input", default="sen2cor", choices=["sen2cor", "acolite"], help="aquacorr arm: processor of the TRC pool pairs")
    ap.add_argument("--acolite-file", default=None); ap.add_argument("--acolite-rhow", action="store_true")
    a = ap.parse_args()
    args = dict(input=a.pool_input if a.input == "aquacorr" else a.input, protocol=a.protocol, acolite_file=a.acolite_file, acolite_rhow=a.acolite_rhow, outdir=str(OUT / a.out))
    (OUT / a.out).mkdir(parents=True, exist_ok=True)
    tag = f"{a.protocol}_{a.scheme}" if a.input != "aquacorr" else "aquacorr"
    tasks = []
    if a.input == "aquacorr":
        tasks = [("aq", t, r, None, None) for r in range(a.reps) for t in a.targets.split(",")]
    else:
        ctx = get_ctx(args)
        print(f"pairs after protocol {a.protocol}: {len(ctx.pairs)} of {ctx.n_pairs_all}", flush=True)
        for r in range(a.reps):
            for t in a.targets.split(","):
                for k, F in enumerate(plan_folds(ctx, t, a.scheme, r)):
                    tasks.append(("pair", t, r, k, F))
    Parallel(n_jobs=a.jobs)(delayed(_dispatch)(args, tag, *x) for x in tasks)


if __name__ == "__main__":
    main()
