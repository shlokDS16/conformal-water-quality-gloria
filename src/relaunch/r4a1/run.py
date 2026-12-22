"""R4 Amendment 1 run (PREREG_R4_A1.md, frozen). Usage: python -m src.relaunch.r4a1.run [--reps 20] [--jobs 3] [--targets Chla,TSS]
Reuses R4 data, q models and splits (src/relaunch/r4). Resumable per (target, repetition): results/relaunch_r4a1/reps/*.pkl.
Machine rule (coordinator, 2026-12-21): run a repetition / base fit only if free RAM >= 8 GB and the last non-empty line of the
GPU launcher console does not contain RAM-WAIT; otherwise wait 120 s and re-check. LightGBM n_jobs = 1 per worker, 3 workers."""
from __future__ import annotations

import argparse, json, pickle, time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.neighbors import BallTree

from src import config
from src.conformal.core import conformal_quantile, group_subsample
from src.models.lgbm import LGBM_PARAMS, lgbm_matrix
from src.relaunch.methods import SoftOWT, gcc_multiplier, mondrian_quantile
from src.relaunch.r4.data import B, OUT as R4OUT, ROOT
from src.relaunch.r4.qmodel import QModel
from src.relaunch.r4.run import ALPHA, KS, SENSOR, fr, free_gb, hw_ratio, m2_hw

OUT = ROOT / "results" / "relaunch_r4a1"
REPS = OUT / "reps"
LAUNCHER = Path(r"C:\Users\Shlok\Downloads\NRDI review paper\runs\DRR-GPU-nights\night1\launcher-attempt7.console.txt")
BASES = {"f0": ("raw", False), "f_ratio": ("ratio", False), "f_aug10": ("raw", True), "f_ratio_aug10": ("ratio", True)}
NAUG = 10
NJ = 2   # LightGBM threads per worker; 4 workers x 2 = 8
METHODS = ["B1_const", "B2_split_insitu", "B3_mondrian", "B4_sat_anchor", "B5_sim_marginal", "B6_widen_control", "M1", "M1p", "M2", "M2p"]


def launcher_busy(path: Path = LAUNCHER) -> bool:
    """True if the last non-empty line of the launcher console contains RAM-WAIT (missing/unreadable file: False)."""
    try:
        with open(path, "rb") as fh:
            fh.seek(0, 2); n = fh.tell(); fh.seek(max(0, n - 8192))
            lines = [x for x in fh.read().decode("utf-8", "replace").splitlines() if x.strip()]
        return bool(lines) and "RAM-WAIT" in lines[-1]
    except OSError:
        return False


def wait_ok(need_gb=4.0, poll=60):
    # coordinator update 2026-12-21: launcher check dropped (GPU job paused); only free RAM >= 4 GB
    while free_gb() < need_gb:
        print(f"waiting {poll}s: free RAM {free_gb():.1f} GB (need {need_gb})", flush=True)
        time.sleep(poll)


def ratio_matrix(df):
    b2, b3, b4 = (np.maximum(df[c].to_numpy(float), 1e-9) for c in B)
    return np.column_stack([np.log10(b3 / b2), np.log10(b4 / b3), np.log10(b4 / b2), np.log10(b3)])


def feats(kind, df):
    return lgbm_matrix(df, SENSOR) if kind == "raw" else ratio_matrix(df)


class Base:
    def __init__(self, kind, seed):
        self.kind, self.seed = kind, seed

    def _lgb(self, p=None):
        return lgb.LGBMRegressor(objective="regression", random_state=self.seed, n_jobs=NJ, **(p or LGBM_PARAMS))

    def fit(self, tr, y, qm=None, rng=None):
        """Base model plus sigma (LightGBM on 3-fold by-water-body out-of-fold |residuals|, floored at 0.1 mean), on the same (perturbed) inputs.
        qm given: training set = each spectrum plus NAUG independent q draws of it."""
        X0 = tr[B].to_numpy(); g0 = tr["wb_group"].to_numpy()
        if qm is None:
            Xt, yt, gt = X0, y, g0
        else:
            Xt = np.vstack([X0] + [qm.perturb(X0, rng) for _ in range(NAUG)]); yt = np.tile(y, NAUG + 1); gt = np.tile(g0, NAUG + 1)
        df = fr(Xt); M = feats(self.kind, df)
        self.f_ = self._lgb().fit(M, yt)
        oof = np.zeros(len(yt))
        for a, b in GroupKFold(3).split(M, groups=gt):
            oof[b] = np.abs(yt[b] - self._lgb().fit(M[a], yt[a]).predict(M[b]))
        sp = dict(LGBM_PARAMS); sp.update(n_estimators=300, num_leaves=15, min_child_samples=30)
        self.s_ = self._lgb(sp).fit(M, oof)
        self.floor_ = 0.1 * float(oof.mean())
        return self

    def predict(self, df):
        return self.f_.predict(feats(self.kind, df))

    def sigma(self, df):
        return np.maximum(self.s_.predict(feats(self.kind, df)), self.floor_)


def ev(base, method, k, tmask, cl, y, f_r, hw, rows):
    lo, hi = f_r[tmask] - hw[tmask], f_r[tmask] + hw[tmask]
    yy = y[tmask]; inf = ~np.isfinite(hi - lo); cov = (yy >= lo) & (yy <= hi)
    w = np.where(inf, 0.0, hi - lo)
    isc = np.where(inf, 0.0, w + (2 / ALPHA) * (np.maximum(lo - yy, 0) + np.maximum(yy - hi, 0)))
    rows.append(pd.DataFrame({"base": base, "method": method, "k": np.int8(k), "cluster": cl[tmask], "cov": cov.astype(np.int8), "inf": inf.astype(np.int8),
                              "w": w.astype(np.float32), "isc": isc.astype(np.float32)}))


def onehot3(t):
    return np.eye(3)[t]


def run_rep(target, rep):
    path = REPS / f"{target}_{rep:02d}.pkl"
    if path.exists():
        return str(path)
    wait_ok(); t0 = time.time()
    T = pd.read_parquet(R4OUT / f"test_{target}.parquet")
    QP = pd.read_parquet(R4OUT / "qpairs.parquet")
    lam = json.loads((R4OUT / "lambda.json").read_text())
    g = pd.read_parquet(ROOT / "data" / "processed" / "gloria.parquet")
    ycol, pc = f"log10_{target}", config.PRIMARY_POPULATION[target]
    qwb = set(QP["wb_group"])
    pool = g[g[pc].astype(bool) & g[B].notna().all(axis=1) & g[ycol].notna() & ~g["wb_group"].isin(qwb)].reset_index(drop=True)
    tr_i, ca_i = next(GroupShuffleSplit(1, test_size=0.4, random_state=rep).split(pool, groups=pool["wb_group"]))
    tr, ca = pool.iloc[tr_i], pool.iloc[ca_i]
    ms = config.model_seed(rep); ytr = tr[ycol].to_numpy()
    cu = ca.iloc[group_subsample(ca["wb_group"].to_numpy(), np.random.default_rng(1000 + rep))].reset_index(drop=True)
    yc, Xc = cu[ycol].to_numpy(), cu[B].to_numpy()
    q_main = QModel(10, lam["acolite"]).fit(QP[[f"ins_{c}" for c in B]].to_numpy(), np.log(QP[[f"sat_{c}" for c in B]].to_numpy() / QP[[f"ins_{c}" for c in B]].to_numpy()))
    owt = SoftOWT(ks=(3,), seed=rep).fit(tr[B].to_numpy())
    rr = np.random.default_rng(7000 + rep)
    Tr = T.iloc[rr.permutation(len(T))].drop_duplicates("cluster").reset_index(drop=True)
    cl, y = Tr["cluster"].to_numpy(), Tr["y"].to_numpy()
    Xr = Tr[B].to_numpy(); dfr = fr(Xr)
    terc_cut = np.quantile(T["y"], [1 / 3, 2 / 3]); terc = np.searchsorted(terc_cut, y)
    phi = owt.memberships(Xr)
    perm = np.random.default_rng(9000 + rep).permutation(len(Tr))
    sets = {"train": set(tr["wb_group"]), "cal": set(cu["wb_group"]), "qpair": qwb}
    inter = {f"{a}&{b}": len(sets[a] & sets[b]) for a in sets for b in sets if a < b}
    Xs = q_main.perturb(Xc, np.random.default_rng(5000 + rep)); dfs = fr(Xs); Ph = owt.memberships(Xs)   # same draw for all bases, as R4
    dfc = fr(Xc); dftr = fr(tr[B].to_numpy())
    rows, leak, bd = [], [], []
    rowinfo = pd.DataFrame({"cluster": cl, "terc": terc.astype(np.int8), **{f"phi{c}": phi[:, c].astype(np.float32) for c in range(phi.shape[1])}}).assign(rep=rep)
    const = float(np.median(ytr))
    for bname, (kind, aug) in BASES.items():
        wait_ok()
        md = Base(kind, ms).fit(tr, ytr, q_main if aug else None, np.random.default_rng(3000 + rep) if aug else None)
        f_r, s_r = md.predict(dfr), md.sigma(dfr)
        S_r = np.abs(y - f_r) / s_r
        f_c, s_c = md.predict(dfc), md.sigma(dfc)
        S_ins = np.abs(yc - f_c) / s_c
        q_b2 = conformal_quantile(S_ins, ALPHA)[0]; c1 = conformal_quantile(np.abs(yc - f_c), ALPHA)[0]
        q_b3, fb = mondrian_quantile(S_ins, owt.hard(Xc), phi.argmax(1), ALPHA, min_units=int(np.ceil(1 / ALPHA)))
        fs, ss = md.predict(dfs), md.sigma(dfs)
        S_sim = np.abs(yc - fs) / ss
        q_b5 = conformal_quantile(S_sim, ALPHA)[0]
        cuts = np.quantile(md.predict(dftr), [1 / 3, 2 / 3])   # tercile cut points of f from clean training predictions
        Pc_p = np.hstack([Ph, onehot3(np.searchsorted(cuts, fs))]); Pt_p = np.hstack([phi, onehot3(np.searchsorted(cuts, f_r))])
        t1 = np.array([gcc_multiplier(Ph, S_sim, phi[i], ALPHA, nonneg=True)[0] for i in range(len(Tr))])
        t1p = np.array([gcc_multiplier(Pc_p, S_sim, Pt_p[i], ALPHA, nonneg=True)[0] for i in range(len(Tr))])
        # label-free width rule: mean width on the q-perturbed calibration spectra (threshold at each calibration point)
        tc1 = np.array([gcc_multiplier(Ph, S_sim, Ph[j], ALPHA, nonneg=True)[0] for j in range(len(Xs))])
        tc1p = np.array([gcc_multiplier(Pc_p, S_sim, Pc_p[j], ALPHA, nonneg=True)[0] for j in range(len(Xs))])
        mw = lambda t: float(np.mean(2 * (t * ss)[np.isfinite(t)])) if np.isfinite(t).any() else np.nan
        fin = np.isfinite(t1) & (q_b2 > 0)
        factor = float(np.median(t1[fin] / q_b2)) if fin.any() else np.nan     # B6: median M1/B2 width ratio, label-free
        bd.append(dict(target=target, rep=rep, base=bname, n_test_clusters=len(Tr), n_train_wb=len(sets["train"]), n_cal_wb=len(cu),
                       mae_sat=float(np.mean(np.abs(y - f_r))), bias_sat=float(np.mean(f_r - y)), medae_sat=float(np.median(np.abs(y - f_r))),
                       mae_const=float(np.mean(np.abs(y - const))), bias_const=float(np.mean(const - y)), medae_const=float(np.median(np.abs(y - const))),
                       medae_pertcal=float(np.median(np.abs(yc - fs))), medae_cal_clean=float(np.median(np.abs(yc - f_c))),
                       cal_width_M1=mw(tc1), cal_width_M1p=mw(tc1p), M1_inf=float(np.mean(np.isinf(t1))), M1p_inf=float(np.mean(np.isinf(t1p))),
                       q_b2=float(q_b2), q_b5=float(q_b5), b6_factor=factor, mondrian_fallback=int(fb)))
        for k in KS:
            is_anc = np.zeros(len(Tr), bool); is_anc[perm[:k]] = True
            te, anc = ~is_anc, np.flatnonzero(is_anc)
            inter_k = {"anchor&test": len(set(cl[is_anc]) & set(cl[te]))}
            if bname == "f0":
                leak.append(dict(target=target, rep=rep, k=k, n_anchor_clusters=int(is_anc.sum()), n_test_clusters=int(te.sum()), **inter, **inter_k))
            assert all(v == 0 for v in {**inter, **inter_k}.values()), (inter, inter_k)
            q4 = conformal_quantile(S_r[anc], ALPHA)[0] if k >= 1 else np.inf
            hw = {"B1_const": np.full(len(Tr), c1), "B2_split_insitu": q_b2 * s_r, "B3_mondrian": q_b3 * s_r, "B4_sat_anchor": q4 * s_r,
                  "B5_sim_marginal": q_b5 * s_r, "B6_widen_control": factor * q_b2 * s_r, "M1": t1 * s_r, "M1p": t1p * s_r}
            for nm, t in (("M2", t1), ("M2p", t1p)):
                if k >= 9:
                    qc = conformal_quantile(hw_ratio(S_r[anc], t[anc]), ALPHA)[0]
                    hw[nm] = m2_hw(qc, t, s_r)
                else:
                    hw[nm] = t * s_r
            for nm in METHODS:
                ev(bname, nm, k, te, cl, y, f_r, hw[nm], rows)
        print(f"[{target}] rep {rep} base {bname} done ({time.time() - t0:.0f}s)", flush=True)
    cld = pd.concat(rows, ignore_index=True)
    for c in ("base", "method"):
        cld[c] = cld[c].astype("category")
    out = dict(cl=cld.assign(rep=np.int8(rep)), rowinfo=rowinfo, leak=pd.DataFrame(leak), bd=pd.DataFrame(bd))
    tmp = path.with_suffix(".tmp"); pickle.dump(out, open(tmp, "wb")); tmp.replace(path)
    print(f"[{target}] rep {rep} done in {time.time() - t0:.0f}s (free RAM {free_gb():.1f} GB)", flush=True)
    return str(path)


def prepare():
    OUT.mkdir(parents=True, exist_ok=True); REPS.mkdir(exist_ok=True)
    g = pd.read_parquet(ROOT / "data" / "processed" / "gloria.parquet")
    QP = pd.read_parquet(R4OUT / "qpairs.parquet"); rows = []
    for t in ("Chla", "TSS"):
        T = pd.read_parquet(R4OUT / f"test_{t}.parquet"); pc = config.PRIMARY_POPULATION[t]
        pool = g[g[pc].astype(bool) & g[B].notna().all(axis=1) & g[f"log10_{t}"].notna() & ~g["wb_group"].isin(set(QP["wb_group"])) & g["Latitude"].notna()]
        d = BallTree(np.radians(pool[["Latitude", "Longitude"]].to_numpy()), metric="haversine").query(np.radians(T[["lat", "lon"]].to_numpy()), k=1)[0][:, 0] * 6371.0
        cm = T.assign(d=d).groupby("cluster")["d"].min().reset_index()
        rows.append(cm.assign(target=t, near5km=cm["d"] < 5))
    pd.concat(rows).to_csv(OUT / "near5km_clusters.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20); ap.add_argument("--jobs", type=int, default=4); ap.add_argument("--targets", default="Chla,TSS")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True); REPS.mkdir(exist_ok=True)
    if not (OUT / "near5km_clusters.csv").exists():
        prepare()
    tasks = [(t, r) for r in range(a.reps) for t in a.targets.split(",")]
    Parallel(n_jobs=a.jobs)(delayed(run_rep)(t, r) for t, r in tasks)
    from src.relaunch.r4a1.analyze import main as an
    an()


if __name__ == "__main__":
    main()
