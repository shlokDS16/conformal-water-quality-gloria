"""R4A2 analysis (PREREG_R4_A2): summaries, paired differences, two-stage bootstrap CIs (B = 2000: repetition, then test WBs), hypotheses H11-H16 and H19,
per-WB / per-scene / per-tercile / per-region tables, d_KS (WB-block bootstrap), A4 diagnostic. Reads pickles written by run.py (and mdn_run.py).
Usage: python -m src.relaunch.r4a2.analyze --out dev_sen2cor_v0 --tag loose_random [--targets Chla,TSS]
All files written under results/relaunch_r4a2/<out>/<tag>/ ; dev outputs carry the v0 tag in the directory name (set by the caller)."""
from __future__ import annotations

import argparse, pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from src.relaunch.r4a2.run import ALPHA, MS, OUT

NB = 2000
CORE = ["B0", "B1", "B2", "B2_ins", "B3", "B7", "B8", "B9", "B10", "TRC", "TRC_MDN", "B2_MDN", "B2_MDN_ins", "TRC_o", "TRC_iid", "TRC_gauss", "TRC_lam", "TRC_wrongproc"]
KINDS = ["cov_wb", "cov_s", "width", "iscore", "inf", "cov_fin"]
MDN_METHODS = ["B9", "B10", "TRC_MDN", "B2_MDN", "B2_MDN_ins"]


# ------------------------------------------------------------------------------------------------------ loading
def load(out: str, tag: str, target: str, mdn: bool = True):
    d = OUT / out / "reps" / tag
    files = sorted(d.glob(f"{target}_r*_f*.pkl"))
    P = [pickle.load(open(f, "rb")) for f in files]
    if not P:
        return None
    rows = pd.concat([p["rows"] for p in P], ignore_index=True)
    tt = pd.concat([p["tt"] for p in P], ignore_index=True)
    info = pd.concat([p["info"] for p in P], ignore_index=True)
    ks = {(int(p["rows"]["rep"].iloc[0]), int(p["rows"]["fold"].iloc[0])): p["ks"] for p in P}
    mrows = None
    md = OUT / out / "mdn" / tag
    if mdn and md.exists():
        M = [pickle.load(open(f, "rb")) for f in sorted(md.glob(f"{target}_r*_f*.pkl"))]
        if M:
            mrows = pd.concat([p["rows"] for p in M], ignore_index=True)
            info = pd.concat([info] + [p["info"] for p in M], ignore_index=True)
    return dict(rows=rows, tt=tt, info=info, ks=ks, mrows=mrows, n_files=len(files))


def assemble(D):
    """Rows with the test attributes; arm 'fstar' = rows of the label-free selected base; terc_pred from the base's own predictions."""
    tt = D["tt"]; keep = ["rep", "fold", "i", "wb", "scene", "region_ho", "ctr", "terc_true", "fstar", "y"] + [c for c in tt.columns if c.startswith("tp_")]
    R = D["rows"]
    if D["mrows"] is not None:
        R = pd.concat([R, D["mrows"]], ignore_index=True)
    for c in ("base", "method"):
        R[c] = R[c].astype(str)
    R = R.merge(tt[keep], on=["rep", "fold", "i"], how="left")
    fs = R["base"].eq(R["fstar"])
    star = R[fs].assign(base="fstar")
    R = pd.concat([R, star], ignore_index=True)
    own = R["base"].where(R["base"].isin(["f0", "f_aug10", "f3", "f3_aug10"]), R["fstar"]).where(R["base"] != "fstar", R["fstar"])
    tpm = np.full(len(R), -1)
    for b in ("f0", "f_aug10", "f3", "f3_aug10"):
        if f"tp_{b}" in R:
            m = own.eq(b).to_numpy(); tpm[m] = R.loc[m, f"tp_{b}"].to_numpy()
    R["terc_pred"] = tpm
    return R


# ------------------------------------------------------------------------------------------------------ bootstrap machinery
class Boot:
    """Tables of per-(rep, WB) sums for each key; common two-stage draws across keys so paired differences use the same draw."""

    def __init__(self, R: pd.DataFrame, seed: int = 0):
        self.uni = R[["rep", "wb"]].drop_duplicates().sort_values(["rep", "wb"]).reset_index(drop=True)
        self.reps = np.sort(self.uni["rep"].unique())
        self.ri = {r: i for i, r in enumerate(self.reps)}
        self.uni["ri"] = self.uni["rep"].map(self.ri); self.uni["wi"] = self.uni.groupby("rep").cumcount()
        self.nwb = self.uni.groupby("ri").size().reindex(range(len(self.reps))).to_numpy()
        self.W = int(self.nwb.max())
        self.seed, self._draws, self._tab, self._cache = seed, {}, {}, {}
        self.R = R.assign(one=1.0, fin=1 - R["inf"], ws=R["w"] * (1 - R["inf"]), ss=R["isc"] * (1 - R["inf"]), cf=R["cov"] * (1 - R["inf"]))

    def table(self, base, method, mask=None):
        k = (base, method, None if mask is None else (mask[0], mask[1]))
        if k in self._tab:
            return self._tab[k]
        d = self.R[(self.R["base"] == base) & (self.R["method"] == method)]
        if mask is not None:
            d = d[d[mask[0]] == mask[1]]
        A = np.zeros((7, len(self.reps), self.W))
        if len(d):
            g = d.groupby(["rep", "wb"])[["one", "cov", "inf", "fin", "ws", "ss", "cf"]].sum().reset_index().merge(self.uni, on=["rep", "wb"])
            A[:, g["ri"].to_numpy(), g["wi"].to_numpy()] = g[["one", "cov", "inf", "fin", "ws", "ss", "cf"]].to_numpy().T
        present = np.zeros(len(self.reps), bool)
        present[d["rep"].map(self.ri).dropna().astype(int).unique()] = True if len(d) else False
        self._tab[k] = (A, present)
        return self._tab[k]

    def draws(self, allowed):
        key = tuple(allowed)
        if key not in self._draws:
            rng = np.random.default_rng(self.seed)
            rs = rng.choice(np.array(allowed), NB)
            idx = np.full((NB, self.W), -1)
            for b, r in enumerate(rs):
                n = self.nwb[r]; idx[b, :n] = rng.integers(0, n, n)
            self._draws[key] = (rs, idx)
        return self._draws[key]

    @staticmethod
    def _stat(V, M, kind):
        n, c, i, fin, ws, ss, cf = V
        with np.errstate(invalid="ignore", divide="ignore"):
            if kind == "cov_wb":
                ok = (n > 0) & M
                return (np.where(ok, c / np.where(n > 0, n, 1), 0).sum(-1)) / ok.sum(-1)
            if kind == "cov_s":
                return (c * M).sum(-1) / (n * M).sum(-1)
            if kind == "width":
                return (ws * M).sum(-1) / (fin * M).sum(-1)
            if kind == "iscore":
                return (ss * M).sum(-1) / (fin * M).sum(-1)
            if kind == "cov_fin":
                return (cf * M).sum(-1) / (fin * M).sum(-1)
            if kind == "inf":
                return (i * M).sum(-1) / (n * M).sum(-1)
        raise ValueError(kind)

    def per_rep(self, A, kind):
        M = np.ones((len(self.reps), self.W), bool)
        for r in range(len(self.reps)):
            M[r, self.nwb[r]:] = False
        return self._stat(A, M, kind)    # (R,)

    def boot(self, keys, kind, allowed=None):
        """Bootstrap vector (NB,) of a metric, or of a paired difference when keys = ((base, method[, mask]), (base2, method2[, mask])) -> first minus second."""
        tabs = [self.table(*k) for k in keys]
        pres = np.all([t[1] for t in tabs], axis=0)
        allowed = np.flatnonzero(pres) if allowed is None else np.intersect1d(allowed, np.flatnonzero(pres))
        if len(allowed) == 0:
            return None, None, allowed
        rs, idx = self.draws(allowed)
        M = idx >= 0; ii = np.where(M, idx, 0)
        vals = []
        for A, _ in tabs:
            V = A[:, rs[:, None], ii]            # (6, NB, W)
            vals.append(self._stat(V, M, kind))
        pr = [self.per_rep(A, kind)[allowed] for A, _ in tabs]
        if len(keys) == 1:
            return vals[0], pr[0], allowed
        return vals[0] - vals[1], pr[0] - pr[1], allowed


def ci(x):
    x = x[np.isfinite(x)]
    return (np.percentile(x, 2.5), np.percentile(x, 97.5)) if len(x) else (np.nan, np.nan)


def est(pr):
    return float(np.nanmean(pr)) if pr is not None and len(pr) else np.nan


def one(bt, key, kind, allowed=None):
    v, pr, al = bt.boot([key], kind, allowed)
    if v is None:
        return dict(est=np.nan, lo=np.nan, hi=np.nan, rep_lo=np.nan, rep_hi=np.nan, n_reps=0)
    lo, hi = ci(v)
    return dict(est=est(pr), lo=lo, hi=hi, rep_lo=float(np.nanpercentile(pr, 2.5)), rep_hi=float(np.nanpercentile(pr, 97.5)), n_reps=len(al))


def diff(bt, k1, k2, kind, allowed=None):
    v, pr, al = bt.boot([k1, k2], kind, allowed)
    if v is None:
        return dict(est=np.nan, lo=np.nan, hi=np.nan, p_le0=np.nan, n_reps=0)
    lo, hi = ci(v)
    return dict(est=est(pr), lo=lo, hi=hi, p_le0=float((1 + np.sum(v >= 0)) / (NB + 1)), n_reps=len(al), p_ge0=float((1 + np.sum(v <= 0)) / (NB + 1)))


# ------------------------------------------------------------------------------------------------------ analysis
def holm(ps, alpha=0.05):
    o = np.argsort(ps); rej = np.zeros(len(ps), bool); m = len(ps)
    for rank, j in enumerate(o):
        if ps[j] <= alpha / (m - rank):
            rej[j] = True
        else:
            break
    return rej


def analyze_target(out, tag, target, D, outdir):
    R = assemble(D); bt = Boot(R)
    meths = sorted(R["method"].unique())
    summ, paired, terc, reg, hyp = [], [], [], [], []
    bases = [b for b in ("fstar", "f0", "f_aug10", "f3", "f3_aug10", "qr", "ref", "mdn") if (R["base"] == b).any()]
    # ---- summary
    for b in bases:
        for m in sorted(R.loc[R["base"] == b, "method"].unique()):
            row = dict(target=target, base=b, method=m)
            for kind in KINDS:
                r = one(bt, (b, m), kind)
                row.update({f"{kind}": r["est"], f"{kind}_lo": r["lo"], f"{kind}_hi": r["hi"], f"{kind}_rep_lo": r["rep_lo"], f"{kind}_rep_hi": r["rep_hi"]})
            row["n_reps"] = r["n_reps"]; row["width_factor"] = 10 ** row["width"]
            summ.append(row)
    S = pd.DataFrame(summ)
    # ---- paired differences vs B2 under the same base, and the named comparisons
    cmp_core = ["TRC", "B1", "B3", "B8", "TRC_o", "TRC_iid", "TRC_gauss", "TRC_lam", "TRC_wrongproc"]
    cmp_core += [f"{k}_m{m}" for m in list(MS) + ["all"] for k in ("TRC", "B4", "B4all", "B11")]
    for b in ("fstar", "f0", "f_aug10", "f3"):
        for m in cmp_core:
            if not ((R["base"] == b) & (R["method"] == m)).any() or not ((R["base"] == b) & (R["method"] == "B2")).any():
                continue
            for kind in ("cov_wb", "iscore", "width"):
                paired.append(dict(target=target, base=b, a=m, b="B2", metric=kind, **diff(bt, (b, m), (b, "B2"), kind)))
    for m in ("B7",):
        for kind in ("cov_wb", "iscore", "width"):
            paired.append(dict(target=target, base="fstar|qr", a="TRC", b=m, metric=kind, **diff(bt, ("fstar", "TRC"), ("qr", m), kind)))
    for m in ("B9", "B10", "TRC_MDN"):
        if (R["base"] == "mdn").any():
            for kind in ("cov_wb", "iscore", "width"):
                paired.append(dict(target=target, base="fstar|mdn", a="TRC", b=m, metric=kind, **diff(bt, ("fstar", "TRC"), ("mdn", m), kind)))
    for m in ("B2_MDN",):
        if (R["base"] == "mdn").any():
            for kind in ("cov_wb", "iscore", "width"):
                paired.append(dict(target=target, base="mdn", a="TRC_MDN", b=m, metric=kind, **diff(bt, ("mdn", "TRC_MDN"), ("mdn", m), kind)))
    # matched budget TRC_m vs B4_m (valid), B4all_m, B11_m
    for m in list(MS) + ["all"]:
        for other in ("B4", "B4all", "B11"):
            if ((R["base"] == "fstar") & (R["method"] == f"{other}_m{m}")).any():
                for kind in ("cov_wb", "iscore", "width"):
                    paired.append(dict(target=target, base="fstar", a=f"TRC_m{m}", b=f"{other}_m{m}", metric=kind, **diff(bt, ("fstar", f"TRC_m{m}"), ("fstar", f"{other}_m{m}"), kind)))
    Pd = pd.DataFrame(paired)
    # ---- delta decomposition (paired, same samples): Delta_pop = (1-a) - cov(ins); Delta_AC = cov(ins) - cov(sat); B2 and the MDN split
    dec = []
    for b, mi, ms_ in (("fstar", "B2_ins", "B2"), ("f0", "B2_ins", "B2"), ("f_aug10", "B2_ins", "B2"), ("f3", "B2_ins", "B2"), ("mdn", "B2_MDN_ins", "B2_MDN")):
        if not ((R["base"] == b) & (R["method"] == mi)).any():
            continue
        r1 = diff(bt, (b, mi), (b, ms_), "cov_wb")
        cin = one(bt, (b, mi), "cov_wb")
        v, pr, al = bt.boot([(b, mi)], "cov_wb")
        dp = ci((1 - ALPHA) - v)
        dec.append(dict(target=target, base=b, cov_ins=cin["est"], cov_sat=one(bt, (b, ms_), "cov_wb")["est"], delta_pop=(1 - ALPHA) - cin["est"], delta_pop_lo=dp[0], delta_pop_hi=dp[1],
                        delta_AC=r1["est"], delta_AC_lo=r1["lo"], delta_AC_hi=r1["hi"], n_reps=r1["n_reps"]))
    Dd = pd.DataFrame(dec)
    # ---- terciles (true and predicted), base fstar
    for kind_t in ("terc_true", "terc_pred"):
        for t in (0, 1, 2):
            for m in ("B1", "B2", "B3", "B7", "B8", "TRC", "TRC_o"):
                bb = "qr" if m == "B7" else "fstar"
                if not ((R["base"] == bb) & (R["method"] == m)).any():
                    continue
                if kind_t == "terc_pred" and bb == "qr":
                    pass
                r = one(bt, (bb, m, (kind_t, t)), "cov_wb")
                terc.append(dict(target=target, tercile_kind=kind_t, tercile=t, base=bb, method=m, **r))
            if kind_t == "terc_true" or True:
                d_ = diff(bt, ("fstar", "TRC", (kind_t, t)), ("fstar", "B2", (kind_t, t)), "cov_wb")
                terc.append(dict(target=target, tercile_kind=kind_t, tercile=t, base="fstar", method="TRC-B2", **{k: d_[k] for k in ("est", "lo", "hi", "n_reps")}))
    Tt = pd.DataFrame(terc)
    # ---- region (random scheme: coverage by region of the test water bodies)
    for rg in sorted(R["region_ho"].dropna().unique()):
        for m in ("B2", "TRC", "B8", "B7"):
            bb = "qr" if m == "B7" else "fstar"
            if ((R["base"] == bb) & (R["method"] == m)).any():
                reg.append(dict(target=target, region=rg, base=bb, method=m, **one(bt, (bb, m, ("region_ho", rg)), "cov_wb"),
                                n_wb=int(R[(R["base"] == "fstar") & (R["method"] == "B2") & (R["region_ho"] == rg)]["wb"].nunique())))
    Rg = pd.DataFrame(reg)
    # ---- hypotheses (primary base fstar)
    def pt(k, kind):
        return one(bt, k, kind)
    H = []
    B2 = ("fstar", "B2"); TRC = ("fstar", "TRC")
    d = diff(bt, ("f0", "B2_ins"), ("f0", "B2"), "cov_wb")
    H.append(dict(target=target, hyp="H11", what="Delta_AC(B2, f0) > 0 (clean base, A2-0.10)", est=d["est"], lo=d["lo"], hi=d["hi"], rule="CI lower > 0", verdict="supported" if d["lo"] > 0 else "not supported"))
    d = diff(bt, ("fstar", "B2_ins"), B2, "cov_wb")
    H.append(dict(target=target, hyp="H11_fstar", what="Delta_AC(B2, f*) (descriptive)", est=d["est"], lo=d["lo"], hi=d["hi"], rule="descriptive", verdict="descriptive"))
    for nm, b6, b3 in (("H12", "f0", "f3"), ("H12_fstar", "fstar", "f3")):
        v1, p1, a1 = bt.boot([(b6, "B2_ins"), (b6, "B2")], "cov_wb")
        v3, p3, a3 = bt.boot([(b3, "B2_ins"), (b3, "B2")], "cov_wb")
        if v1 is not None and v3 is not None:
            al = np.intersect1d(a1, a3); v1, p1, _ = bt.boot([(b6, "B2_ins"), (b6, "B2")], "cov_wb", al); v3, p3, _ = bt.boot([(b3, "B2_ins"), (b3, "B2")], "cov_wb", al)
            lo, hi = ci(v1 - v3)
            main_ = nm == "H12"
            H.append(dict(target=target, hyp=nm, what=f"Delta_AC({b6}) - Delta_AC(3-band f0) > 0" + ("" if main_ else " (descriptive)"), est=est(p1 - p3), lo=lo, hi=hi,
                          rule="CI lower > 0" if main_ else "descriptive", verdict=("supported" if lo > 0 else "not supported") if main_ else "descriptive"))
    r = pt(TRC, "cov_wb"); inf_trc = pt(TRC, "inf")["est"]
    ok13 = (r["lo"] >= 0.85) and (r["est"] <= 0.95)
    H.append(dict(target=target, hyp="H13", what="TRC coverage CI lower >= 0.85 and point <= 0.95", est=r["est"], lo=r["lo"], hi=r["hi"], rule="lo>=0.85 & est<=0.95",
                  verdict="supported" if ok13 else "not supported", note=f"inf share {inf_trc:.3f}"))
    d = diff(bt, TRC, B2, "iscore")
    nf = inf_trc > 0.5
    ok14 = (d["hi"] < 0) and not nf
    H.append(dict(target=target, hyp="H14", what="interval score TRC - B2 < 0", est=d["est"], lo=d["lo"], hi=d["hi"], rule="CI upper < 0 (and inf share <= 0.5)", verdict="supported" if ok14 else "not supported"))
    d = diff(bt, TRC, ("f0", "B2"), "iscore")
    H.append(dict(target=target, hyp="H14b", what="interval score TRC(f*) - B2(f0) < 0 (secondary)", est=d["est"], lo=d["lo"], hi=d["hi"], rule="CI upper < 0", verdict="supported" if (d["hi"] < 0 and not nf) else "not supported"))
    H.append(dict(target=target, hyp="H13&H14", what="method claim (intersection-union)", est=np.nan, lo=np.nan, hi=np.nan, rule="H13 and H14", verdict="supported" if (ok13 and ok14) else "not supported"))
    comps = [("B7", ("qr", "B7")), ("B8", ("fstar", "B8")), ("B9", ("mdn", "B9")), ("B10", ("mdn", "B10"))]
    pv, rows15 = [], []
    for nm, key in comps:
        dd = diff(bt, TRC, key, "iscore")
        pv.append(dd["p_le0"] if np.isfinite(dd["p_le0"]) else 1.0); rows15.append((nm, dd))
    rej = holm(np.array(pv))
    for (nm, dd), p, rj in zip(rows15, pv, rej):
        inf_o = pt(dict(B7=("qr", "B7"), B8=("fstar", "B8"), B9=("mdn", "B9"), B10=("mdn", "B10"))[nm], "inf")["est"] if dd["n_reps"] else np.nan
        H.append(dict(target=target, hyp=f"H15:{nm}", what=f"interval score TRC - {nm} < 0 (Holm over 4)", est=dd["est"], lo=dd["lo"], hi=dd["hi"], p_one_sided=p, rule="Holm 0.05",
                      verdict=("supported" if rj and not nf else "not supported") if dd["n_reps"] else "not run", note=f"{nm} inf share {inf_o:.3f}; reps {dd['n_reps']}"))
    for m in (10, 20, 40, "all"):
        k1, k2 = ("fstar", f"TRC_m{m}"), ("fstar", f"B4_m{m}")
        if ((R["base"] == "fstar") & (R["method"] == k2[1])).any():
            dd = diff(bt, k1, k2, "iscore"); infb = pt(k2, "inf")["est"]
            H.append(dict(target=target, hyp=f"H16:m{m}", what=f"interval score TRC_m - B4_m < 0 (m={m})", est=dd["est"], lo=dd["lo"], hi=dd["hi"], rule="CI upper < 0" + ("" if m in (10, 20) else " (descriptive)"),
                          verdict=("supported" if dd["hi"] < 0 and infb <= 0.5 else "not supported") if m in (10, 20) else "descriptive", note=f"B4_m inf share {infb:.3f}"))
    dd = diff(bt, ("fstar|t", "TRC", ("terc_true", 0)) if False else ("fstar", "TRC", ("terc_true", 0)), ("fstar", "B2", ("terc_true", 0)), "cov_wb")
    H.append(dict(target=target, hyp="H19", what="lowest-tercile (true) coverage TRC - B2 > 0", est=dd["est"], lo=dd["lo"], hi=dd["hi"], rule="CI lower > 0", verdict="supported" if dd["lo"] > 0 else "not supported"))
    Hy = pd.DataFrame(H)
    # ---- per WB and per scene (base fstar, per-sample unique test samples pooled over repetitions)
    pw, ps = [], []
    for m in ("B2", "TRC", "B8"):
        d_ = R[(R["base"] == "fstar") & (R["method"] == m)]
        g = d_.groupby("wb").agg(n_samples=("i", "nunique"), n_rows=("cov", "size"), cov=("cov", "mean")).reset_index().assign(target=target, method=m)
        pw.append(g[g["n_samples"] >= 5])
        g = d_.groupby("scene").agg(n_samples=("i", "nunique"), n_rows=("cov", "size"), cov=("cov", "mean")).reset_index().assign(target=target, method=m)
        ps.append(g[g["n_samples"] >= 3])
    PW, PS = pd.concat(pw), pd.concat(ps)
    for nm, T_ in (("per_wb", PW), ("per_scene", PS)):
        T_.to_csv(outdir / f"{nm}_{target}.csv", index=False)
    S.to_csv(outdir / f"summary_{target}.csv", index=False); Pd.to_csv(outdir / f"paired_{target}.csv", index=False); Dd.to_csv(outdir / f"decomposition_{target}.csv", index=False)
    Tt.to_csv(outdir / f"per_tercile_{target}.csv", index=False); Rg.to_csv(outdir / f"per_region_{target}.csv", index=False); Hy.to_csv(outdir / f"hypotheses_{target}.csv", index=False)
    dist = pd.concat([PW.groupby("method")["cov"].agg(n="size", median="median", q10=lambda x: x.quantile(.1), share_below_070=lambda x: (x < 0.7).mean()).assign(unit="wb"),
                      PS.groupby("method")["cov"].agg(n="size", median="median", q10=lambda x: x.quantile(.1), share_below_070=lambda x: (x < 0.7).mean()).assign(unit="scene")]).reset_index().assign(target=target)
    dist.to_csv(outdir / f"dist_wb_scene_{target}.csv", index=False)
    # ---- d_KS with WB-block bootstrap (TRC scores of the calibration units vs satellite scores of the test samples), per repetition pooled over folds
    ksr = []
    info = D["info"]; ib = info[info["kind"] == "base"]
    rng = np.random.default_rng(1)
    for b in ("f0", "f_aug10", "f3"):
        per = []
        for rep in sorted({k[0] for k in D["ks"]}):
            parts = [(D["ks"][k][b], k) for k in D["ks"] if k[0] == rep and b in D["ks"][k]]
            if not parts:
                continue
            St = np.concatenate([p["S_tilde"] for p, _ in parts]); wC = np.concatenate([p["wbC"] for p, _ in parts])
            Ss = np.concatenate([p["S_sat"] for p, _ in parts])
            wT = np.concatenate([D["tt"][(D["tt"]["rep"] == rep) & (D["tt"]["fold"] == k[1])]["wb"].to_numpy() for _, k in parts])
            per.append((St, wC, Ss, wT))
        if not per:
            continue
        from src.relaunch.r4a2.run import ks_stat
        pt_ = [ks_stat(St, Ss) for St, wC, Ss, wT in per]
        bs = []
        for _ in range(500):
            St, wC, Ss, wT = per[rng.integers(len(per))]
            uc, ut = np.unique(wC), np.unique(wT)
            cs = rng.choice(uc, len(uc)); ts = rng.choice(ut, len(ut))
            ic = np.concatenate([np.flatnonzero(wC == u) for u in cs]); it = np.concatenate([np.flatnonzero(wT == u) for u in ts])
            bs.append(ks_stat(St[ic], Ss[it]))
        gap = []
        for rep in range(len(per)):
            pass
        ksr.append(dict(target=target, base=b, d_ks_mean=float(np.mean(pt_)), d_ks_lo=float(np.percentile(bs, 2.5)), d_ks_hi=float(np.percentile(bs, 97.5)), n_reps=len(per)))
    Kd = pd.DataFrame(ksr); Kd.to_csv(outdir / f"dks_{target}.csv", index=False)
    # d_KS vs observed TRC coverage gap, per (rep, fold) unit pooled over bases (descriptive Spearman)
    sp = []
    if len(ib):
        cf = R[(R["base"].isin(["f0", "f_aug10", "f3"])) & (R["method"] == "TRC")].groupby(["base", "rep", "fold"])["cov"].mean().reset_index().rename(columns={"cov": "cov_trc"})
        u = ib.merge(cf, on=["base", "rep", "fold"])
        if len(u) > 5:
            rho, p = spearmanr(u["d_ks"], (1 - ALPHA) - u["cov_trc"])
            sp.append(dict(target=target, n_units=len(u), spearman_dks_vs_gap=float(rho), p=float(p)))
    pd.DataFrame(sp).to_csv(outdir / f"dks_vs_gap_{target}.csv", index=False)
    # leakage / roles summary and selection
    sel = info[info["kind"] == "select"].groupby("base").agg(selected_share=("selected", "mean"), medae_pert=("medae_pert_cal", "mean")).reset_index().assign(target=target)
    sel.to_csv(outdir / f"selection_{target}.csv", index=False)
    cols_ = [c for c in ("mae_sat", "mae_ins", "mae_const", "d_ks", "n_test", "n_cal", "n_P") if c in ib.columns and ib[c].notna().any()]
    inf_base = ib.groupby("base")[cols_].mean().reset_index().assign(target=target)
    inf_base.to_csv(outdir / f"base_errors_{target}.csv", index=False)
    return S, Pd, Dd, Hy


def a4_diagnostic(ctx, target, outdir):
    """Partial Spearman of ||r|| and of r_b with y given z(x) (ln in situ spectrum, standardised) on the labelled pairs (descriptive)."""
    d = ctx.pairs[ctx.pairs[f"y_{target}"].notna()]
    ins = d[[f"ins_B{k}" for k in range(1, 7)]].to_numpy(float); sat = d[[f"sat_B{k}" for k in range(1, 7)]].to_numpy(float)
    r = np.log(sat) - np.log(ins); L = np.log(ins); Z = (L - L.mean(0)) / L.std(0)
    y = d[f"y_{target}"].to_numpy(float)
    def prank(a):
        ra = rankdata(a); Zr = np.column_stack([rankdata(z) for z in Z.T]); X = np.column_stack([np.ones(len(a)), Zr])
        return ra - X @ np.linalg.lstsq(X, ra, rcond=None)[0]
    ry = prank(y); rows = []
    for nm, v in [("norm_r", np.linalg.norm(r, axis=1))] + [(f"r_B{k + 1}", r[:, k]) for k in range(6)]:
        rv = prank(v); c = float(np.corrcoef(rv, ry)[0, 1])
        n = len(y); t = c * np.sqrt((n - 8) / max(1 - c * c, 1e-12))
        from scipy.stats import t as tdist
        rows.append(dict(target=target, variable=nm, partial_spearman=c, n=n, p=float(2 * tdist.sf(abs(t), n - 8))))
    pd.DataFrame(rows).to_csv(outdir / f"a4_{target}.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="dev_sen2cor_v0"); ap.add_argument("--tag", default="loose_random"); ap.add_argument("--targets", default="Chla,TSS")
    ap.add_argument("--input", default="sen2cor"); ap.add_argument("--protocol", default="loose"); ap.add_argument("--acolite-file", default=None); ap.add_argument("--acolite-rhow", action="store_true")
    a = ap.parse_args()
    outdir = OUT / a.out / "analysis" / a.tag; outdir.mkdir(parents=True, exist_ok=True)
    for t in a.targets.split(","):
        D = load(a.out, a.tag, t)
        if D is None:
            print("no results for", t); continue
        if a.tag.endswith("random") or a.tag == "aquacorr":
            S, Pd, Dd, Hy = analyze_target(a.out, a.tag, t, D, outdir)
            print(t, "files", D["n_files"]); print(Hy.to_string())
        else:
            holdout(a.out, a.tag, t, D, outdir)
        if a.tag.endswith("random"):
            from src.relaunch.r4a2.run import Ctx
            a4_diagnostic(Ctx(a.input, a.protocol, a.acolite_file, a.acolite_rhow), t, outdir)


def holdout(out, tag, target, D, outdir):
    """Region / contributor hold-out (descriptive): coverage, width and interval score of the main methods per held-out group, mean over repetitions."""
    R = assemble(D); R = R[R["base"].isin(["fstar", "qr", "ref"]) & R["method"].isin(["B1", "B2", "B3", "B7", "B8", "TRC", "TRC_o", "B2_ins"])]
    key = "region_ho" if "region" in tag else "ctr"
    g = R.groupby([key, "base", "method", "rep", "wb"]).agg(n=("cov", "size"), c=("cov", "sum"), w=("w", "mean"), s=("isc", "mean"), i=("inf", "mean")).reset_index().assign(cw=lambda d: d["c"] / d["n"])
    h = g.groupby([key, "base", "method", "rep"]).agg(cov_wb=("cw", "mean"), width=("w", "mean"), iscore=("s", "mean"), inf=("i", "mean"), n_wb=("wb", "nunique")).reset_index()
    h = h.groupby([key, "base", "method"]).agg(cov_wb=("cov_wb", "mean"), cov_rep_lo=("cov_wb", lambda x: x.quantile(.025)), cov_rep_hi=("cov_wb", lambda x: x.quantile(.975)), width=("width", "mean"), iscore=("iscore", "mean"), inf=("inf", "mean"), n_wb=("n_wb", "mean"), n_reps=("rep", "nunique")).reset_index().assign(target=target)
    h.to_csv(outdir / f"holdout_{target}.csv", index=False)


if __name__ == "__main__":
    main()
