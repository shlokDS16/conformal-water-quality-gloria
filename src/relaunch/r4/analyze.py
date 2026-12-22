"""R4 summaries: cluster-bootstrap CIs, paired contrasts, per-class and per-tercile coverage, hypothesis verdicts."""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from src.relaunch.r4.run import KS, REPS
from src.relaunch.r4.data import OUT

NB = 1000
METHODS = ["B1_const", "B2_split_insitu", "B3_mondrian", "B4_sat_anchor", "M1", "M2", "M1_aug", "M2_aug", "M1_sen2cor"]
PAIRS = [("M1", "B2_split_insitu"), ("M2", "B2_split_insitu"), ("M2", "B4_sat_anchor"), ("M2", "M1"), ("M1", "B4_sat_anchor"), ("M1", "B3_mondrian"),
         ("B4_sat_anchor", "B2_split_insitu"), ("M1_sen2cor", "M1"), ("M1_aug", "M1"), ("M2_aug", "M2")]


def load(target):
    P = [pickle.load(open(p, "rb")) for p in sorted(REPS.glob(f"{target}_*.pkl"))]
    return {k: pd.concat([p[k] for p in P], ignore_index=True) for k in P[0]}, len(P)


def stats(A):
    n, c, i, w, s = A.sum(0)
    fin = max(n - i, 1)
    cw = np.mean(A[A[:, 0] > 0, 1] / A[A[:, 0] > 0, 0])
    return np.array([c / n, cw, w / fin if n > i else np.nan, s / fin if n > i else np.nan, i / n, (c - i) / fin if n > i else np.nan, n])


NAMES = ["coverage", "coverage_cw", "width", "iscore", "inf_share", "coverage_finite", "n"]


def main():
    rng = np.random.default_rng(0)
    summ, pair, cls_all, terc_all, diag_all, leak_all = [], [], [], [], [], []
    for target in ("Chla", "TSS"):
        D, nreps = load(target)
        cl = D["cl"]
        for k in KS:
            d = cl[cl["k"] == k]
            g = d.groupby(["method", "cluster"]).agg(n=("cov", "size"), c=("cov", "sum"), i=("inf", "sum"), w=("w", "sum"), s=("isc", "sum")).reset_index()
            cid = np.sort(g["cluster"].unique())
            mats = {}
            for m in METHODS:
                gm = g[g["method"] == m]
                if gm.empty:
                    continue
                M = np.zeros((len(cid), 5)); M[np.searchsorted(cid, gm["cluster"].to_numpy())] = gm[["n", "c", "i", "w", "s"]].to_numpy(float)
                mats[m] = M
            base = {m: stats(M) for m, M in mats.items()}
            bs = {m: np.zeros((NB, len(NAMES))) for m in mats}
            for b in range(NB):
                idx = rng.integers(0, len(cid), len(cid))
                for m, M in mats.items():
                    bs[m][b] = stats(M[idx])
            for m in mats:
                lo, hi = np.nanpercentile(bs[m], [2.5, 97.5], axis=0)
                r = dict(target=target, k=k, method=m, n_reps=nreps, test_clusters=len(cid), rows=int(base[m][6]))
                for j, nme in enumerate(NAMES[:6]):
                    r[nme] = base[m][j]; r[nme + "_lo"] = lo[j]; r[nme + "_hi"] = hi[j]
                summ.append(r)
            for a, b_ in PAIRS:
                if a in mats and b_ in mats:
                    dc = bs[a][:, 0] - bs[b_][:, 0]; dcw = bs[a][:, 1] - bs[b_][:, 1]
                    with np.errstate(all="ignore"):
                        wr = bs[a][:, 2] / bs[b_][:, 2]
                    pair.append(dict(target=target, k=k, a=a, b=b_, cov_diff=base[a][0] - base[b_][0], cov_diff_lo=np.percentile(dc, 2.5), cov_diff_hi=np.percentile(dc, 97.5),
                                     covcw_diff=base[a][1] - base[b_][1], covcw_diff_lo=np.percentile(dcw, 2.5), covcw_diff_hi=np.percentile(dcw, 97.5),
                                     width_ratio=base[a][2] / base[b_][2] if base[b_][2] else np.nan,
                                     width_ratio_lo=np.nanpercentile(wr, 2.5) if np.isfinite(wr).any() else np.nan, width_ratio_hi=np.nanpercentile(wr, 97.5) if np.isfinite(wr).any() else np.nan))
        C = D["cls"].groupby(["target", "k", "method", "cls"])[["sw", "swc", "sw_fin", "swc_fin"]].sum().reset_index()
        C["coverage"] = C["swc"] / C["sw"]; C["coverage_finite"] = C["swc_fin"] / C["sw_fin"].replace(0, np.nan); C["abs_dev_from_0.90"] = (C["coverage"] - 0.9).abs()
        cls_all.append(C)
        T = D["terc"].groupby(["target", "k", "method", "terc"])[["n", "n_cov", "n_inf"]].sum().reset_index()
        T["coverage"] = T["n_cov"] / T["n"]; T["inf_share"] = T["n_inf"] / T["n"]; terc_all.append(T)
        diag_all.append(D["diag"]); leak_all.append(D["leak"])
    S, Pp = pd.DataFrame(summ), pd.DataFrame(pair)
    S.to_csv(OUT / "summary.csv", index=False); Pp.to_csv(OUT / "paired.csv", index=False)
    pd.concat(cls_all).to_csv(OUT / "per_class.csv", index=False); pd.concat(terc_all).to_csv(OUT / "per_tercile.csv", index=False)
    pd.concat(diag_all).to_csv(OUT / "diag.csv", index=False); pd.concat(leak_all).to_csv(OUT / "leakage_check.csv", index=False)
    pd.concat(diag_all).drop(columns=["target"]).groupby(pd.concat(diag_all)["target"]).mean(numeric_only=True).drop(columns="rep").to_csv(OUT / "diag_summary.csv")
    L = pd.concat(leak_all); inter_cols = [c for c in L.columns if "&" in c]
    L.groupby("target")[inter_cols].max().to_csv(OUT / "leakage_summary.csv")
    hyp(S, Pp, pd.concat(cls_all))


def hyp(S, P, C):
    rows = []
    g = lambda t, k, m: S[(S.target == t) & (S.k == k) & (S.method == m)].iloc[0]
    pr = lambda t, k, a, b: P[(P.target == t) & (P.k == k) & (P.a == a) & (P.b == b)].iloc[0]
    for t in ("Chla", "TSS"):
        p = pr(t, 0, "M1", "B2_split_insitu"); m1 = g(t, 0, "M1")
        c1, c2 = p.cov_diff > 0 and p.cov_diff_lo > 0, m1.coverage_lo >= 0.85
        rows.append(dict(target=t, hyp="H1", detail=f"cov M1 {m1.coverage:.3f} [{m1.coverage_lo:.3f},{m1.coverage_hi:.3f}]; B2 {g(t,0,'B2_split_insitu').coverage:.3f}; diff {p.cov_diff:.3f} [{p.cov_diff_lo:.3f},{p.cov_diff_hi:.3f}]; M1 infinite share {m1.inf_share:.3f}",
                         verdict="SUPPORTED" if (c1 and c2) else "NOT SUPPORTED", note=f"diff>0 with CI excluding 0: {c1}; M1 CI lower >= 0.85: {c2}"))
        dv = lambda m: C[(C.target == t) & (C.k == 0) & (C.method == m)]["abs_dev_from_0.90"].max()
        rows.append(dict(target=t, hyp="H2", detail=f"max per-class |cov-0.90|: M1 {dv('M1'):.3f}; B2 {dv('B2_split_insitu'):.3f}", verdict="SUPPORTED" if dv("M1") < dv("B2_split_insitu") else "NOT SUPPORTED", note="point estimate, K=3 membership-weighted classes pooled over repetitions"))
        ok, det = True, []
        for k in (10, 20, 50):
            m2, wr = g(t, k, "M2"), pr(t, k, "M2", "B4_sat_anchor")
            ok &= m2.coverage_hi >= 0.90
            det.append(f"k={k}: M2 cov {m2.coverage:.3f} [{m2.coverage_lo:.3f},{m2.coverage_hi:.3f}], B4 cov {g(t,k,'B4_sat_anchor').coverage:.3f}, width ratio M2/B4 {wr.width_ratio:.2f} [{wr.width_ratio_lo:.2f},{wr.width_ratio_hi:.2f}]")
        rows.append(dict(target=t, hyp="H3", detail=" | ".join(det), verdict="SUPPORTED" if ok else "NOT SUPPORTED", note="validity: M2 coverage CI upper bound >= 0.90 at every k in {10,20,50}; width ratio descriptive"))
        p4 = pr(t, 0, "M1_sen2cor", "M1")
        rows.append(dict(target=t, hyp="H4", detail=f"k=0 coverage M1_sen2cor {g(t,0,'M1_sen2cor').coverage:.3f} vs M1 {g(t,0,'M1').coverage:.3f}; diff {p4.cov_diff:.3f} [{p4.cov_diff_lo:.3f},{p4.cov_diff_hi:.3f}]; width ratio {p4.width_ratio:.2f} [{p4.width_ratio_lo:.2f},{p4.width_ratio_hi:.2f}]",
                         verdict="DIFFERS" if (p4.cov_diff_lo > 0 or p4.cov_diff_hi < 0) else "NO DETECTABLE DIFFERENCE", note="descriptive"))
        a1, a2 = pr(t, 0, "M1_aug", "M1"), pr(t, 20, "M2_aug", "M2")
        rows.append(dict(target=t, hyp="H5", detail=f"k=0 M1_aug {g(t,0,'M1_aug').coverage:.3f} vs M1 {g(t,0,'M1').coverage:.3f} (diff {a1.cov_diff:.3f} [{a1.cov_diff_lo:.3f},{a1.cov_diff_hi:.3f}], width ratio {a1.width_ratio:.2f}); k=20 M2_aug {g(t,20,'M2_aug').coverage:.3f} vs M2 {g(t,20,'M2').coverage:.3f} (width ratio {a2.width_ratio:.2f})", verdict="DESCRIPTIVE", note=""))
    pd.DataFrame(rows).to_csv(OUT / "hypotheses.csv", index=False)


if __name__ == "__main__":
    main()
