"""Summaries for the R4 pilot (v0): q diagnostics, per-target tables with water-body bootstrap CIs, per-class, leakage."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from src.relaunch.methods import ACResidualModel

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "relaunch_pilot_v0"
MSI = ["msi_B1", "msi_B2", "msi_B3", "msi_B4", "msi_B5", "msi_B6"]
NB = 1000


def qdiag():
    P = pd.read_csv(OUT / "pair_table_v0.csv")
    P = P[P["complete_msi"].astype(bool) & np.all([P[f"sat_{c}"] > 0 for c in MSI], axis=0)].reset_index(drop=True)
    X = P[[f"ins_{c}" for c in MSI]].to_numpy()
    R = np.log(P[[f"sat_{c}" for c in MSI]].to_numpy() / X)
    pm, gm, cov80 = np.zeros_like(R), np.zeros_like(R), np.zeros_like(R)
    for a, b in GroupKFold(5).split(X, groups=P["wb_group"]):
        m = ACResidualModel(k=15).fit(X[a], R[a])
        pm[b] = m.mean_residual(X[b]); gm[b] = R[a].mean(0)
        idx = m._nbrs(X[b]); nb = m.R_[idx]                      # (n_b, k, bands)
        lo, hi = np.quantile(nb, 0.1, axis=1), np.quantile(nb, 0.9, axis=1)
        cov80[b] = (R[b] >= lo) & (R[b] <= hi)
    rows = []
    for j, c in enumerate(MSI):
        mse_g, mse_k = np.mean((R[:, j] - gm[:, j]) ** 2), np.mean((R[:, j] - pm[:, j]) ** 2)
        rows.append(dict(band=c, n_pairs=len(P), n_wb=P["wb_group"].nunique(), mean_log_ratio=R[:, j].mean(), sd_log_ratio=R[:, j].std(),
                         mse_global_mean=mse_g, mse_knn_mean=mse_k, skill_vs_global=1 - mse_k / mse_g, knn_nominal80_coverage=cov80[:, j].mean()))
    pd.DataFrame(rows).to_csv(OUT / "q_diagnostics_v0.csv", index=False)
    return pd.DataFrame(rows)


def boot(w, keys, rng):
    """w: per-(group, wb) sums. Returns dict of cov, width, iscore, inf with bootstrap CI over water bodies."""
    per = w.groupby("wb")[["n", "n_cov", "n_inf", "w_sum", "is_sum"]].sum()
    A = per.to_numpy(float)

    def stat(M):
        n, c, i, ws, isum = M.sum(0)
        return [c / n, ws / max(n - i, 1) if n - i > 0 else np.nan, isum / max(n - i, 1) if n - i > 0 else np.nan, i / n]

    base = stat(A)
    bs = np.array([stat(A[rng.integers(0, len(A), len(A))]) for _ in range(NB)])
    ci = np.nanpercentile(bs, [2.5, 97.5], axis=0)
    return base, ci, per


def main():
    rng = np.random.default_rng(0)
    qd = qdiag()
    wb = pd.read_csv(OUT / "wb_agg_v0.csv")
    cl = pd.read_csv(OUT / "class_agg_v0.csv")
    diag = pd.read_csv(OUT / "diag_v0.csv")
    lk = pd.read_csv(OUT / "leakage_check_v0.csv")
    rows = []
    for (t, u, k, m), w in wb.groupby(["target", "universe", "k", "method"]):
        base, ci, per = boot(w, None, rng)
        nrep = w["rep"].nunique()
        rows.append(dict(target=t, universe=u, k=k, method=m, n_reps=nrep, rows_per_rep=w["n"].sum() / nrep,
                         test_wb_distinct=len(per), coverage=base[0], cov_lo=ci[0, 0], cov_hi=ci[1, 0],
                         width_log10_finite=base[1], width_lo=ci[0, 1], width_hi=ci[1, 1], interval_score_finite=base[2],
                         inf_share=base[3], inf_lo=ci[0, 3], inf_hi=ci[1, 3]))
    S = pd.DataFrame(rows)
    # per-rep fraction of reps with finite intervals for anchor methods
    S.to_csv(OUT / "summary_v0.csv", index=False)
    C = cl.groupby(["target", "universe", "k", "method", "cls"])[["n", "n_cov", "n_inf", "w_sum"]].sum().reset_index()
    C["coverage"] = C.n_cov / C.n; C["width_finite"] = C.w_sum / (C.n - C.n_inf).replace(0, np.nan); C["inf_share"] = C.n_inf / C.n
    C.to_csv(OUT / "per_class_v0.csv", index=False)
    D = diag.groupby(["target", "universe"]).agg(
        reps=("rep", "size"), K_mean=("K", "mean"), n_train_wb=("n_train_wb", "mean"), n_cal_wb=("n_cal_wb", "mean"),
        n_q_wb=("n_q_wb", "mean"), n_q_pairs=("n_q_pairs", "mean"), n_L_wb=("n_L_wb", "mean"), n_L_rows=("n_L_rows", "mean"),
        ks_sim_vs_real=("ks_sim_vs_real", "mean"), ks_insitu_vs_real=("ks_insitu_vs_real", "mean"),
        mae_f_sat=("mae_f_sat", "mean"), mae_f_insitu=("mae_f_insitu", "mean"), mae_const=("mae_const", "mean"),
        mondrian_fallback_rows=("mondrian_fallback_rows", "mean")).reset_index()
    D.to_csv(OUT / "diag_summary_v0.csv", index=False)
    icols = [c for c in lk.columns if "&" in c]
    L = lk.groupby(["target", "universe"]).agg(n_checks=("rep", "size"), **{f"max_{c}": (c, "max") for c in icols},
                                               min_train=("n_train_wb", "min"), min_cal=("n_cal_wb", "min"), min_qfit=("n_qfit_wb", "min"),
                                               min_anchor=("n_anchor_wb", "min"), min_test=("n_test_wb", "min")).reset_index()
    L.to_csv(OUT / "leakage_summary_v0.csv", index=False)
    # paired comparison on identical test sets (same rep, k): M2 against B2 and B4
    g = wb.groupby(["target", "universe", "k", "rep", "method"])[["n", "n_cov", "n_inf", "w_sum"]].sum().reset_index()
    g["cov"] = g.n_cov / g.n; g["wid"] = g.w_sum / (g.n - g.n_inf).replace(0, np.nan)
    pc = g.pivot_table(index=["target", "universe", "k", "rep"], columns="method", values=["cov", "wid"]).reset_index()
    pr = []
    for (t, u, k), d in pc.groupby([("target", ""), ("universe", ""), ("k", "")]):
        for ref in ("B2_split_insitu", "B4_sat_anchor"):
            for m in ("M2_O5", "M1_gcc_stageA"):
                dw = (d[("wid", m)] / d[("wid", ref)]).replace([np.inf, -np.inf], np.nan).dropna()
                dc = (d[("cov", m)] - d[("cov", ref)]).dropna()
                pr.append(dict(target=t, universe=u, k=k, method=m, ref=ref, n_reps=len(d), median_width_ratio=dw.median() if len(dw) else np.nan,
                               frac_reps_narrower=(dw < 1).mean() if len(dw) else np.nan, mean_cov_diff=dc.mean(),
                               frac_reps_cov_ge_090=(d[("cov", m)] >= 0.9).mean()))
    pd.DataFrame(pr).to_csv(OUT / "paired_vs_baselines_v0.csv", index=False)
    fm = lambda x: f"{x:.3f}" if pd.notna(x) else "NA"
    md = ["## Table: q diagnostics (leave-water-body-out, 5-fold)\n", qd.round(3).to_markdown(index=False), "\n"]
    for t in sorted(S.target.unique()):
        for u in ("strict", "loose"):
            s = S[(S.target == t) & (S.universe == u)].copy()
            s["coverage"] = [f"{fm(a)} [{fm(b)}, {fm(c)}]" for a, b, c in zip(s.coverage, s.cov_lo, s.cov_hi)]
            s["width"] = [f"{fm(a)} [{fm(b)}, {fm(c)}]" for a, b, c in zip(s.width_log10_finite, s.width_lo, s.width_hi)]
            s["inf"] = s.inf_share.map(fm); s["IS"] = s.interval_score_finite.map(fm)
            md += [f"\n### {t}, {u} universe (alpha 0.1)\n", s[["k", "method", "test_wb_distinct", "rows_per_rep", "coverage", "width", "IS", "inf"]]
                   .rename(columns={"test_wb_distinct": "test_wb", "rows_per_rep": "rows/rep"}).round(1).to_markdown(index=False)]
    open(OUT / "report_tables_v0.md", "w").write("\n".join(md))
    print(D.round(3).to_string()); print(L.to_string())


if __name__ == "__main__":
    main()
