"""R4 Amendment 1 summaries and verdicts (PREREG_R4_A1.md). Cluster-bootstrap CIs plus repetition-level 95% intervals
(2.5th and 97.5th percentiles over repetitions); full and 5-km-excluded sensitivity versions; H6-H10 verdicts; report."""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd

from src.relaunch.r4.analyze import NAMES, stats
from src.relaunch.r4a1.run import BASES, KS, METHODS, OUT, REPS

NB = 1000
RES = OUT.parents[1] / "research" / "relaunch" / "R4A1_RESULTS.md"
KREP = (0, 20)


def load(target):
    P = [pickle.load(open(p, "rb")) for p in sorted(REPS.glob(f"{target}_*.pkl"))]
    return {k: pd.concat([p[k] for p in P], ignore_index=True) for k in P[0]}, len(P)


def pct(x):
    x = np.asarray(x, float)
    return (np.nanpercentile(x, 2.5), np.nanpercentile(x, 97.5)) if np.isfinite(x).any() else (np.nan, np.nan)


def per_rep(cl):
    g = cl.groupby(["base", "method", "k", "rep"], observed=True).agg(n=("cov", "size"), c=("cov", "sum"), i=("inf", "sum"), w=("w", "sum"), s=("isc", "sum")).reset_index()
    fin = (g["n"] - g["i"]).replace(0, np.nan)
    return g.assign(coverage=g["c"] / g["n"], width=g["w"] / fin, iscore=g["s"] / fin, inf_share=g["i"] / g["n"])[["base", "method", "k", "rep", "coverage", "width", "iscore", "inf_share"]]


def summarize(cl, target, tag, rng):
    rep = per_rep(cl); out = []
    for k in KS:
        d = cl[cl["k"] == k]
        g = d.groupby(["base", "method", "cluster"], observed=True).agg(n=("cov", "size"), c=("cov", "sum"), i=("inf", "sum"), w=("w", "sum"), s=("isc", "sum")).reset_index()
        cid = np.sort(g["cluster"].unique()); mats = {}
        for (b, m), gm in g.groupby(["base", "method"], observed=True):
            M = np.zeros((len(cid), 5)); M[np.searchsorted(cid, gm["cluster"].to_numpy())] = gm[["n", "c", "i", "w", "s"]].to_numpy(float); mats[(b, m)] = M
        base = {key: stats(M) for key, M in mats.items()}
        bs = {key: np.zeros((NB, len(NAMES))) for key in mats}
        with np.errstate(all="ignore"):
            for bb in range(NB):
                idx = rng.integers(0, len(cid), len(cid))
                for key, M in mats.items():
                    bs[key][bb] = stats(M[idx])
            for key in mats:
                lo, hi = np.nanpercentile(bs[key], [2.5, 97.5], axis=0)
                r = dict(target=target, tag=tag, base=key[0], k=k, method=key[1], test_clusters=len(cid))
                for j, nme in enumerate(NAMES[:6]):
                    r[nme] = base[key][j]; r[nme + "_lo"] = lo[j]; r[nme + "_hi"] = hi[j]
                rr = rep[(rep.base == key[0]) & (rep.method == key[1]) & (rep.k == k)]
                for nme in ("coverage", "width", "iscore", "inf_share"):
                    r[nme + "_rep_mean"] = rr[nme].mean(); r[nme + "_rep_lo"], r[nme + "_rep_hi"] = pct(rr[nme])
                out.append(r)
    return pd.DataFrame(out), rep.assign(target=target, tag=tag)


def terc_class(cl, ri, target, tag):
    d = cl[cl["k"].isin(KREP) & cl["method"].isin(["M1", "M1p", "B2_split_insitu", "B5_sim_marginal"])]
    d = d.merge(ri, on=["rep", "cluster"], how="left")
    d = d.assign(**{f"pc{c}": d[f"phi{c}"] * d["cov"] for c in range(3)})
    T = d.groupby(["base", "method", "k", "terc"], observed=True).agg(n=("cov", "size"), coverage=("cov", "mean"), inf_share=("inf", "mean")).reset_index().assign(target=target, tag=tag)
    rows = []
    for key, gg in d.groupby(["base", "method", "k"], observed=True):
        for c in range(3):
            sw = gg[f"phi{c}"].sum(); cv = gg[f"pc{c}"].sum() / sw if sw > 0 else np.nan
            rows.append(dict(target=target, tag=tag, base=key[0], method=key[1], k=key[2], cls=c, weight=sw, coverage=cv, abs_dev=abs(cv - 0.9)))
    return T, pd.DataFrame(rows)


def paired(rep, target, tag, P, Mb):
    pairs = [((P, Mb), ("f0", "B2_split_insitu")), ((P, Mb), (P, "B2_split_insitu")), ((P, Mb), (P, "B5_sim_marginal")), ((P, Mb), (P, "B6_widen_control")),
             ((P, "M1p"), (P, "M1")), ((P, "M1"), (P, "B5_sim_marginal")), ((P, "M1"), (P, "B2_split_insitu")), ((P, "M1p"), (P, "B2_split_insitu"))]
    rows = []
    for k in KREP:
        r = rep[rep.k == k].set_index(["base", "method", "rep"])
        for a, b in pairs:
            ra, rb = r.loc[a], r.loc[b]
            for met in ("coverage", "width", "iscore"):
                dd = (ra[met] - rb[met]).to_numpy(); lo, hi = pct(dd)
                rows.append(dict(target=target, tag=tag, k=k, a=f"{a[0]}|{a[1]}", b=f"{b[0]}|{b[1]}", metric=met, mean_diff=np.nanmean(dd), rep_lo=lo, rep_hi=hi, n_reps=len(dd)))
    return pd.DataFrame(rows)


def base_table(bd, target):
    rows = []
    for b in BASES:
        x = bd[bd.base == b].set_index("rep"); f0 = bd[bd.base == "f0"].set_index("rep")
        r = dict(target=target, base=b, n_reps=len(x))
        for nm, v in (("mae_sat", x.mae_sat), ("bias_sat", x.bias_sat), ("medae_sat", x.medae_sat), ("mae_const", x.mae_const), ("bias_const", x.bias_const), ("medae_const", x.medae_const),
                      ("medae_pertcal", x.medae_pertcal), ("medae_cal_clean", x.medae_cal_clean), ("cal_width_M1", x.cal_width_M1), ("cal_width_M1p", x.cal_width_M1p),
                      ("d_medae_vs_const", x.medae_sat - x.medae_const), ("d_medae_vs_f0", x.medae_sat - f0.medae_sat), ("d_mae_vs_const", x.mae_sat - x.mae_const), ("d_mae_vs_f0", x.mae_sat - f0.mae_sat)):
            lo, hi = pct(v); r[nm] = v.mean(); r[nm + "_lo"] = lo; r[nm + "_hi"] = hi
        rows.append(r)
    return pd.DataFrame(rows)


def verdicts(target, tag, S, rep, Tc, Cc, bt, P, Mb, Pd):
    g = lambda b, m, k: S[(S.target == target) & (S.tag == tag) & (S.base == b) & (S.method == m) & (S.k == k)].iloc[0]
    pr = lambda a, b, met: Pd[(Pd.target == target) & (Pd.tag == tag) & (Pd.k == 0) & (Pd.a == a) & (Pd.b == b) & (Pd.metric == met)].iloc[0]
    rows = []
    if tag == "full":
        x = bt[(bt.target == target)].set_index("base").loc[P]
        ok = (x.d_medae_vs_f0_hi < 0) and (x.d_medae_vs_const_hi < 0)
        rows.append(dict(target=target, tag=tag, hyp="H6", verdict="SUPPORTED" if ok else "NOT SUPPORTED",
                         detail=f"primary {P}: median AE sat {x.medae_sat:.3f}; diff vs f0 {x.d_medae_vs_f0:.3f} [{x.d_medae_vs_f0_lo:.3f},{x.d_medae_vs_f0_hi:.3f}]; diff vs constant {x.d_medae_vs_const:.3f} [{x.d_medae_vs_const_lo:.3f},{x.d_medae_vs_const_hi:.3f}] (rep-level intervals; rule: both upper bounds < 0)"))
    m = g(P, Mb, 0); c1 = m.coverage_rep_lo >= 0.85
    dI = pr(f"{P}|{Mb}", "f0|B2_split_insitu", "iscore"); c2 = dI.rep_hi < 0
    rows.append(dict(target=target, tag=tag, hyp="H7" if tag == "full" else "H10", verdict="SUPPORTED" if (c1 and c2) else "NOT SUPPORTED",
                     detail=f"{P}|{Mb} k=0: coverage {m.coverage:.3f}, rep-level [{m.coverage_rep_lo:.3f},{m.coverage_rep_hi:.3f}] (lower >= 0.85: {c1}); iscore diff vs f0|B2 {dI.mean_diff:.3f} rep-level [{dI.rep_lo:.3f},{dI.rep_hi:.3f}] (upper < 0: {c2}); B2|f0 coverage {g('f0','B2_split_insitu',0).coverage:.3f}"))
    if tag == "full":
        t0 = lambda mm: Tc[(Tc.target == target) & (Tc.tag == tag) & (Tc.base == P) & (Tc.method == mm) & (Tc.k == 0) & (Tc.terc == 0)].iloc[0]
        a, b = t0("M1p"), t0("M1")
        rows.append(dict(target=target, tag=tag, hyp="H8", verdict="SUPPORTED" if (a.coverage >= 0.85 and a.coverage > b.coverage) else "NOT SUPPORTED",
                         detail=f"lowest tercile k=0, {P}: M1p {a.coverage:.3f} (n={int(a.n)}) vs M1 {b.coverage:.3f}; rule: M1p >= 0.85 and > M1"))
        dv = lambda mm: Cc[(Cc.target == target) & (Cc.tag == tag) & (Cc.base == P) & (Cc.method == mm) & (Cc.k == 0)]["abs_dev"].max()
        rows.append(dict(target=target, tag=tag, hyp="H9", verdict="SUPPORTED" if dv("M1") < dv("B5_sim_marginal") else "NOT SUPPORTED",
                         detail=f"max per-class |cov - 0.90|, {P}, k=0: M1 {dv('M1'):.3f}; B5 {dv('B5_sim_marginal'):.3f} (B2 {dv('B2_split_insitu'):.3f}, M1p {dv('M1p'):.3f})"))
    return rows


def main():
    rng = np.random.default_rng(0)
    near = pd.read_csv(OUT / "near5km_clusters.csv")
    S, R, Tc, Cc, Bt, Pd, Bd, Lk, Ch, V = [], [], [], [], [], [], [], [], [], []
    for target in ("Chla", "TSS"):
        D, nreps = load(target)
        bd = D["bd"]; Bd.append(bd); Lk.append(D["leak"])
        bt = base_table(bd, target); Bt.append(bt)
        mean = bd.groupby("base")[["medae_pertcal", "cal_width_M1", "cal_width_M1p"]].mean()
        P = mean["medae_pertcal"].idxmin(); Mb = "M1" if mean.loc[P, "cal_width_M1"] <= mean.loc[P, "cal_width_M1p"] else "M1p"
        Ch.append(dict(target=target, n_reps=nreps, primary_base=P, better_of_M1_M1p=Mb, **{f"medae_pertcal_{b}": mean.loc[b, "medae_pertcal"] for b in mean.index},
                       **{f"cal_width_M1_{b}": mean.loc[b, "cal_width_M1"] for b in mean.index}, **{f"cal_width_M1p_{b}": mean.loc[b, "cal_width_M1p"] for b in mean.index}))
        near_set = set(near[(near.target == target) & near.near5km]["cluster"])
        for tag, cl in (("full", D["cl"]), ("excl5km", D["cl"][~D["cl"]["cluster"].isin(near_set)])):
            s, rp = summarize(cl, target, tag, rng); S.append(s); R.append(rp)
            T, C = terc_class(cl, D["rowinfo"], target, tag); Tc.append(T); Cc.append(C)
            Pd.append(paired(rp.drop(columns=["target", "tag"]), target, tag, P, Mb))
        print(target, "summarised", nreps, flush=True)
    S, R, Tc, Cc, Bt, Pd = (pd.concat(x, ignore_index=True) for x in (S, R, Tc, Cc, Bt, Pd))
    for nm, df in (("summary", S), ("per_rep", R), ("per_tercile", Tc), ("per_class", Cc), ("base_models", Bt), ("paired", Pd), ("diag_per_rep", pd.concat(Bd)), ("leakage_check", pd.concat(Lk)), ("choice", pd.DataFrame(Ch))):
        df.to_csv(OUT / f"{nm}.csv", index=False)
    rows = []
    for c in Ch:
        for tag in ("full", "excl5km"):
            rows += verdicts(c["target"], tag, S, R, Tc, Cc, Bt, c["primary_base"], c["better_of_M1_M1p"], Pd)
    pd.DataFrame(rows).to_csv(OUT / "hypotheses.csv", index=False)
    write_report()


def f3(x):
    return "n/a" if pd.isna(x) else f"{x:.3f}"


def md_tables():
    S = pd.read_csv(OUT / "summary.csv"); out = []
    for target in ("Chla", "TSS"):
        for b in BASES:
            for k in KREP:
                d = S[(S.target == target) & (S.tag == "full") & (S.base == b) & (S.k == k)].set_index("method")
                out.append(f"\n**{target}, base {b}, k = {k}** (test clusters {int(d.test_clusters.iloc[0])})\n\n| method | coverage [cluster CI] | rep-level [2.5, 97.5] | width log10 (rep-level) | interval score (rep-level) | infinite share |\n|---|---|---|---|---|---|")
                for m in METHODS:
                    if m not in d.index:
                        continue
                    r = d.loc[m]
                    out.append(f"| {m} | {f3(r.coverage)} [{f3(r.coverage_lo)}, {f3(r.coverage_hi)}] | [{f3(r.coverage_rep_lo)}, {f3(r.coverage_rep_hi)}] | {f3(r.width)} [{f3(r.width_rep_lo)}, {f3(r.width_rep_hi)}] | {f3(r.iscore)} [{f3(r.iscore_rep_lo)}, {f3(r.iscore_rep_hi)}] | {f3(r.inf_share)} |")
    return "\n".join(out)


def write_report(status="COMPLETE"):
    H = pd.read_csv(OUT / "hypotheses.csv"); Ch = pd.read_csv(OUT / "choice.csv"); Bt = pd.read_csv(OUT / "base_models.csv")
    Tc = pd.read_csv(OUT / "per_tercile.csv"); Cc = pd.read_csv(OUT / "per_class.csv"); Pd = pd.read_csv(OUT / "paired.csv"); S = pd.read_csv(OUT / "summary.csv")
    L = [f"# R4 AMENDMENT 1 RESULTS (R4-A1)\n\nSTATUS: {status}. Every number is copied by `src/relaunch/r4a1/analyze.py` from CSVs in `results/relaunch_r4a1/` (named per section). Code: `src/relaunch/r4a1/{{run,analyze}}.py`, entry `python -m src.relaunch.r4a1.run`.\n",
         "## 0. SHA check\n`PREREG_R4_A1.md` SHA256 = 106ec3bd23175555f3c678313ee63615028e07a3d65fcf2b43b156f45f4b39d9 = frozen value (checked at start). No rule changed.\n",
         "## 1. Verdicts (`hypotheses.csv`)\n\n| target | hyp | verdict | detail |\n|---|---|---|---|"]
    for _, r in H.sort_values(["target", "hyp"]).iterrows():
        L.append(f"| {r.target} | {r.hyp}{' (5 km excl.)' if r.tag == 'excl5km' else ''} | **{r.verdict}** | {r.detail} |")
    L.append("\n## 2. Label-free primary base model and M1/M1p choice (`choice.csv`; criterion = mean over repetitions of the median absolute error on q-perturbed calibration spectra; M1 vs M1p by smaller mean width on those spectra)\n\n| field | " + " | ".join(Ch.target) + " |\n|---|" + "---|" * len(Ch))
    for col in Ch.columns[1:]:
        L.append(f"| {col} | " + " | ".join(str(round(v, 4)) if isinstance(v, float) else str(v) for v in Ch[col]) + " |")
    L.append("\n## 3. Base models on satellite input (`base_models.csv`; mean over repetitions, rep-level interval [2.5, 97.5]; errors in log10 units; bias = mean(f - y))\n\n| target | base | MAE sat | median AE sat | bias sat | MAE constant | median AE constant | median-AE diff vs constant | median-AE diff vs f0 | median AE on q-perturbed cal (selection criterion) |\n|---|---|---|---|---|---|---|---|---|---|")
    c = lambda r, n: f"{f3(r[n])} [{f3(r[n + '_lo'])}, {f3(r[n + '_hi'])}]"
    for _, r in Bt.iterrows():
        L.append(f"| {r.target} | {r.base} | {c(r,'mae_sat')} | {c(r,'medae_sat')} | {c(r,'bias_sat')} | {c(r,'mae_const')} | {c(r,'medae_const')} | {c(r,'d_medae_vs_const')} | {c(r,'d_medae_vs_f0')} | {c(r,'medae_pertcal')} |")
    L.append("\n## 4. Coverage tables per target, base model and k (`summary.csv`, tag full; alpha = 0.1; cluster CI = 95% percentile bootstrap over test clusters pooled over repetitions; rep-level = 2.5th and 97.5th percentiles of the per-repetition value over repetitions; width = mean over finite intervals)\n" + md_tables())
    t = Tc[(Tc.tag == "full") & Tc.method.isin(["M1", "M1p", "B2_split_insitu", "B5_sim_marginal"])]
    L.append("\n## 5. Coverage by tercile of the test label and by soft class (`per_tercile.csv`, `per_class.csv`; pooled over repetitions; tag full)\n\n| target | base | method | k | tercile 0 (low) | tercile 1 | tercile 2 | class 0 | class 1 | class 2 | max class dev from 0.90 |\n|---|---|---|---|---|---|---|---|---|---|---|")
    for key, gg in t.groupby(["target", "base", "method", "k"]):
        cc = Cc[(Cc.tag == "full") & (Cc.target == key[0]) & (Cc.base == key[1]) & (Cc.method == key[2]) & (Cc.k == key[3])].sort_values("cls")
        tt = gg.sort_values("terc")
        L.append(f"| {key[0]} | {key[1]} | {key[2]} | {key[3]} | " + " | ".join(f3(v) for v in tt.coverage) + " | " + " | ".join(f3(v) for v in cc.coverage) + f" | {f3(cc.abs_dev.max())} |")
    L.append("\n## 6. Paired differences, primary base model (`paired.csv`; mean over repetitions of the per-repetition difference, rep-level interval [2.5, 97.5]; a minus b)\n\n| target | tag | k | a | b | metric | mean diff | rep-level interval |\n|---|---|---|---|---|---|---|---|")
    for _, r in Pd.iterrows():
        L.append(f"| {r.target} | {r.tag} | {r.k} | {r.a} | {r.b} | {r.metric} | {f3(r.mean_diff)} | [{f3(r.rep_lo)}, {f3(r.rep_hi)}] |")
    L.append("\n## 7. 5 km sensitivity (`summary.csv` tag excl5km, `near5km_clusters.csv`; primary base, k = 0)\n\n| target | tag | method | coverage [cluster CI] | rep-level | width | interval score | test clusters |\n|---|---|---|---|---|---|---|---|")
    for _, c_ in Ch.iterrows():
        for tag in ("full", "excl5km"):
            for m in ("B2_split_insitu", "B5_sim_marginal", "B6_widen_control", "M1", "M1p"):
                for b in (("f0", c_.primary_base) if c_.primary_base != "f0" else ("f0",)):
                    if m != "B2_split_insitu" and b == "f0" and c_.primary_base != "f0":
                        continue
                    r = S[(S.target == c_.target) & (S.tag == tag) & (S.base == b) & (S.method == m) & (S.k == 0)].iloc[0]
                    L.append(f"| {c_.target} | {tag} | {b}|{m} | {f3(r.coverage)} [{f3(r.coverage_lo)}, {f3(r.coverage_hi)}] | [{f3(r.coverage_rep_lo)}, {f3(r.coverage_rep_hi)}] | {f3(r.width)} | {f3(r.iscore)} | {int(r.test_clusters)} |")
    extra = (OUT / "report_tail.md").read_text(encoding="utf-8") if (OUT / "report_tail.md").exists() else ""
    RES.write_text("\n".join(L) + "\n" + extra, encoding="utf-8")


if __name__ == "__main__":
    main()
