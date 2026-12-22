"""Write a compact core ledger (one key per number) from the frozen A2 analysis outputs.
Reads only result files; writes results/relaunch_r4a2/ledger_core.csv."""
from pathlib import Path
import pandas as pd

R = Path(__file__).resolve().parents[2] / "results" / "relaunch_r4a2"
METHODS = ["B1", "B2", "B2_ins", "B3", "B8", "B7", "B9", "B10", "TRC", "TRC_o", "TRC_iid",
           "TRC_gauss", "TRC_lam", "TRC_wrongproc", "B4_m10", "TRC_m10", "B11_m10", "B4_m20", "TRC_m20"]
ARMS = {"acolite_loose": R / "acolite/analysis/loose_random",
        "acolite_strict": R / "acolite/analysis/strict_random",
        "aquacorr": R / "aquacorr_acolite/analysis/aquacorr"}
rows = []
for arm, d in ARMS.items():
    for t in ("Chla", "TSS"):
        s = pd.read_csv(d / f"summary_{t}.csv")
        s = s[s.method.isin(METHODS)]
        for _, r in s.iterrows():
            for m in ("cov_wb", "iscore", "width", "inf", "cov_fin"):
                rows.append(dict(key=f"{arm}.{t}.{r.base}.{r.method}.{m}", est=r[m],
                                 lo=r.get(f"{m}_lo"), hi=r.get(f"{m}_hi"), n_reps=r.n_reps))
        h = pd.read_csv(d / f"hypotheses_{t}.csv")
        for _, r in h.iterrows():
            verdict = r.verdict
            # W23: AquaCorr rows with no estimate were never computed (no f0 base / no in situ twin); the "not supported" in the frozen CSV is a NaN artefact.
            # The method-claim row H13&H14 has est NaN by construction (intersection-union of H13 and H14), and "not run" is already exact; both keep their verdict.
            if arm == "aquacorr" and pd.isna(r.est) and r.hyp != "H13&H14" and verdict != "not run":
                verdict = "not computed"
            rows.append(dict(key=f"{arm}.{t}.hyp.{r.hyp}", est=r.est, lo=r.lo, hi=r.hi,
                             verdict=verdict, p=r.get("p_one_sided")))
        if (d / f"decomposition_{t}.csv").exists() and (d / f"decomposition_{t}.csv").stat().st_size > 10:
            dc = pd.read_csv(d / f"decomposition_{t}.csv")
            for _, r in dc.iterrows():
                for m in ("cov_ins", "cov_sat"):
                    rows.append(dict(key=f"{arm}.{t}.dec.{r.base}.{m}", est=r[m], n_reps=r.n_reps))
                for m in ("delta_pop", "delta_AC"):
                    rows.append(dict(key=f"{arm}.{t}.dec.{r.base}.{m}", est=r[m], lo=r[f"{m}_lo"],
                                     hi=r[f"{m}_hi"], n_reps=r.n_reps))
        be = pd.read_csv(d / f"base_errors_{t}.csv")
        for _, r in be.iterrows():
            for m in [c for c in be.columns if c not in ("base", "target")]:
                rows.append(dict(key=f"{arm}.{t}.base.{r.base}.{m}", est=r[m]))
# ---- extra keys (G2_DECISION s.10): width_factor, d_KS, d_KS vs gap, per-WB / per-scene distributions, base selection
for arm, d in ARMS.items():
    for t in ("Chla", "TSS"):
        s = pd.read_csv(d / f"summary_{t}.csv")
        s = s[s.method.isin(METHODS)]
        for _, r in s.iterrows():
            rows.append(dict(key=f"{arm}.{t}.{r.base}.{r.method}.width_factor", est=r["width_factor"], lo=10 ** r["width_lo"], hi=10 ** r["width_hi"], n_reps=r.n_reps))
        f = d / f"dks_{t}.csv"
        if f.exists() and f.stat().st_size > 10:
            for _, r in pd.read_csv(f).iterrows():
                rows.append(dict(key=f"{arm}.{t}.dks.{r.base}.d_ks", est=r.d_ks_mean, lo=r.d_ks_lo, hi=r.d_ks_hi, n_reps=r.n_reps))
        f = d / f"dks_vs_gap_{t}.csv"
        if f.exists() and f.stat().st_size > 10:
            for _, r in pd.read_csv(f).iterrows():
                rows.append(dict(key=f"{arm}.{t}.dksgap.spearman", est=r.spearman_dks_vs_gap, p=r.p, n_reps=r.n_units))
        f = d / f"dist_wb_scene_{t}.csv"
        if f.exists() and f.stat().st_size > 10:
            for _, r in pd.read_csv(f).iterrows():
                for m in ("n", "median", "q10", "share_below_070"):
                    rows.append(dict(key=f"{arm}.{t}.dist.{r.unit}.{r.method}.{m}", est=r[m]))
        f = d / f"selection_{t}.csv"
        if f.exists() and f.stat().st_size > 10:
            for _, r in pd.read_csv(f).iterrows():
                for m in ("selected_share", "medae_pert"):
                    rows.append(dict(key=f"{arm}.{t}.sel.{r.base}.{m}", est=r[m]))

# ---- exploratory E1-E3 (prefix expl.; run after unblinding, G2_DECISION s.5)
XD = R / "exploratory"
f = XD / "E1_attribution_expl.csv"
if f.exists():
    for _, r in pd.read_csv(f).iterrows():
        rows.append(dict(key=f"expl.E1.{r.tag}.{r.target}.{r.a}__minus__{r.b}.{r.metric}", est=r.est, lo=r.lo, hi=r.hi, p=r.p_le0, n_reps=r.n_reps))
f = XD / "E1_check_expl.csv"
if f.exists():
    for _, r in pd.read_csv(f).iterrows():
        rows.append(dict(key=f"expl.E1.check.{r.tag}.{r.target}.{r.hyp}.match", est=float(r.match), verdict="match" if r.match else "MISMATCH"))
for ex, pat in (("E2", "E2_noise_law_expl_{t}.csv"), ("E3", "E3_pool_size_expl_{t}.csv")):
    for t in ("Chla", "TSS"):
        f = XD / pat.format(t=t)
        if not f.exists():
            continue
        df = pd.read_csv(f)
        for _, r in df.iterrows():
            for c in df.columns:
                if c in ("target", "variant", "mode") or c.endswith("_lo") or c.endswith("_hi") or pd.isna(r[c]):
                    continue
                rows.append(dict(key=f"expl.{ex}.{t}.{r.variant}.{c}", est=r[c], lo=r.get(f"{c}_lo"), hi=r.get(f"{c}_hi"),
                                 n_reps=r.get("n_reps") if c != "n_reps" else None))
f = XD / "E2_check_expl_Chla.csv"
for t in ("Chla", "TSS"):
    f = XD / f"E2_check_expl_{t}.csv"
    if f.exists():
        for _, r in pd.read_csv(f).iterrows():
            rows.append(dict(key=f"expl.E2.check.{t}.trc_vs_faug10_B2.max_abs_diff", est=r.max_abs_diff, verdict="match" if r.match else "MISMATCH", n_reps=r.rows))

# ---- exploratory E4 (prefix expl.E4.; post hoc, EXPL_E4_ADDENDUM.md): E4a, E4b, SATREF, INDEX, OVERLAP
E4D = XD / "E4"
for t in ("Chla", "TSS"):
    f = E4D / f"E4_variants_expl_{t}.csv"
    if f.exists():
        df = pd.read_csv(f)
        for _, r in df.iterrows():
            for c in df.columns:
                if c in ("target", "variant") or c.endswith("_lo") or c.endswith("_hi") or pd.isna(r[c]):
                    continue
                rows.append(dict(key=f"expl.E4.{t}.{r.variant}.{c}", est=r[c], lo=r.get(f"{c}_lo"), hi=r.get(f"{c}_hi"), n_reps=r.get("n_reps") if c != "n_reps" else None))
    f = E4D / f"E4_contrasts_expl_{t}.csv"
    if f.exists():
        for _, r in pd.read_csv(f).iterrows():
            rows.append(dict(key=f"expl.E4.{t}.{r.a}__minus__{r.b}.{r.method}.{r.metric}", est=r.est, lo=r.lo, hi=r.hi, n_reps=r.n_reps))
    f = E4D / f"E4_rbar_expl_{t}.csv"
    if f.exists():
        for _, r in pd.read_csv(f).iterrows():
            rows.append(dict(key=f"expl.E4.{t}.{r.band}", est=r.mean_over_folds))
f = E4D / "E4_check_expl.csv"
if f.exists():
    for _, r in pd.read_csv(f).iterrows():
        rows.append(dict(key=f"expl.E4.check.{r.target}.{r.variant}_vs_{r['vs']}_B2.max_abs_diff", est=r.max_abs_diff, verdict="match" if r.match else "MISMATCH", n_reps=r.rows))
f = E4D / "OVERLAP_count_expl.csv"
if f.exists():
    for _, r in pd.read_csv(f).iterrows():
        for c in ("n_clusters", "n_sites", "n_clusters_within_5km", "n_sites_within_5km", "n_pool_wb_affected", "n_pool_pairs_affected", "n_pool_pairs", "n_pool_wb"):
            rows.append(dict(key=f"expl.E4.overlap.{r.target}.{c}", est=float(r[c])))
f = E4D / "OVERLAP_H14_expl.csv"
if f.exists():
    for _, r in pd.read_csv(f).iterrows():
        rows.append(dict(key=f"expl.E4.overlap.{r.target}.{r.set}.H14", est=r.h14_est, lo=r.h14_lo, hi=r.h14_hi, n_reps=r.n_reps))
        for c in ("B2_cov_wb", "B2_iscore", "B2_width", "TRC_cov_wb", "TRC_iscore", "TRC_width"):
            rows.append(dict(key=f"expl.E4.overlap.{r.target}.{r.set}.{c}", est=r[c], n_reps=r.n_reps))

# ---- figure-derived keys (added 2026-12-22; same logic as scripts/relaunch/figs/*.py; existing keys unchanged)
import json
import numpy as np
from scipy.stats import spearmanr
ROOT = R.parents[1]
A_LOOSE = R / "acolite/analysis/loose_random"
# F4 A4 partial Spearman: a4.<target>.<variable>.{partial_spearman est, p, n_reps = n}
for t in ("Chla", "TSS"):
    a4 = pd.read_csv(A_LOOSE / f"a4_{t}.csv")
    for _, r in a4.iterrows():
        rows.append(dict(key=f"a4.{t}.{r.variable}.partial_spearman", est=r.partial_spearman, p=r.p, n_reps=r.n))
# F4 residual Spearman matrix (loose protocol rows after positivity, as fig_04)
_a = pd.read_csv(ROOT / "results/fullband/acolite_input.csv").drop_duplicates("GLORIA_ID")
_p = pd.read_csv(ROOT / "results/relaunch_pilot_v0/pair_table_v0.csv")
_d = _p.merge(_a, on="GLORIA_ID", how="inner", suffixes=("", "_ac"))
_ins = _d[[f"ins_msi_B{k}" for k in range(1, 7)]].to_numpy(float)
_sat = _d[[f"acolite_B{k}" for k in range(1, 7)]].to_numpy(float)
_ok = np.all(_ins > 0, 1) & np.all(_sat > 0, 1) & (_d["lag_h"] <= 24) & (_d["n_valid"] >= 5)
_res = np.log(_sat[_ok]) - np.log(_ins[_ok])
_C = spearmanr(_res).statistic
rows.append(dict(key="resid_corr.n_rows", est=float(_ok.sum())))
for i in range(6):
    for j in range(6):
        rows.append(dict(key=f"resid_corr.B{i+1}.B{j+1}", est=_C[i, j], n_reps=float(_ok.sum())))
# F6 E2 shift index per variant: already keyed as expl.E2.<T>.<variant>.shift by the E2 loop above.
# F11 region water-body counts: region.<T>.<region>.n_wb (base fstar, B2 rows)
for t in ("Chla", "TSS"):
    rg = pd.read_csv(A_LOOSE / f"per_region_{t}.csv")
    rg = rg[(rg.base == "fstar") & (rg.method == "B2")]
    for _, r in rg.iterrows():
        rows.append(dict(key=f"region.{t}.{r.region}.n_wb", est=float(r.n_wb)))
# F12 scene map medians (G3 S8: after removal of water components smaller than scene_mask.MIN_PX pixels; unmasked values kept as *_all)
import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent))
import scene_mask as _sm
_m = json.load(open(R / "figdata/scene_map_32TNT_2020-09-03T101559_meta.json"))
_d = np.load(R / "figdata/scene_map_32TNT_2020-09-03T101559.npz")
_wk = _sm.clean_water(_d["water"])
_st = _sm.stats(_d, _wk)
for nm in ("f0", "fstar"):
    for kk, vv in _st[nm].items():
        rows.append(dict(key=f"scene_map.{nm}.{kk}", est=vv))
rows.append(dict(key="scene_map.n_water_px", est=float(_wk.sum())))
rows.append(dict(key="scene_map.n_water_px_all", est=float(_m["n_water_px"])))
rows.append(dict(key="scene_map.min_component_px", est=float(_sm.MIN_PX)))
# F5 Sen2Cor development decomposition and hypotheses: dev_sen2cor_<tag>.<T>.dec.<base>.<m>, .hyp.<H>
for tagdir in sorted((R / "dev_sen2cor_v0/analysis").iterdir()):
    if not tagdir.is_dir():
        continue
    for t in ("Chla", "TSS"):
        f = tagdir / f"decomposition_{t}.csv"
        if f.exists() and f.stat().st_size > 10:
            for _, r in pd.read_csv(f).iterrows():
                for m in ("cov_ins", "cov_sat"):
                    rows.append(dict(key=f"dev_sen2cor_{tagdir.name}.{t}.dec.{r.base}.{m}", est=r[m], n_reps=r.n_reps))
                for m in ("delta_pop", "delta_AC"):
                    rows.append(dict(key=f"dev_sen2cor_{tagdir.name}.{t}.dec.{r.base}.{m}", est=r[m], lo=r[f"{m}_lo"], hi=r[f"{m}_hi"], n_reps=r.n_reps))
        f = tagdir / f"hypotheses_{t}.csv"
        if f.exists() and f.stat().st_size > 10:
            for _, r in pd.read_csv(f).iterrows():
                rows.append(dict(key=f"dev_sen2cor_{tagdir.name}.{t}.hyp.{r.hyp}", est=r.est, lo=r.lo, hi=r.hi, verdict=r.verdict, p=r.get("p_one_sided")))
# F2 / T1 flow counts: flow.<step>.<column>
_fl = pd.read_csv(R / "figdata/flow_counts.csv")
for _, r in _fl.iterrows():
    for c in ("scenes", "rows", "water_bodies", "excluded_vs_previous"):
        if pd.notna(r[c]):
            rows.append(dict(key=f"flow.{r.step}.{c}", est=float(r[c])))
out = pd.DataFrame(rows)
out.to_csv(R / "ledger_core.csv", index=False)
print(len(out), "keys ->", R / "ledger_core.csv")
