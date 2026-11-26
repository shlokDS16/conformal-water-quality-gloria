"""Satellite transfer test (pre-registration Amendment 6): GLORIA-trained intervals on Sentinel-2 L2A Rrs.

Steps
1. match-ups: QC of results/satellite_v1/s2_extract.csv by the Amendment 6 rules -> matchups_<window>.csv
   and a flow table (rows kept at each rule).
2. per target and seed s = 0..19: test water bodies W_sat (all their GLORIA rows removed from training and
   calibration); remaining water bodies 75/25 into training and calibration; LightGBM point and quantile
   models; split conformal (one calibration sample per water body) and CQR; arms A (satellite inputs) and R
   (in situ simulated MSI inputs of the same samples); point baselines.
3. arm C: satellite recalibration on half of W_sat, evaluation on the other half (200 partitions).
Outputs in results/satellite_v1/: rows_<target>_<window>.parquet (per row, seed, arm, method, alpha),
summary_<window>.csv (one key per number, read by the ledger), flow_<window>.csv.
Usage: python -m src.satellite.run_s2 [--window 24] [--targets Chla,TSS,Secchi_depth,aCDOM440]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src import config
from src.conformal import core as C
from src.eval.metrics import cluster_bootstrap_coverage, interval_metrics
from src.models.baselines import ConstantMedian, RidgeLogBands, empirical_models
from src.models.features import complete_mask, feature_columns
from src.models.lgbm import LGBMPoint, LGBMQuantile

ROOT = Path(__file__).resolve().parents[2]
OUTD = ROOT / "results" / "satellite_v1"
BANDS = ["B01", "B02", "B03", "B04", "B05", "B06"]
MSI_COLS = feature_columns("msi")  # msi_B1 .. msi_B6
ALPHAS = [0.05, 0.10, 0.20]
SEEDS = list(range(20))
N_PART = 200
GSUB_SEED = 2000
PART_SEED = 7000


# ----------------------------------------------------------------------------- 1. match-ups
def build_matchups(window_h: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    x = pd.read_csv(OUTD / "s2_extract.csv")
    flow = [("extracted rows (sample x tile)", len(x), x["GLORIA_ID"].nunique())]
    x = x[x["status"].isin(["ok", "scl_fail"])]
    flow.append(("read without error", len(x), x["GLORIA_ID"].nunique()))
    x = x[x["dt_hours"].abs() <= window_h]
    flow.append((f"|dt| <= {window_h:g} h", len(x), x["GLORIA_ID"].nunique()))
    x = x[(x["SCL_centre"] == 6) & (x["SCL_n_water"] == 9) & (x["SCL_n_cloud"] == 0) & (x["SCL_n_shadow"] == 0)]
    flow.append(("SCL water in all 9 pixels, no cloud or shadow", len(x), x["GLORIA_ID"].nunique()))
    x = x[np.all([x[f"{b}_n"] >= 1 for b in BANDS], axis=0)]
    flow.append(("all six bands valid", len(x), x["GLORIA_ID"].nunique()))
    with np.errstate(divide="ignore", invalid="ignore"):
        cv = x["B03_std"] / x["B03_median"]
    x = x[(cv <= 0.15) & (x["B03_median"] > 0)]
    flow.append(("B3 CV <= 0.15", len(x), x["GLORIA_ID"].nunique()))
    # B1 is one 60 m pixel: its "median" over one pixel equals the pixel value
    x = x.assign(acq=x["item_datetime"].str[:19], adt=x["dt_hours"].abs())
    per_acq = x.groupby(["GLORIA_ID", "acq"], as_index=False).agg(
        adt=("adt", "first"), n_tiles=("item_id", "size"), platform=("platform", "first"),
        **{f"{b}_rho": (f"{b}_median", "mean") for b in BANDS})
    best = per_acq.sort_values(["GLORIA_ID", "adt", "acq"]).groupby("GLORIA_ID", as_index=False).first()
    for b, c in zip(BANDS, MSI_COLS):
        best[c] = best[f"{b}_rho"] / np.pi
    flow.append(("one acquisition per sample (smallest |dt|)", len(best), best["GLORIA_ID"].nunique()))
    return best, pd.DataFrame(flow, columns=["rule", "rows", "samples"])


# ----------------------------------------------------------------------------- 2. one seed
def _assert_disjoint(tr, ca, te):
    for col in ["wb_group", "spec_hash", "iid_unit"]:
        a, b, c = set(tr[col]), set(ca[col]), set(te[col])
        assert not (a & b) and not (a & c) and not (b & c), f"leakage on {col}"


def run_target(target: str, mu: pd.DataFrame, g: pd.DataFrame):
    ycol = f"log10_{target}"
    pop = g[g[config.PRIMARY_POPULATION[target]].astype(bool) & complete_mask(g, "msi") & g[ycol].notna()].copy()
    sat = mu.set_index("GLORIA_ID")[MSI_COLS]
    te = pop[pop["GLORIA_ID"].isin(sat.index)].copy()
    te_sat = te.copy()
    te_sat[MSI_COLS] = sat.loc[te["GLORIA_ID"], MSI_COLS].to_numpy()
    wsat = set(te["wb_group"])
    pool = pop[~pop["wb_group"].isin(wsat)].reset_index(drop=True)
    info = {"n_test": len(te), "n_test_wb": len(wsat), "n_pool": len(pool), "n_pool_wb": pool["wb_group"].nunique()}
    print(f"[{target}] test {len(te)} rows / {len(wsat)} wb; pool {len(pool)} rows / {info['n_pool_wb']} wb", flush=True)
    rows, pts, sat_scores = [], [], []
    yte = te[ycol].to_numpy()
    for s in SEEDS:
        tr_i, ca_i = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=s).split(pool, groups=pool["wb_group"]))
        tr, ca = pool.iloc[tr_i], pool.iloc[ca_i]
        _assert_disjoint(tr, ca, te)
        ytr, yca = tr[ycol].to_numpy(), ca[ycol].to_numpy()
        ms = config.model_seed(s)
        pm = LGBMPoint("msi", ms, n_jobs=8).fit(tr, ytr)
        p_ca, p_r, p_a = pm.predict(ca), pm.predict(te), pm.predict(te_sat)
        gsub = C.group_subsample(ca["wb_group"].to_numpy(), np.random.default_rng(GSUB_SEED + s))
        # point accuracy, LightGBM and baselines, both inputs
        models = [("lgbm", None), ("const", ConstantMedian()), ("ridge", RidgeLogBands("msi"))]
        models += [(m.name, m) for m in empirical_models(target, "msi")]
        for name, m in models:
            if m is not None:
                m.fit(tr, ytr, tr["wb_group"].to_numpy())
                pr, pa = m.predict(te), m.predict(te_sat)
            else:
                pr, pa = p_r, p_a
            for arm, p in (("R", pr), ("A", pa)):
                pts.append(pd.DataFrame({"GLORIA_ID": te["GLORIA_ID"].to_numpy(), "wb_group": te["wb_group"].to_numpy(),
                                         "seed": s, "arm": arm, "model": name, "y": yte, "pred": p}))
        sat_scores.append(pd.DataFrame({"GLORIA_ID": te["GLORIA_ID"].to_numpy(), "wb_group": te["wb_group"].to_numpy(),
                                        "seed": s, "y": yte, "pred_sat": p_a, "pred_insitu": p_r}))
        for alpha in ALPHAS:
            lo_r, hi_r, i1 = C.split_conformal(p_ca, yca, p_r, alpha, idx=gsub)
            lo_a, hi_a, _ = C.split_conformal(p_ca, yca, p_a, alpha, idx=gsub)
            qlo = LGBMQuantile("msi", ms, alpha / 2, n_jobs=8).fit(tr, ytr)
            qhi = LGBMQuantile("msi", ms, 1 - alpha / 2, n_jobs=8).fit(tr, ytr)
            clo_r, chi_r, i2 = C.cqr(qlo.predict(ca), qhi.predict(ca), yca, qlo.predict(te), qhi.predict(te), alpha, idx=gsub)
            clo_a, chi_a, _ = C.cqr(qlo.predict(ca), qhi.predict(ca), yca, qlo.predict(te_sat), qhi.predict(te_sat), alpha, idx=gsub)
            for meth, arm, lo, hi, q in (("split_gsub", "R", lo_r, hi_r, i1["qhat"]), ("split_gsub", "A", lo_a, hi_a, i1["qhat"]),
                                         ("cqr_gsub", "R", clo_r, chi_r, i2["qhat"]), ("cqr_gsub", "A", clo_a, chi_a, i2["qhat"])):
                rows.append(pd.DataFrame({"GLORIA_ID": te["GLORIA_ID"].to_numpy(), "wb_group": te["wb_group"].to_numpy(),
                                          "seed": s, "alpha": alpha, "method": meth, "arm": arm, "y": yte,
                                          "lo": lo, "hi": hi, "qhat": q, "n_cal_units": len(gsub)}))
                if meth == "cqr_gsub" and arm == "A":
                    sat_scores[-1][f"qlo_{alpha}"] = qlo.predict(te_sat)
                    sat_scores[-1][f"qhi_{alpha}"] = qhi.predict(te_sat)
        print(f"[{target}] seed {s} done", flush=True)
    return pd.concat(rows), pd.concat(pts), pd.concat(sat_scores), info


# ----------------------------------------------------------------------------- 3. arm C
def arm_c(ss: pd.DataFrame) -> pd.DataFrame:
    out = []
    wbs = np.array(sorted(ss["wb_group"].unique()))
    for p in range(N_PART):
        s = p % len(SEEDS)
        d = ss[ss["seed"] == s]
        rng = np.random.default_rng(PART_SEED + p)
        perm = rng.permutation(wbs)
        cal_wb = set(perm[: len(wbs) // 2])
        ca, ev = d[d["wb_group"].isin(cal_wb)], d[~d["wb_group"].isin(cal_wb)]
        gsub = C.group_subsample(ca["wb_group"].to_numpy(), np.random.default_rng(GSUB_SEED + 100000 + p))
        for alpha in ALPHAS:
            lo, hi, i1 = C.split_conformal(ca["pred_sat"].to_numpy(), ca["y"].to_numpy(), ev["pred_sat"].to_numpy(), alpha, idx=gsub)
            clo, chi, i2 = C.cqr(ca[f"qlo_{alpha}"].to_numpy(), ca[f"qhi_{alpha}"].to_numpy(), ca["y"].to_numpy(),
                                 ev[f"qlo_{alpha}"].to_numpy(), ev[f"qhi_{alpha}"].to_numpy(), alpha, idx=gsub)
            for meth, l, h, q in (("split_gsub", lo, hi, i1["qhat"]), ("cqr_gsub", clo, chi, i2["qhat"])):
                out.append(pd.DataFrame({"GLORIA_ID": ev["GLORIA_ID"].to_numpy(), "wb_group": ev["wb_group"].to_numpy(),
                                         "seed": s, "part": p, "alpha": alpha, "method": meth, "arm": "C",
                                         "y": ev["y"].to_numpy(), "lo": l, "hi": h, "qhat": q, "n_cal_units": len(gsub)}))
    return pd.concat(out)


# ----------------------------------------------------------------------------- summary
def summarise(target, rows, pts, window, info, key0=None, min_n=(5, 10)) -> list[dict]:
    recs = []
    key0 = key0 or f"sat.w{window:g}.{target}"
    for k, v in info.items():
        recs.append({"key": f"{key0}.{k}", "value": v})
    for (meth, arm, alpha), d in rows.groupby(["method", "arm", "alpha"]):
        unit = ["part", "k"] if "k" in d.columns and arm == "C" else ("part" if str(arm).startswith("C") else "seed")
        if isinstance(unit, list):
            for kk, dk in d.groupby("k"):
                recs += summarise(target, dk.drop(columns="k").assign(arm=f"C_k{kk}"), pts.iloc[:0], window, {},
                                  key0, min_n)
            continue
        per = []
        for _, e in d.groupby(unit):
            m5 = interval_metrics(e["y"], e["lo"], e["hi"], e["wb_group"], alpha, min_group_n=min_n[0])
            m10 = interval_metrics(e["y"], e["lo"], e["hi"], e["wb_group"], alpha, min_group_n=min_n[1])
            per.append({"cov_wb": m5["cov_wb"], "cov_pooled": m5["cov_pooled"], f"cov_worst_ge{min_n[0]}": m5["cov_worst_ge10"],
                        f"n_wb_ge{min_n[0]}": m5["n_wb_ge10"], f"cov_worst_ge{min_n[1]}": m10["cov_worst_ge10"],
                        f"n_wb_ge{min_n[1]}": m10["n_wb_ge10"],
                        "width_pooled_median": m5["width_pooled_median"], "width_wb": m5["width_wb"]})
        per = pd.DataFrame(per)
        for c in per.columns:
            base = f"{key0}.{arm}.{meth}.a{alpha:.2f}.{c}"
            recs += [{"key": f"{base}.mean", "value": per[c].mean()},
                     {"key": f"{base}.p025", "value": per[c].quantile(0.025)},
                     {"key": f"{base}.p975", "value": per[c].quantile(0.975)}]
        if arm in ("A", "R"):
            e = d[d["seed"] == 0]
            b = cluster_bootstrap_coverage(e["y"].to_numpy(), e["lo"].to_numpy(), e["hi"].to_numpy(), e["wb_group"].to_numpy())
            for k, v in b.items():
                recs.append({"key": f"{key0}.{arm}.{meth}.a{alpha:.2f}.boot_seed0.{k}", "value": v})
    for (arm, model), d in pts.groupby(["arm", "model"]):
        err = d["pred"] - d["y"]
        per = d.assign(ae=err.abs(), e=err).groupby("seed").agg(mdae=("ae", "median"), bias=("e", "median"))
        for c in ("mdae", "bias"):
            recs.append({"key": f"{key0}.point.{arm}.{model}.{c}_log10", "value": per[c].mean()})
    return recs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=float, default=24.0)
    ap.add_argument("--targets", default="Chla,TSS,Secchi_depth,aCDOM440")
    a = ap.parse_args()
    mu, flow = build_matchups(a.window)
    tag = f"w{a.window:g}"
    flow.to_csv(OUTD / f"flow_{tag}.csv", index=False)
    mu.to_csv(OUTD / f"matchups_{tag}.csv", index=False)
    print(flow.to_string(), flush=True)
    g = pd.read_parquet(ROOT / "data" / "processed" / "gloria.parquet")
    recs = []
    for t in a.targets.split(","):
        rows, pts, ss, info = run_target(t, mu, g)
        enough = info["n_test"] >= 100 and info["n_test_wb"] >= 20
        small_ok = info["n_test"] >= 50 and info["n_test_wb"] >= 15
        info["meets_min_size"] = int(enough)
        rc = arm_c(ss) if info["n_test_wb"] >= 10 else pd.DataFrame()
        allrows = pd.concat([rows, rc]) if len(rc) else rows
        allrows.to_parquet(OUTD / f"rows_{t}_{tag}.parquet", index=False)
        pts.to_parquet(OUTD / f"points_{t}_{tag}.parquet", index=False)
        ss.to_parquet(OUTD / f"satpred_{t}_{tag}.parquet", index=False)
        if t in ("Chla", "TSS") or small_ok:
            recs += summarise(t, allrows, pts, a.window, info)
        else:
            recs += [{"key": f"sat.w{a.window:g}.{t}.{k}", "value": v} for k, v in info.items()]
    pd.DataFrame(recs).to_csv(OUTD / f"summary_{tag}.csv", index=False)
    print(f"[run_s2] wrote summary_{tag}.csv ({len(recs)} keys)", flush=True)


if __name__ == "__main__":
    main()
