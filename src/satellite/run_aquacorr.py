"""Independent satellite test on AquaCorr-Global Sentinel-2 match-ups (pre-registration Amendment 7).

GLORIA-trained LightGBM (msi_b234: B2, B3, B4 plus ratios) and GLORIA-calibrated intervals applied to
ACOLITE DSF Rrs at monitoring sites at least 5 km from any GLORIA station; recalibration arm with
calibration budgets of 10, 20, 50 clusters and the full calibration half.
Outputs in results/satellite_v1/: aqc_flow_<target>.csv, aqc_rows_<target>.parquet, aqc_points_<target>.parquet,
aqc_summary.csv (ledger keys aqc.<target>.*).
Usage: python -m src.satellite.run_aquacorr [--targets Chla,TSS]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import BallTree

from src import config
from src.conformal import core as C
from src.models.baselines import ConstantMedian, RidgeLogBands, empirical_models
from src.models.features import complete_mask
from src.models.lgbm import LGBMPoint, LGBMQuantile
from src.satellite import run_s2 as _rs2
from src.satellite.run_s2 import ALPHAS, GSUB_SEED, PART_SEED, SEEDS, summarise

ROOT = Path(__file__).resolve().parents[2]
OUTD = ROOT / "results" / "satellite_v1"
SRC = ROOT / "data" / "raw" / "satellite" / "aquacorr_global" / "aquacorr_s2_columns.parquet"
SENSOR = "msi_b234"
COLS = ["msi_B2", "msi_B3", "msi_B4"]
N_PART = 200
BUDGETS = ["10", "20", "50", "all"]
EARTH_KM = 6371.0
VAR = {"Chla": ("chla_value", "chla_srcflag"), "TSS": ("tss_value", "tss_srcflag")}


def _bit(x: pd.Series, b: int) -> pd.Series:
    v = x.fillna(0).astype("int64").to_numpy()
    return pd.Series(((v >> b) & 1).astype(bool), index=x.index)


def build(target: str, g: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    x = pd.read_parquet(SRC)
    vcol, fcol = VAR[target]
    flow = [("S2A/S2B rows", len(x))]
    x = x[x["passed_qc"].astype(bool)]; flow.append(("passed_qc", len(x)))
    src = x["source"].astype(str)
    x = x[~src.str.contains("GLORIA|SeaBASS", regex=True)]; flow.append(("source not GLORIA or SeaBASS", len(x)))
    x = x[x["coord_centroid"].fillna(0).astype(int) != 1]; flow.append(("not a lake-centroid coordinate", len(x)))
    x = x[x[vcol].notna() & (x[vcol] > 0)]; flow.append((f"{target} value present and positive", len(x)))
    x = x[_bit(x[fcol], 9) & ~_bit(x[fcol], 8)]; flow.append(("recommended, not outlier", len(x)))
    g560 = x["rrs_560_median"].where(x["sensor"] == "S2A", x.get("rrs_559_median"))
    x = x.assign(msi_B2=x["rrs_492_median"], msi_B3=g560, msi_B4=x["rrs_665_median"])
    x = x[(x[COLS] > 0).all(axis=1)]; flow.append(("Rrs 492, 560, 665 positive", len(x)))
    # independence from GLORIA: drop sites within 5 km of any GLORIA station of the target population
    pop = g[g[config.PRIMARY_POPULATION[target]].astype(bool) & g["Latitude"].notna() & g["Longitude"].notna()]
    x = x[x["lat"].notna() & x["lon"].notna()]
    tree = BallTree(np.radians(pop[["Latitude", "Longitude"]].to_numpy()), metric="haversine")
    d, _ = tree.query(np.radians(x[["lat", "lon"]].to_numpy()), k=1)
    x = x[d[:, 0] * EARTH_KM >= 5.0]; flow.append(("at least 5 km from every GLORIA station", len(x)))
    # water-body proxy: single-linkage clusters of sites at 5 km
    sites = x.groupby("site_id", as_index=False)[["lat", "lon"]].first()
    lab = DBSCAN(eps=5.0 / EARTH_KM, min_samples=1, metric="haversine", algorithm="ball_tree").fit_predict(
        np.radians(sites[["lat", "lon"]].to_numpy()))
    x = x.merge(sites.assign(wb_group=[f"aqc5:{v}" for v in lab])[["site_id", "wb_group"]], on="site_id")
    x = x.assign(y=np.log10(x[vcol].astype(float)), GLORIA_ID=x["matchup_id"].astype(str))
    flow.append((f"final ({x['site_id'].nunique()} sites, {x['wb_group'].nunique()} clusters)", len(x)))
    return x.reset_index(drop=True), pd.DataFrame(flow, columns=["rule", "rows"])


def run(target: str, g: pd.DataFrame):
    te, flow = build(target, g)
    flow.to_csv(OUTD / f"aqc_flow_{target}.csv", index=False)
    print(flow.to_string(), flush=True)
    ycol = f"log10_{target}"
    pool = g[g[config.PRIMARY_POPULATION[target]].astype(bool) & complete_mask(g, SENSOR) & g[ycol].notna()]
    pool = pool.reset_index(drop=True)
    yte, wte, ids = te["y"].to_numpy(), te["wb_group"].to_numpy(), te["GLORIA_ID"].to_numpy()
    rows, pts, ss = [], [], []
    for s in SEEDS:
        tr_i, ca_i = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=s).split(pool, groups=pool["wb_group"]))
        tr, ca = pool.iloc[tr_i], pool.iloc[ca_i]
        assert not (set(tr["wb_group"]) & set(ca["wb_group"]))
        ytr, yca = tr[ycol].to_numpy(), ca[ycol].to_numpy()
        ms = config.model_seed(s)
        pm = LGBMPoint(SENSOR, ms, n_jobs=16).fit(tr, ytr)
        p_ca, p_a = pm.predict(ca), pm.predict(te)
        gsub = C.group_subsample(ca["wb_group"].to_numpy(), np.random.default_rng(GSUB_SEED + s))
        models = [("lgbm", None), ("const", ConstantMedian()), ("ridge", RidgeLogBands(SENSOR))]
        models += [(m.name, m) for m in empirical_models(target, SENSOR)]
        for name, m in models:
            pa_ = p_a if m is None else m.fit(tr, ytr, tr["wb_group"].to_numpy()).predict(te)
            pts.append(pd.DataFrame({"GLORIA_ID": ids, "wb_group": wte, "seed": s, "arm": "A", "model": name,
                                     "y": yte, "pred": pa_}))
        sd = pd.DataFrame({"GLORIA_ID": ids, "wb_group": wte, "seed": s, "y": yte, "pred_sat": p_a,
                           "quality_tier": te["quality_tier"].astype(str).to_numpy()})
        for alpha in ALPHAS:
            lo, hi, i1 = C.split_conformal(p_ca, yca, p_a, alpha, idx=gsub)
            qlo = LGBMQuantile(SENSOR, ms, alpha / 2, n_jobs=16).fit(tr, ytr)
            qhi = LGBMQuantile(SENSOR, ms, 1 - alpha / 2, n_jobs=16).fit(tr, ytr)
            ql_t, qh_t = qlo.predict(te), qhi.predict(te)
            clo, chi, i2 = C.cqr(qlo.predict(ca), qhi.predict(ca), yca, ql_t, qh_t, alpha, idx=gsub)
            sd[f"qlo_{alpha}"], sd[f"qhi_{alpha}"] = ql_t, qh_t
            for meth, l, h, q in (("split_gsub", lo, hi, i1["qhat"]), ("cqr_gsub", clo, chi, i2["qhat"])):
                rows.append(pd.DataFrame({"GLORIA_ID": ids, "wb_group": wte, "seed": s, "alpha": alpha, "method": meth,
                                          "arm": "A", "y": yte, "lo": l, "hi": h, "qhat": q, "n_cal_units": len(gsub),
                                          "quality_tier": sd["quality_tier"].to_numpy()}))
        ss.append(sd)
        print(f"[{target}] seed {s} done", flush=True)
    ss = pd.concat(ss)
    cm = arm_c(ss)
    info = {"n_test": len(te), "n_test_sites": te["site_id"].nunique(), "n_test_wb": te["wb_group"].nunique(),
            "n_pool": len(pool), "n_pool_wb": pool["wb_group"].nunique()}
    return pd.concat(rows), pd.concat(pts), cm, info


def fast_metrics(y, lo, hi, groups, alpha, min_group_n: int = 10) -> dict:
    """Same outputs as src.eval.metrics.interval_metrics for the keys used here, vectorised by groupby."""
    y, lo, hi = (np.asarray(v, float) for v in (y, lo, hi))
    inf_row = np.isinf(lo) | np.isinf(hi)
    with np.errstate(over="ignore"):
        width = np.where(inf_row, np.inf, 10.0 ** (hi - lo))
    d = pd.DataFrame({"g": np.asarray(groups), "c": ((y >= lo) & (y <= hi)).astype(float), "w": width})
    agg = d.groupby("g", sort=True).agg(cov=("c", "mean"), n=("c", "size"), w=("w", "median"))
    big = agg["n"] >= min_group_n
    return {"cov_wb": float(agg["cov"].mean()), "cov_pooled": float(d["c"].mean()),
            "cov_worst_ge10": float(agg.loc[big, "cov"].min()) if big.any() else np.nan, "n_wb_ge10": int(big.sum()),
            "width_wb": float(agg["w"].mean()), "width_pooled_median": float(np.median(width))}


def arm_c(ss: pd.DataFrame) -> pd.DataFrame:
    """Per-partition metrics only (rows are not stored: 200 partitions x 4 budgets)."""
    out = []
    wbs = np.array(sorted(ss["wb_group"].unique()))
    by_seed = {s: d for s, d in ss.groupby("seed")}
    for p in range(N_PART):
        s = p % len(SEEDS)
        d = by_seed[s]
        perm = np.random.default_rng(PART_SEED + p).permutation(wbs)
        half = perm[: len(wbs) // 2]
        ev = d[~d["wb_group"].isin(set(half))]
        for k in BUDGETS:
            cal_wb = set(half if k == "all" else half[: int(k)])
            ca = d[d["wb_group"].isin(cal_wb)]
            gsub = C.group_subsample(ca["wb_group"].to_numpy(), np.random.default_rng(GSUB_SEED + 100000 + p))
            for alpha in ALPHAS:
                lo, hi, _ = C.split_conformal(ca["pred_sat"].to_numpy(), ca["y"].to_numpy(), ev["pred_sat"].to_numpy(),
                                              alpha, idx=gsub)
                clo, chi, _ = C.cqr(ca[f"qlo_{alpha}"].to_numpy(), ca[f"qhi_{alpha}"].to_numpy(), ca["y"].to_numpy(),
                                    ev[f"qlo_{alpha}"].to_numpy(), ev[f"qhi_{alpha}"].to_numpy(), alpha, idx=gsub)
                for meth, l, h in (("split_gsub", lo, hi), ("cqr_gsub", clo, chi)):
                    m10 = fast_metrics(ev["y"], l, h, ev["wb_group"], alpha, 10)
                    m30 = fast_metrics(ev["y"], l, h, ev["wb_group"], alpha, 30)
                    out.append({"part": p, "k": k, "alpha": alpha, "method": meth, "n_cal_units": len(gsub),
                                "cov_wb": m10["cov_wb"], "cov_pooled": m10["cov_pooled"],
                                "cov_worst_ge10": m10["cov_worst_ge10"], "n_wb_ge10": m10["n_wb_ge10"],
                                "cov_worst_ge30": m30["cov_worst_ge10"], "n_wb_ge30": m30["n_wb_ge10"],
                                "width_pooled_median": m10["width_pooled_median"], "width_wb": m10["width_wb"]})
    return pd.DataFrame(out)


def c_keys(target: str, cm: pd.DataFrame) -> list[dict]:
    recs = []
    for (k, meth, alpha), d in cm.groupby(["k", "method", "alpha"]):
        for c in ["cov_wb", "cov_pooled", "cov_worst_ge10", "n_wb_ge10", "cov_worst_ge30", "n_wb_ge30",
                  "width_pooled_median", "width_wb", "n_cal_units"]:
            base = f"aqc.{target}.C_k{k}.{meth}.a{alpha:.2f}.{c}"
            recs += [{"key": f"{base}.mean", "value": d[c].mean()}, {"key": f"{base}.p025", "value": d[c].quantile(0.025)},
                     {"key": f"{base}.p975", "value": d[c].quantile(0.975)}]
    return recs


def tier_keys(target: str, rows: pd.DataFrame) -> list[dict]:
    recs = []
    a = rows[(rows["arm"] == "A") & (rows["alpha"] == 0.10)]
    for (meth, tier), d in a.groupby(["method", "quality_tier"]):
        cov = d.assign(c=(d["y"] >= d["lo"]) & (d["y"] <= d["hi"])).groupby("seed")["c"].mean()
        recs += [{"key": f"aqc.{target}.A.{meth}.a0.10.tier_{tier}.cov_pooled.mean", "value": cov.mean()},
                 {"key": f"aqc.{target}.A.{meth}.a0.10.tier_{tier}.n", "value": len(d) / d["seed"].nunique()}]
    return recs


def main() -> None:
    _rs2.interval_metrics = fast_metrics  # identical to interval_metrics on synthetic data (session 5 check), vectorised
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", default="Chla,TSS")
    a = ap.parse_args()
    g = pd.read_parquet(ROOT / "data" / "processed" / "gloria.parquet")
    recs = []
    for t in a.targets.split(","):
        rows, pts, cm, info = run(t, g)
        rows.to_parquet(OUTD / f"aqc_rows_{t}.parquet", index=False)
        pts.to_parquet(OUTD / f"aqc_points_{t}.parquet", index=False)
        cm.to_csv(OUTD / f"aqc_armC_{t}.csv", index=False)
        recs += summarise(t, rows.drop(columns="quality_tier"), pts, 0, info, key0=f"aqc.{t}", min_n=(10, 30))
        recs += c_keys(t, cm) + tier_keys(t, rows)
    pd.DataFrame(recs).to_csv(OUTD / "aqc_summary.csv", index=False)
    print(f"[run_aquacorr] wrote aqc_summary.csv ({len(recs)} keys)", flush=True)


if __name__ == "__main__":
    main()
