"""F1 data: coordinates of confirmatory pair water bodies and AquaCorr clusters. Run from the project root:
py -3.14 scripts/relaunch/site_coords.py -> results/relaunch_r4a2/figdata/site_coords.csv
AquaCorr: src/relaunch/r4/data.py clusters sites with DBSCAN (eps 5 km haversine, min_samples 1) = grouping into water-body units,
NOT a distance exclusion. Rows are the build_test() tables (same rules as R4A2), clusters present for Chla and/or TSS."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.relaunch.r4.data import base_rows, build_test

OUT = ROOT / "results" / "relaunch_r4a2" / "figdata"
pt = pd.read_csv(ROOT / "results" / "relaunch_pilot_v0" / "pair_table_v0.csv",
                 usecols=["GLORIA_ID", "scene_id", "wb_group", "Latitude", "Longitude", "log10_Chla", "log10_TSS"])
ai = pd.read_csv(ROOT / "results" / "fullband" / "acolite_input.csv")
m = pt.merge(ai[["GLORIA_ID", "n_valid", "lag_h"]], on="GLORIA_ID", how="left")
m["loose"] = (m["n_valid"] >= 5) & (m["lag_h"] <= 24)
m["strict"] = m["loose"] & (m["lag_h"] <= 3) & (m["n_valid"] == 9)
m["in_pass12"] = m["GLORIA_ID"].isin(ai["GLORIA_ID"])
g = m.groupby("wb_group").agg(lat=("Latitude", "mean"), lon=("Longitude", "mean"), n_pairs=("GLORIA_ID", "size"),
                              n_loose=("loose", "sum"), n_strict=("strict", "sum"), n_in_pass12=("in_pass12", "sum"),
                              has_chla=("log10_Chla", lambda s: bool(s.notna().any())), has_tss=("log10_TSS", lambda s: bool(s.notna().any())),
                              chla_loose=("log10_Chla", lambda s: 0)).reset_index()
# labelled loose rows per target
for t, c in (("chla", "log10_Chla"), ("tss", "log10_TSS")):
    k = m[m["loose"] & m[c].notna()].groupby("wb_group").size()
    g[f"n_loose_{t}"] = g["wb_group"].map(k).fillna(0).astype(int)
g = g.drop(columns="chla_loose")
g["role"] = np.where(g["n_loose"] > 0, "confirmatory pair", "pair, not analysed (pass 3 / invalid)")
pair = g.rename(columns={"wb_group": "water_body"})
pair["n_rows"] = pair["n_pairs"]
a = base_rows(); parts = []
for t in ("Chla", "TSS"):
    d, _ = build_test(t, a)
    s = d.groupby("cluster").agg(lat=("lat", "mean"), lon=("lon", "mean"), n_rows=("y", "size"), n_sites=("site_id", "nunique")).reset_index()
    s["target"] = t; parts.append(s)
aq = pd.concat(parts)
# DBSCAN labels are computed separately per target (build_test), so one row per (target, cluster); never merge across targets
aqc = aq.copy()
aqc["water_body"] = "AQ_" + aqc["target"] + "_" + aqc["cluster"].astype(str)
aqc["role"] = "AquaCorr cluster"
aqc["has_chla"] = aqc["target"] == "Chla"; aqc["has_tss"] = aqc["target"] == "TSS"
aqc["n_loose_chla"] = np.where(aqc.has_chla, aqc["n_rows"], 0); aqc["n_loose_tss"] = np.where(aqc.has_tss, aqc["n_rows"], 0)
cols = ["water_body", "role", "lat", "lon", "has_chla", "has_tss", "n_rows", "n_loose", "n_strict", "n_in_pass12", "n_loose_chla", "n_loose_tss"]
out = pd.concat([pair.reindex(columns=cols), aqc.reindex(columns=cols)], ignore_index=True)
out["target_availability"] = np.select([out.has_chla & out.has_tss, out.has_chla, out.has_tss], ["Chla+TSS", "Chla", "TSS"], "none")
out.to_csv(OUT / "site_coords.csv", index=False)
print(out.groupby("role").agg(n=("water_body", "size"), chla=("has_chla", "sum"), tss=("has_tss", "sum")))
c = out[out.role == "confirmatory pair"]
print("confirmatory WB", len(c), "Chla labelled loose", int((c.n_loose_chla > 0).sum()), "TSS", int((c.n_loose_tss > 0).sum()))
print("aq clusters per target", aq.groupby("target")["cluster"].nunique().to_dict())
print(out[["lat", "lon"]].describe().loc[["min", "max"]])
