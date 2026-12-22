"""R4 data: AquaCorr Sentinel-2 test table, ACOLITE q pairs (PREREG_R4 section 1)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results" / "relaunch_r4"
SRC = ROOT / "data" / "raw" / "satellite" / "aquacorr_global" / "aquacorr_s2_columns.parquet"
B = ["msi_B2", "msi_B3", "msi_B4"]
LABEL = {"Chla": "chla_value", "TSS": "tss_value"}
SCREEN = 0.0314
EARTH_KM = 6371.0


def clusters(df):
    s = df.groupby("site_id", as_index=False)[["lat", "lon"]].first()
    lab = DBSCAN(eps=5.0 / EARTH_KM, min_samples=1, metric="haversine", algorithm="ball_tree").fit_predict(np.radians(s[["lat", "lon"]].to_numpy()))
    return s.assign(cluster=lab)[["site_id", "cluster"]]


def base_rows():
    a = pd.read_parquet(SRC)
    a["g560"] = a["rrs_560_median"].where(a["rrs_560_median"].notna(), a["rrs_559_median"])
    return a


def build_test(target, a):
    flow = []
    def rec(rule, d):
        flow.append(dict(target=target, rule=rule, rows=len(d), sites=d["site_id"].nunique(),
                         clusters=int(clusters(d)["cluster"].nunique()) if len(d) else 0))
    x = a; rec("all Sentinel-2 rows", x)
    x = x[x["passed_qc"].astype(bool)]; rec("passed_qc", x)
    x = x[x["rrs_864_median"] <= SCREEN]; rec("rrs_864_median <= 0.0314 (water screen)", x)
    x = x[(x["rrs_492_median"] > 0) & (x["g560"] > 0) & (x["rrs_665_median"] > 0)]; rec("three bands > 0", x)
    x = x[x[LABEL[target]].notna() & (x[LABEL[target]] > 0)]; rec(f"{target} label present and > 0", x)
    x = x[~x["source"].astype(str).str.contains("GLORIA")]; rec("source not GLORIA", x)
    x = x.merge(clusters(x), on="site_id")
    t = pd.DataFrame({"site_id": x["site_id"].to_numpy(), "cluster": x["cluster"].to_numpy(), "lat": x["lat"].to_numpy(), "lon": x["lon"].to_numpy(),
                      "y": np.log10(x[LABEL[target]].astype(float).to_numpy()),
                      "msi_B2": x["rrs_492_median"].to_numpy() / np.pi, "msi_B3": x["g560"].to_numpy() / np.pi, "msi_B4": x["rrs_665_median"].to_numpy() / np.pi})
    return t.reset_index(drop=True), pd.DataFrame(flow)


def build_qpairs(a, g):
    """AquaCorr S2 rows with source GLORIA joined to the GLORIA in situ MSI spectrum (site_id GLORIA_GID_n = GLORIA_ID GID_n)."""
    x = a[a["source"].astype(str).str.contains("GLORIA") & a["passed_qc"].astype(bool)].copy()
    n0 = len(x)
    x = x[x["rrs_864_median"] <= SCREEN]; n1 = len(x)
    x = x[(x["rrs_492_median"] > 0) & (x["g560"] > 0) & (x["rrs_665_median"] > 0)]; n2 = len(x)
    x["GLORIA_ID"] = x["site_id"].str.replace("GLORIA_", "", regex=False)
    m = x.merge(g[["GLORIA_ID", "wb_group", "spec_hash"] + B], on="GLORIA_ID", suffixes=("_sat", ""))
    m = m[(m[B] > 0).all(axis=1)]
    sat = np.column_stack([m["rrs_492_median"], m["g560"], m["rrs_665_median"]]) / np.pi
    P = pd.DataFrame({"GLORIA_ID": m["GLORIA_ID"].to_numpy(), "wb_group": m["wb_group"].to_numpy(), "spec_hash": m["spec_hash"].to_numpy(),
                      **{f"ins_{c}": m[c].to_numpy() for c in B}, **{f"sat_{c}": sat[:, j] for j, c in enumerate(B)}})
    flow = pd.DataFrame([dict(rule="AquaCorr S2 rows, source GLORIA, passed_qc", rows=n0), dict(rule="rrs_864_median <= 0.0314", rows=n1),
                         dict(rule="three bands > 0", rows=n2), dict(rule="joined to GLORIA in situ MSI spectrum, positive", rows=len(P))])
    flow["water_bodies"] = [np.nan, np.nan, np.nan, P["wb_group"].nunique()]
    return P.reset_index(drop=True), flow
