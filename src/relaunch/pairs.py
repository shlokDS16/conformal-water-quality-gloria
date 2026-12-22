"""Step 1: radiometric pair table (in situ MSI-simulated Rrs vs Sentinel-2 L2A) from s2_extract.csv.

s2_extract.csv has two row layouts under one header (extractor field order changed at the restart):
  L1: header order (B01..B06 stats, then SCL fields)      -> field 17 is a number (B02_centre)
  L2: extractor order (SCL fields, then B01..B06 stats)   -> field 17 is SCL_classes ('6;6;...')
pd.read_csv with the header misreads every L2 row; this loader parses both layouts explicitly.
Usage: python -m src.relaunch.pairs
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "results" / "satellite_v1" / "s2_extract.csv"
OUT = ROOT / "results" / "relaunch_pilot_v0"
BANDS = ["B01", "B02", "B03", "B04", "B05", "B06"]
MSI = ["msi_B1", "msi_B2", "msi_B3", "msi_B4", "msi_B5", "msi_B6"]
HEAD = ["GLORIA_ID", "item_id", "item_datetime", "dt_hours", "platform", "proc_baseline", "boa_offset_applied",
        "mgrs_tile", "cloud_cover_scene", "sun_zenith", "view_zenith", "px_row", "px_col"]
SCLF = ["SCL_centre", "SCL_n_water", "SCL_n_cloud", "SCL_n_shadow", "SCL_classes"]
BF = [f"{b}_{s}" for b in BANDS for s in ("centre", "median", "std", "n")]


def read_extract() -> pd.DataFrame:
    rows = list(csv.reader(open(SRC, newline="")))[1:]
    out = []
    for r in rows:
        l2 = ";" in r[17]
        order = HEAD + (SCLF + BF if l2 else BF + SCLF) + ["status"]
        d = dict(zip(order, r))
        d["layout"] = "L2" if l2 else "L1"
        out.append(d)
    df = pd.DataFrame(out)
    num = [c for c in HEAD[3:] + SCLF[:4] + BF if c not in ("platform", "proc_baseline", "mgrs_tile")]
    for c in num:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def build() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    OUT.mkdir(parents=True, exist_ok=True)
    x = read_extract()
    info = {"rows_total": len(x), "rows_L1": int((x.layout == "L1").sum()), "rows_L2": int((x.layout == "L2").sum()),
            "ok_rows": int((x.status == "ok").sum()), "ok_rows_L1": int(((x.status == "ok") & (x.layout == "L1")).sum()),
            "ok_rows_L2": int(((x.status == "ok") & (x.layout == "L2")).sum()),
            "ok_samples": int(x.loc[x.status == "ok", "GLORIA_ID"].nunique())}
    ok = x[x.status == "ok"].copy()
    ok["water_frac"] = ok["SCL_n_water"] / 9.0
    ok["acq"] = ok["item_datetime"].str[:19]
    ok["adt"] = ok["dt_hours"].abs()
    with np.errstate(divide="ignore", invalid="ignore"):
        ok["b3_cv"] = ok["B03_std"] / ok["B03_median"]
    ok["all_bands_valid"] = np.all([ok[f"{b}_n"] >= 1 for b in BANDS], axis=0)
    ok["strict"] = (ok["SCL_centre"] == 6) & (ok["SCL_n_water"] == 9) & (ok["SCL_n_cloud"] == 0) & \
                   (ok["SCL_n_shadow"] == 0) & ok["all_bands_valid"] & (ok["b3_cv"] <= 0.15) & (ok["B03_median"] > 0)
    # one acquisition per sample: mean of tiles of the same acquisition, smallest |dt| (as run_s2.build_matchups)
    agg = {f"{b}_rho": (f"{b}_median", "mean") for b in BANDS}
    per = ok.groupby(["GLORIA_ID", "acq"], as_index=False).agg(
        adt=("adt", "first"), n_tiles=("item_id", "size"), platform=("platform", "first"), water_frac=("water_frac", "min"),
        all_valid=("all_bands_valid", "min"), strict=("strict", "min"), layout=("layout", "first"),
        scene=("mgrs_tile", "first"), **agg)
    pair = per.sort_values(["GLORIA_ID", "adt", "acq"]).groupby("GLORIA_ID", as_index=False).first()
    for b, c in zip(BANDS, MSI):
        pair[f"sat_{c}"] = pair[f"{b}_rho"] / np.pi  # Rrs = rho / pi (checked in pi_check)
    g = pd.read_parquet(ROOT / "data" / "processed" / "gloria.parquet")
    keep = ["GLORIA_ID", "wb_group", "Date_Time_UTC", "Latitude", "Longitude"] + MSI + \
           ["complete_msi", "chla_primary", "tss_primary", "acdom_primary", "secchi_primary",
            "log10_Chla", "log10_TSS", "log10_aCDOM440", "log10_Secchi_depth"]
    pair = pair.merge(g[keep], on="GLORIA_ID", how="left")
    pair = pair.rename(columns={c: f"ins_{c}" for c in MSI})
    pair["scene_id"] = pair["scene"].astype(str) + "_" + pair["acq"]
    return pair, ok, info


def main():
    pair, ok, info = build()
    pair.to_csv(OUT / "pair_table_v0.csv", index=False)
    cols = [f"ins_{c}" for c in MSI]
    sat = pair[[f"sat_{c}" for c in MSI]].to_numpy()
    ins = pair[cols].to_numpy()
    rows = []
    for j, b in enumerate(BANDS):
        m = (sat[:, j] > 0) & (ins[:, j] > 0)
        rho = pair[f"{b}_rho"].to_numpy()
        rows.append({"band": b, "n": int(m.sum()),
                     "median_rho_over_insitu_Rrs": float(np.median(rho[m] / ins[m, j])),
                     "median_rho_over_pi_over_insitu_Rrs": float(np.median(sat[m, j] / ins[m, j])),
                     "median_log_ratio_sat_Rrs_insitu": float(np.median(np.log(sat[m, j] / ins[m, j]))),
                     "std_log_ratio": float(np.std(np.log(sat[m, j] / ins[m, j]))),
                     "frac_sat_nonpositive": float((sat[:, j] <= 0).mean())})
    pd.DataFrame(rows).to_csv(OUT / "pi_check_v0.csv", index=False)
    lab = pair["complete_msi"].astype(bool)
    cnt = {**info, "pairs": len(pair), "pairs_complete_insitu_msi": int(lab.sum()),
           "pairs_strict": int(pair["strict"].sum()), "water_bodies_all_pairs": int(pair["wb_group"].nunique()),
           "water_bodies_strict": int(pair.loc[pair.strict.astype(bool), "wb_group"].nunique()),
           "scenes_all": int(pair["scene_id"].nunique()), "scenes_strict": int(pair.loc[pair.strict.astype(bool), "scene_id"].nunique()),
           "median_adt_h": float(pair["adt"].median())}
    for t, c in [("Chla", "chla_primary"), ("TSS", "tss_primary"), ("aCDOM440", "acdom_primary"), ("Secchi_depth", "secchi_primary")]:
        lm = lab & pair[c].astype(bool) & pair[f"log10_{t}"].notna()
        cnt[f"{t}_labelled_pairs"] = int(lm.sum()); cnt[f"{t}_labelled_wb"] = int(pair.loc[lm, "wb_group"].nunique())
        sm = lm & pair.strict.astype(bool)
        cnt[f"{t}_strict_pairs"] = int(sm.sum()); cnt[f"{t}_strict_wb"] = int(pair.loc[sm, "wb_group"].nunique())
    old = pd.read_csv(ROOT / "results" / "satellite_v1" / "matchups_w24.csv")
    cnt["old_matchups_w24_rows"] = len(old)
    cnt["old_matchups_in_new_strict"] = int(old.GLORIA_ID.isin(pair.loc[pair.strict.astype(bool), "GLORIA_ID"]).sum())
    pd.DataFrame([cnt]).T.rename(columns={0: "value"}).to_csv(OUT / "pair_counts_v0.csv")
    print(pd.DataFrame([cnt]).T.to_string()); print(pd.DataFrame(rows).to_string())


if __name__ == "__main__":
    main()
