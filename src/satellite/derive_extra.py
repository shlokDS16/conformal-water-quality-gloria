"""Derived ledger keys for statements added in the session 5 review fixes (research/session5/06_REVIEW_FIXES.md).

Writes results/satellite_v1/derived_extra.csv (key,value) from files already in the project; no model is refitted
and no existing ledger file is changed:
  sat.w24.Chla.n_wb_le2, n_wb_ge5, n_in_wb_ge5                      water bodies by number of Chl-a match-ups
  sat.w24.Chla.<A|R>.split_gsub.a0.10.wb.<slug>.<cov|n>             coverage per water body with >= 5 match-ups,
                                                                    mean over the 20 model seeds
  aqc.<Chla|TSS>.rrs_median_<B2|B3|B4>                              AquaCorr test-row S2 Rrs medians (492, 560, 665 nm)
  gloria.<Chla|TSS>.msi_median_<B2|B3|B4>                           GLORIA simulated MSI medians of the training pool rows
  aqc.gloria_subset.rrs_median_<B2|B3|B4>, aqc.gloria_subset.n      AquaCorr rows whose source is GLORIA (positive Rrs)
Usage: python -m src.satellite.derive_extra
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from src import config
from src.models.features import complete_mask
from src.satellite import run_aquacorr as aq

ROOT = Path(__file__).resolve().parents[2]
OUTD = ROOT / "results" / "satellite_v1"


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.split(":", 1)[-1].lower()).strip("_")


def chla_water_bodies(out: dict) -> None:
    r = pd.read_parquet(OUTD / "rows_Chla_w24.parquet")
    r = r[(r["alpha"] == 0.10) & (r["method"] == "split_gsub")].copy()
    r["c"] = ((r["y"] >= r["lo"]) & (r["y"] <= r["hi"])).astype(float)
    n = r[(r["arm"] == "A") & (r["seed"] == 0)].groupby("wb_group").size()
    out["sat.w24.Chla.n_wb_le2"] = float((n <= 2).sum())
    out["sat.w24.Chla.n_wb_ge5"] = float((n >= 5).sum())
    out["sat.w24.Chla.n_in_wb_ge5"] = float(n[n >= 5].sum())
    for arm in ("A", "R"):
        cw = r[r["arm"] == arm].groupby(["seed", "wb_group"])["c"].mean().groupby("wb_group").mean()
        for wb in n.index:
            out[f"sat.w24.Chla.{arm}.split_gsub.a0.10.wb.{slug(wb)}.cov"] = float(cw[wb])
            out[f"sat.w24.Chla.n_wb.{slug(wb)}"] = float(n[wb])


def aquacorr_offset(out: dict) -> None:
    g = pd.read_parquet(ROOT / "data" / "processed" / "gloria.parquet")
    for t in ("Chla", "TSS"):
        te, _ = aq.build(t, g)
        ycol = f"log10_{t}"
        pool = g[g[config.PRIMARY_POPULATION[t]].astype(bool) & complete_mask(g, aq.SENSOR) & g[ycol].notna()]
        for b in ("B2", "B3", "B4"):
            out[f"aqc.{t}.rrs_median_{b}"] = float(te[f"msi_{b}"].median())
            out[f"gloria.{t}.msi_median_{b}"] = float(pool[f"msi_{b}"].median())
    x = pd.read_parquet(aq.SRC)
    s = x[x["source"] == "GLORIA"]
    out["aqc.gloria_subset.n"] = float(len(s))
    for b, c in (("B2", "rrs_492_median"), ("B3", "rrs_560_median"), ("B4", "rrs_665_median")):
        v = s[c]
        out[f"aqc.gloria_subset.rrs_median_{b}"] = float(v[v > 0].median())
        out[f"aqc.gloria_subset.n_{b}"] = float((v > 0).sum())


def main() -> None:
    out: dict[str, float] = {}
    chla_water_bodies(out)
    aquacorr_offset(out)
    d = pd.DataFrame({"key": list(out), "value": list(out.values())})
    d.to_csv(OUTD / "derived_extra.csv", index=False, lineterminator="\n")
    print(d.to_string())


if __name__ == "__main__":
    main()
