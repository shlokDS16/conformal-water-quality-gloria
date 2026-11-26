"""Read the Sentinel-2 rows and the columns needed by prereg Amendment 7 from AquaCorr-Global v1.0.

The 377 MB parquet on Zenodo is read by HTTP range requests (column projection), about 70 MB transferred.
Nothing is filtered except sensor (S2A, S2B); all Amendment 7 rules are applied in run_aquacorr.py.
Output: data/raw/satellite/aquacorr_global/aquacorr_s2_columns.parquet
"""
from __future__ import annotations

from pathlib import Path

import fsspec
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
URL = "https://zenodo.org/api/records/21927415/files/aquacorr_matchups.parquet/content"
OUT = ROOT / "data" / "raw" / "satellite" / "aquacorr_global" / "aquacorr_s2_columns.parquet"
BASE = ["matchup_id", "site_id", "source", "quality_tier", "lat", "lon", "date_insitu", "date_satellite", "sensor",
        "scene_id", "sza", "window_valid_pixels", "passed_qc", "flag_negative_rrs", "flag_high_cv",
        "flag_insufficient_pixels", "flag_high_sza", "flag_acolite", "chla_value", "chla_selection", "tss_value",
        "tss_selection", "chla_srcflag", "tss_srcflag", "sdd_srcflag", "coord_centroid"]
BANDS = ["492", "559", "560", "665", "864"]


def main() -> None:
    fs = fsspec.filesystem("https")
    with fs.open(URL, block_size=2 ** 22) as f:
        pf = pq.ParquetFile(f)
        names = pf.schema_arrow.names
        cols = [c for c in BASE + [f"rrs_{b}_{k}" for b in BANDS for k in ("median", "cv")] if c in names]
        parts = []
        for rg in range(pf.metadata.num_row_groups):
            t = pf.read_row_group(rg, columns=cols)
            t = t.filter(pc.is_in(t["sensor"], value_set=pa.array(["S2A", "S2B"])))
            parts.append(t)
            print(f"[fetch_aquacorr] row group {rg}: {t.num_rows} S2 rows", flush=True)
    tab = pa.concat_tables(parts)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(tab, OUT)
    print(f"[fetch_aquacorr] wrote {OUT} ({tab.num_rows} rows, {len(cols)} columns)", flush=True)


if __name__ == "__main__":
    main()
