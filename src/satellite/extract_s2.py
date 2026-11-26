"""Sentinel-2 L2A (Sen2Cor) point extraction at GLORIA stations, via Microsoft Planetary Computer.

No account is needed: STAC search is public and asset URLs are signed with an anonymous SAS token
(https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-2-l2a).

For every GLORIA sample with a primary target value dated on or after 2015-06-27 and every L2A item
whose footprint contains the station within +-1 day, the script reads a 3 x 3 window of B02-B04 (10 m),
B05-B06 (20 m), B01 (1 x 1, 60 m) and SCL (20 m 3 x 3) around the station and writes one row per
(sample, item). No reflectance is filtered here: quality rules are applied later, as fixed in the
pre-registration amendment, so that extraction and analysis stay separate.

Output: results/satellite_v1/s2_extract.csv (appended, resumable by GLORIA_ID).
Usage: python -m src.satellite.extract_s2 [--limit N] [--workers 6]
"""
from __future__ import annotations

import argparse
import csv
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import requests
from pyproj import Transformer
from rasterio.windows import Window

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "satellite_v1" / "s2_extract.csv"
STAC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
SAS = "https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-2-l2a"
BANDS = {"SCL": 3, "B01": 1, "B02": 3, "B03": 3, "B04": 3, "B05": 3, "B06": 3}  # SCL first
TARGET_POP = ["chla_primary", "tss_primary", "secchi_primary", "acdom_primary"]
FIELDS = ["GLORIA_ID", "item_id", "item_datetime", "dt_hours", "platform", "proc_baseline",
          "boa_offset_applied", "mgrs_tile", "cloud_cover_scene", "sun_zenith", "view_zenith",
          "px_row", "px_col"]
for b, w in BANDS.items():
    if b == "SCL":
        FIELDS += ["SCL_centre", "SCL_n_water", "SCL_n_cloud", "SCL_n_shadow", "SCL_classes"]
    else:
        FIELDS += [f"{b}_centre", f"{b}_median", f"{b}_std", f"{b}_n"]
FIELDS += ["status"]

_tok = {"token": None, "t": 0.0}
_lock = threading.Lock()
os_env = {"GDAL_HTTP_MAX_RETRY": "5", "GDAL_HTTP_RETRY_DELAY": "3", "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
          "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif"}


def token() -> str:
    with _lock:
        if _tok["token"] is None or time.time() - _tok["t"] > 1800:
            for k in range(6):
                try:
                    r = requests.get(SAS, timeout=60)
                    r.raise_for_status()
                    _tok["token"], _tok["t"] = r.json()["token"], time.time()
                    break
                except Exception:
                    time.sleep(10 * (k + 1))
        return _tok["token"]


def search(lon: float, lat: float, t: pd.Timestamp) -> list[dict]:
    body = {"collections": ["sentinel-2-l2a"],
            "intersects": {"type": "Point", "coordinates": [lon, lat]},
            "datetime": f"{(t - pd.Timedelta(days=1)).isoformat()}/{(t + pd.Timedelta(days=1)).isoformat()}",
            "limit": 50}
    for k in range(6):
        try:
            r = requests.post(STAC, json=body, timeout=90)
            if r.status_code == 429:
                time.sleep(15 * (k + 1)); continue
            r.raise_for_status()
            return r.json().get("features", [])
        except Exception:
            time.sleep(10 * (k + 1))
    raise RuntimeError("STAC search failed")


def read_window(href: str, lon: float, lat: float, size: int):
    with rasterio.Env(**os_env):
        with rasterio.open(f"{href}?{token()}") as src:
            x, y = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True).transform(lon, lat)
            row, col = src.index(x, y)
            if not (0 <= row < src.height and 0 <= col < src.width):
                return None, row, col
            h = size // 2
            win = Window(col - h, row - h, size, size)
            arr = src.read(1, window=win, boundless=True, fill_value=0).astype(float)
            return arr, row, col


def process(rec: dict) -> list[dict]:
    t = pd.Timestamp(rec["Date_Time_UTC"])
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    rows = []
    for it in search(rec["Longitude"], rec["Latitude"], t):
        p = it["properties"]
        it_t = pd.Timestamp(p["datetime"])
        base = str(p.get("s2:processing_baseline", ""))
        try:
            offset = 1000.0 if float(base) >= 4.0 else 0.0
        except ValueError:
            offset = np.nan
        row = {"GLORIA_ID": rec["GLORIA_ID"], "item_id": it["id"], "item_datetime": p["datetime"],
               "dt_hours": round((it_t - t).total_seconds() / 3600.0, 3), "platform": p.get("platform"),
               "proc_baseline": base, "boa_offset_applied": offset, "mgrs_tile": p.get("s2:mgrs_tile"),
               "cloud_cover_scene": p.get("eo:cloud_cover"),
               "sun_zenith": p.get("s2:mean_solar_zenith"), "view_zenith": p.get("s2:mean_view_zenith", np.nan),
               "status": "ok"}
        try:
            for b, w in BANDS.items():
                arr, r_, c_ = read_window(it["assets"][b]["href"], rec["Longitude"], rec["Latitude"], w)
                if arr is None:
                    row["status"] = "outside_raster"; break
                if b == "SCL":
                    v = arr.astype(int).ravel()
                    row.update({"SCL_centre": int(arr[w // 2, w // 2]), "SCL_n_water": int((v == 6).sum()),
                                "SCL_n_cloud": int(np.isin(v, [8, 9, 10]).sum()), "SCL_n_shadow": int((v == 3).sum()),
                                "SCL_classes": ";".join(map(str, v))})
                    row["px_row"], row["px_col"] = r_, c_
                    # efficiency only: rows failing the Amendment 6 SCL rule are kept, band reads skipped
                    if not (row["SCL_centre"] == 6 and row["SCL_n_water"] == 9 and row["SCL_n_cloud"] == 0
                            and row["SCL_n_shadow"] == 0):
                        row["status"] = "scl_fail"; break
                else:
                    valid = arr[arr > 0]  # 0 = no data in L2A
                    rho = (valid - (offset if offset == offset else 0.0)) / 10000.0
                    centre = arr[w // 2, w // 2]
                    row.update({f"{b}_centre": (centre - (offset if offset == offset else 0.0)) / 10000.0 if centre > 0 else np.nan,
                                f"{b}_median": float(np.median(rho)) if rho.size else np.nan,
                                f"{b}_std": float(np.std(rho)) if rho.size else np.nan, f"{b}_n": int(rho.size)})
        except Exception as e:  # keep the row, record the failure
            row["status"] = f"error:{type(e).__name__}"
        rows.append(row)
    if not rows:
        rows.append({"GLORIA_ID": rec["GLORIA_ID"], "status": "no_item"})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    g = pd.read_parquet(ROOT / "data" / "processed" / "gloria.parquet")
    g["t"] = pd.to_datetime(g["Date_Time_UTC"], utc=True, errors="coerce")
    sel = g[g[TARGET_POP].any(axis=1) & (g["t"] >= pd.Timestamp("2015-06-27", tz="UTC"))
            & g["Latitude"].notna() & g["Longitude"].notna()]
    sel = sel[["GLORIA_ID", "Latitude", "Longitude", "Date_Time_UTC"]].to_dict("records")
    done = set()
    if OUT.exists():
        done = set(pd.read_csv(OUT, usecols=["GLORIA_ID", "status"]).query("~status.str.startswith('error')", engine="python")["GLORIA_ID"])
    todo = [r for r in sel if r["GLORIA_ID"] not in done]
    if a.limit:
        todo = todo[: a.limit]
    print(f"[extract_s2] eligible {len(sel)}, done {len(done)}, to do {len(todo)}", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    new = not OUT.exists()
    with open(OUT, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        with ThreadPoolExecutor(a.workers) as ex:
            futs = {ex.submit(process, r): r for r in todo}
            for k, fu in enumerate(as_completed(futs), 1):
                try:
                    rows = fu.result()
                except Exception as e:
                    rows = [{"GLORIA_ID": futs[fu]["GLORIA_ID"], "status": f"error:{type(e).__name__}"}]
                for r in rows:
                    w.writerow(r)
                f.flush()
                if k % 50 == 0:
                    print(f"[extract_s2] {k}/{len(todo)}", flush=True)
    print("[extract_s2] done", flush=True)


if __name__ == "__main__":
    main()
