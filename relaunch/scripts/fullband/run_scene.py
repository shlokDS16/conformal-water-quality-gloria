"""Run ACOLITE DSF on one unzipped L1C SAFE for the GLORIA sites of one scene, extract 3x3 / centre pixels.
Runs under tools/acolite_venv python (3.12). usage: run_scene.py <safe_dir> <out_dir> <sites_csv> <result_csv>
sites_csv columns: GLORIA_ID,Latitude,Longitude,scene_id"""
import sys, os, glob, json, numpy as np, pandas as pd, netCDF4 as nc
R = r"C:\Users\Shlok\Downloads\Machine learning\Research paper"
sys.path.insert(0, R + r"\tools\acolite")
safe, outd, sites_csv, res_csv = sys.argv[1:5]
sites = pd.read_csv(sites_csv)
BANDS = [("B1", 443), ("B2", 492), ("B3", 560), ("B4", 665), ("B5", 704), ("B6", 740), ("B7", 783), ("B8", 833), ("B8A", 865)]
MARGIN_M = 1500.0

def clusters(df, thr=0.25):
    lab = -np.ones(len(df), int); la = df.Latitude.values; lo = df.Longitude.values; c = 0
    for i in range(len(df)):
        if lab[i] >= 0: continue
        st = [i]; lab[i] = c
        while st:
            k = st.pop()
            m = np.where((lab < 0) & (np.abs(la - la[k]) < thr) & (np.abs(lo - lo[k]) * np.cos(np.radians(la[k])) < thr))[0]
            lab[m] = c; st.extend(m.tolist())
        c += 1
    return lab
sites = sites.reset_index(drop=True); sites["cl"] = clusters(sites)

def nearest_name(ds, prefix, wl, tol=8):
    best = None
    for v in ds.variables:
        if v.startswith(prefix + "_") and v[len(prefix) + 1:].isdigit():
            w = int(v[len(prefix) + 1:])
            if best is None or abs(w - wl) < abs(best[0] - wl): best = (w, v)
    return best[1] if best and abs(best[0] - wl) <= tol else None

import acolite as ac
out_rows = []
for c, sub in sites.groupby("cl"):
    la0, la1 = sub.Latitude.min(), sub.Latitude.max(); lo0, lo1 = sub.Longitude.min(), sub.Longitude.max()
    dlat = MARGIN_M / 111000.0; dlon = dlat / max(np.cos(np.radians((la0 + la1) / 2)), 0.1)
    box = [float(la0 - dlat), float(lo0 - dlon), float(la1 + dlat), float(lo1 + dlon)]  # S W N E
    od = os.path.join(outd, f"c{c}"); os.makedirs(od, exist_ok=True)
    st = {"inputfile": safe, "output": od, "limit": box, "l2w_parameters": ["Rrs_*", "rhow_*"], "s2_target_res": 10,
          "verbosity": 2, "l1r_delete_netcdf": True}
    status = "ok"
    try:
        ac.acolite.acolite_run(settings=st)
        f2r = glob.glob(od + "/*_L2R.nc"); f2w = glob.glob(od + "/*_L2W.nc")
        if not f2r: raise RuntimeError("no L2R output")
    except Exception as e:
        status = "acolite_error:" + type(e).__name__ + ":" + str(e)[:120]
        for _, s in sub.iterrows():
            out_rows.append(dict(GLORIA_ID=s.GLORIA_ID, scene_id=s.scene_id, cluster=c, status=status))
        continue
    r = nc.Dataset(f2r[0]); w = nc.Dataset(f2w[0]) if f2w else None
    lat = np.array(r["lat"][:], dtype="float64"); lon = np.array(r["lon"][:], dtype="float64"); H, W = lat.shape
    cache = {}
    def get(ds, tag, name):
        k = (tag, name)
        if k not in cache:
            a = np.array(ds[name][:], dtype="float64"); a[(a > 1e30) | (a < -1e30)] = np.nan; cache[k] = a
        return cache[k]
    geo = {k: float(r.getncattr(k)) for k in ("sza", "vza", "raa", "vaa", "saa") if k in r.ncattrs()}
    aot = float(r.getncattr("ac_aot_550_mean")) if "ac_aot_550_mean" in r.ncattrs() else np.nan
    vn = {b: nearest_name(r, "rhos", wl) for b, wl in BANDS}
    wn = {b: (nearest_name(w, "Rrs", wl) if w is not None else None) for b, wl in BANDS}
    swir = nearest_name(r, "rhos", 1610); swir2 = nearest_name(r, "rhos", 2190)
    for _, s in sub.iterrows():
        rec = dict(GLORIA_ID=s.GLORIA_ID, scene_id=s.scene_id, cluster=c, box=json.dumps([round(x, 5) for x in box]),
                   acolite_mgrs=getattr(r, "mgrs_tile", ""), sensor=r.getncattr("sensor"), isodate=r.getncattr("isodate"), **geo, aot550=aot)
        dl = (lat - s.Latitude) ** 2 + ((lon - s.Longitude) * np.cos(np.radians(s.Latitude))) ** 2
        i, j = np.unravel_index(np.nanargmin(dl), dl.shape); dist = float(np.sqrt(dl[i, j]) * 111000)
        rec.update(pix_i=int(i), pix_j=int(j), dist_m=round(dist, 1))
        if dist > 30 or i < 1 or j < 1 or i >= H - 1 or j >= W - 1:
            rec["status"] = "outside_extent"; out_rows.append(rec); continue
        sl = (slice(i - 1, i + 2), slice(j - 1, j + 2))
        sw = get(r, "r", swir)[sl] if swir else np.full((3, 3), np.nan)
        sw2 = get(r, "r", swir2)[sl] if swir2 else np.full((3, 3), np.nan)
        stack = np.stack([get(r, "r", vn[b])[sl] for b, _ in BANDS if vn[b]], 0)
        allfin = np.all(np.isfinite(stack), axis=0)
        wat = allfin & np.isfinite(sw) & (sw <= 0.0215)
        rec["n_finite"] = int(allfin.sum()); rec["n_valid"] = int(wat.sum())
        for b, wl in BANDS:
            if not vn[b]: rec[f"Rrs_{b}_m3"] = rec[f"Rrs_{b}_m3w"] = rec[f"Rrs_{b}_c"] = np.nan; continue
            a = get(r, "r", vn[b]); win = a[sl] / np.pi
            rec[f"Rrs_{b}_m3"] = float(np.nanmedian(win)) if np.isfinite(win).any() else np.nan
            rec[f"Rrs_{b}_m3w"] = float(np.nanmedian(win[wat])) if wat.any() else np.nan
            rec[f"Rrs_{b}_c"] = float(a[i, j] / np.pi)
            if wn[b]:
                ww = get(w, "w", wn[b])[sl]
                rec[f"RrsL2W_{b}_m3"] = float(np.nanmedian(ww)) if np.isfinite(ww).any() else np.nan
            else: rec[f"RrsL2W_{b}_m3"] = np.nan
        rec["rhos_1610_m3"] = float(np.nanmedian(sw)) if np.isfinite(sw).any() else np.nan
        rec["rhos_2186_m3"] = float(np.nanmedian(sw2)) if np.isfinite(sw2).any() else np.nan
        if w is not None and "l2_flags" in w.variables:
            fl = np.array(w["l2_flags"][:]); fw = fl[sl].astype("int64")
            rec["l2_flags_c"] = int(fl[i, j]); rec["l2_flags_or3"] = int(np.bitwise_or.reduce(fw.ravel()))
            rec["n_l2w_unmasked"] = int((fw == 0).sum())
        rec["status"] = "ok"; out_rows.append(rec)
    r.close()
    if w is not None: w.close()
pd.DataFrame(out_rows).to_csv(res_csv, index=False)
print("RUN_SCENE DONE", len(out_rows))
