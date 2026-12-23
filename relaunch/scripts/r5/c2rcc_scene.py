"""C2RCC (SNAP gpt, c2rcc.msi) on one unzipped L1C SAFE for the GLORIA sites of one scene.
Importable: run_c2rcc(safe, sites_df, work_dir) -> (status, rows_df, info). CLI: c2rcc_scene.py <safe> <work_dir> <sites_csv> <result_csv>
sites_csv columns: GLORIA_ID,Latitude,Longitude,scene_id. No in situ / label value is read or used.
Site clusters and box (1.5 km margin) exactly as scripts/fullband/run_scene.py; 3x3 window around the nearest pixel at 10 m."""
import sys, os, glob, json, time, subprocess, shutil, numpy as np, pandas as pd, netCDF4 as nc
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r5common import GPT, GRAPH
MARGIN_M = 1500.0
BANDS = [("B1", 443), ("B2", 492), ("B3", 560), ("B4", 665), ("B5", 704), ("B6", 740), ("B7", 783)]
SNAP_VERSION = open(r"C:\esa-snap\VERSION.txt").read().strip().split()[0]
BAD_FLAGS = ("Rtosa_OOS", "Rhow_OOR", "Cloud_risk")

def clusters(df, thr=0.25):   # identical to run_scene.py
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

def _find_var(ds, base):
    """Rrs variable for band base (e.g. 'B3'): prefer rrs_B3; else rhow_B3 (-> /pi)"""
    for n, div in ((f"rrs_{base}", 1.0), (f"Rrs_{base}", 1.0), (f"rhow_{base}", np.pi)):
        if n in ds.variables: return n, div
    return None, None

def _flag_defs(v):
    names = str(v.getncattr("flag_meanings")).split(); vals = list(np.array(v.getncattr("flag_masks")).ravel())
    return dict(zip(names, [int(x) for x in vals]))

def run_c2rcc(safe, sites, work, timeout=3 * 3600):
    sites = sites.reset_index(drop=True).copy(); sites["cl"] = clusters(sites)
    rows = []; info = dict(gpt_s=0.0, flagdefs=None)
    mtd = glob.glob(os.path.join(safe, "MTD_MSIL1C.xml"))
    if not mtd: return "no_mtd", pd.DataFrame(), info
    for c, sub in sites.groupby("cl"):
        la0, la1 = sub.Latitude.min(), sub.Latitude.max(); lo0, lo1 = sub.Longitude.min(), sub.Longitude.max()
        dlat = MARGIN_M / 111000.0; dlon = dlat / max(np.cos(np.radians((la0 + la1) / 2)), 0.1)
        S, W, N, E = float(la0 - dlat), float(lo0 - dlon), float(la1 + dlat), float(lo1 + dlon)
        wkt = f"POLYGON(({W} {S},{E} {S},{E} {N},{W} {N},{W} {S}))"
        od = os.path.join(work, f"c{c}"); shutil.rmtree(od, ignore_errors=True); os.makedirs(od)
        outf = os.path.join(od, "c2rcc.nc")
        cmd = [GPT, GRAPH, f"-Pinput={mtd[0]}", f"-Pregion={wkt}", f"-Poutput={outf}", "-q", "4", "-c", "2G"]
        t0 = time.time()
        with open(os.path.join(od, "gpt.log"), "w", encoding="utf-8", errors="replace") as lf:
            p = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, timeout=timeout)
        info["gpt_s"] += time.time() - t0
        if p.returncode != 0 or not os.path.exists(outf):
            tail = open(os.path.join(od, "gpt.log"), errors="replace").read()[-300:].replace("\n", " ")
            return f"gpt_failed rc={p.returncode} {tail}", pd.DataFrame(), info
        rows += _extract(outf, sub, c, info)
        shutil.rmtree(od, ignore_errors=True)
    return "ok", pd.DataFrame(rows), info

def _extract(outf, sub, c, info):
    r = nc.Dataset(outf); out = []
    lat = np.array(r["lat"][:], dtype="float64"); lon = np.array(r["lon"][:], dtype="float64")
    if lat.ndim == 1: lon, lat = np.meshgrid(lon, lat)
    H, W = lat.shape
    def arr(n):
        a = np.ma.filled(np.ma.masked_invalid(r[n][:]).astype("float64"), np.nan); a[(a > 1e30) | (a < -1e30)] = np.nan; return a
    names = {b: _find_var(r, b) for b, _ in BANDS}
    A = {b: arr(n) / dv for b, (n, dv) in names.items() if n}
    fl = r["c2rcc_flags"]; fdef = _flag_defs(fl); info["flagdefs"] = fdef
    flags = np.ma.filled(fl[:], 0).astype("int64")
    bad = 0
    for nme in BAD_FLAGS:
        if nme in fdef: bad |= fdef[nme]
    for _, s in sub.iterrows():
        rec = dict(GLORIA_ID=s.GLORIA_ID, scene_id=s.scene_id, cluster=c, snap_version=SNAP_VERSION, rrs_source=names["B3"][0])
        dl = (lat - s.Latitude) ** 2 + ((lon - s.Longitude) * np.cos(np.radians(s.Latitude))) ** 2
        i, j = np.unravel_index(np.nanargmin(dl), dl.shape); dist = float(np.sqrt(dl[i, j]) * 111000)
        rec.update(pix_i=int(i), pix_j=int(j), dist_m=round(dist, 1))
        if dist > 30 or i < 1 or j < 1 or i >= H - 1 or j >= W - 1:
            rec["status"] = "outside_extent"; out.append(rec); continue
        sl = (slice(i - 1, i + 2), slice(j - 1, j + 2))
        st6 = np.stack([A[b][sl] for b, _ in BANDS[:6]], 0)
        fin6 = np.all(np.isfinite(st6), axis=0); pos6 = fin6 & np.all(st6 > 0, axis=0)
        fw = flags[sl]
        okflag = (fw & bad) == 0
        # default validPixelExpression (B8>0 && B8<0.1): pixels failing it are written as NaN by the operator -> counted via finite
        valid = pos6 & okflag
        rec["n_finite"] = int(fin6.sum()); rec["n_valid"] = int(valid.sum())
        for b, _ in BANDS:
            rec[f"c2rcc_{b}"] = float(np.nanmedian(A[b][sl][valid])) if (b in A and valid.any()) else np.nan
        rec["cv_B3"] = np.nan
        for nme, m in fdef.items(): rec[f"nflag_{nme}"] = int(((fw & m) != 0).sum())
        rec["n_flag_bad"] = int((~okflag).sum())
        rec["status"] = "ok"; out.append(rec)
    r.close(); return out

if __name__ == "__main__":
    safe, work, sites_csv, res_csv = sys.argv[1:5]
    sites = pd.read_csv(sites_csv); os.makedirs(work, exist_ok=True)
    st, df, info = run_c2rcc(safe, sites, work)
    print("STATUS", st, "gpt_s", round(info["gpt_s"], 1))
    if st == "ok": df.to_csv(res_csv, index=False); print("rows", len(df), "ok", int((df.status == "ok").sum()))
    sys.exit(0 if st == "ok" else 2)
