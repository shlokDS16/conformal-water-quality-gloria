"""Full-lake ACOLITE DSF run for one scene (venv py3.12: tools/acolite_venv). Downloads the L1C (resumable), runs ACOLITE with a lake bbox,
saves float32 arrays of rhos B1-B6 (443,492,560,665,704,740 nm), rhos_1610, lat/lon to results/fullband/scene_full/<scene>_rhos.npz, deletes zip, SAFE, ACOLITE output.
usage: scene_acolite.py <scene_id> <S> <W> <N> <E> [res_m]. Credentials only via keyring service 'cdse' (never printed)."""
import os, sys, glob, json, time, shutil, zipfile
import numpy as np, pandas as pd, requests, keyring, netCDF4 as nc
R = r"C:\Users\Shlok\Downloads\Machine learning\Research paper"
sys.path.insert(0, R + r"\tools\acolite")
sc = sys.argv[1]; box = [float(x) for x in sys.argv[2:6]]; res = int(sys.argv[6]) if len(sys.argv) > 6 else 20
FD = os.path.join(R, "results", "fullband", "scene_full"); os.makedirs(FD, exist_ok=True)
ZD = os.path.join(FD, "zip"); os.makedirs(ZD, exist_ok=True)
work = os.path.join(FD, "work"); out = os.path.join(FD, "acolite_out")
q = pd.read_csv(os.path.join(R, "results", "fullband", "scene_queue.csv")).set_index("scene").loc[sc]
zp = os.path.join(ZD, q.l1c_name + ".zip"); size = int(q.size_bytes)
T0 = time.time()
def log(m): print(f"{time.strftime('%H:%M:%S')} {m}", flush=True)
def token():
    u = keyring.get_password('cdse', 'username'); p = keyring.get_password('cdse', u)
    r = requests.post("https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token",
                      data=dict(client_id="cdse-public", grant_type="password", username=u, password=p), timeout=60)
    r.raise_for_status(); return r.json()["access_token"]
have = os.path.getsize(zp) if os.path.exists(zp) else 0
if have > size: os.remove(zp); have = 0
tprog = time.time(); backoff = 15; auth = 0
while have < size:
    if time.time() - tprog > 3600: log("BLOCKED: no download progress for 60 min"); sys.exit(3)
    try:
        h = {"Authorization": f"Bearer {token()}"}
        if have: h["Range"] = f"bytes={have}-"
        with requests.get(f"https://download.dataspace.copernicus.eu/odata/v1/Products({q.product_id})/$value", headers=h, stream=True, timeout=(30, 120)) as r:
            if r.status_code in (401, 403):
                auth += 1
                if auth >= 3: log(f"BLOCKED: HTTP {r.status_code}"); sys.exit(4)
                time.sleep(10); continue
            if r.status_code not in (200, 206): log(f"HTTP {r.status_code}"); time.sleep(backoff); backoff = min(backoff * 2, 300); continue
            if r.status_code == 200 and have: have = 0
            with open(zp, "ab" if have else "wb") as fh:
                for ch in r.iter_content(1 << 20):
                    fh.write(ch); have += len(ch); tprog = time.time(); backoff = 15
    except Exception as e:
        log(f"download {type(e).__name__}"); time.sleep(backoff); backoff = min(backoff * 2, 300)
    have = os.path.getsize(zp) if os.path.exists(zp) else 0
log(f"download ok {have/1e6:.0f} MB, {(time.time()-T0)/60:.1f} min")
shutil.rmtree(work, ignore_errors=True); os.makedirs(work)
with zipfile.ZipFile(zp) as z: z.extractall(work)
safe = glob.glob(os.path.join(work, "*.SAFE"))[0]
import acolite as ac
shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
t1 = time.time()
ac.acolite.acolite_run(settings={"inputfile": safe, "output": out, "limit": box, "l2w_parameters": ["Rrs_*"], "s2_target_res": res, "verbosity": 2, "l1r_delete_netcdf": True})
log(f"acolite {(time.time()-t1)/60:.1f} min")
f2r = glob.glob(out + "/*_L2R.nc")[0]
r = nc.Dataset(f2r)
def nn(prefix, wl, tol=8):
    best = None
    for v in r.variables:
        if v.startswith(prefix + "_") and v[len(prefix) + 1:].isdigit():
            w = int(v[len(prefix) + 1:])
            if best is None or abs(w - wl) < abs(best[0] - wl): best = (w, v)
    return best[1] if best and abs(best[0] - wl) <= tol else None
arr = {}
for b, wl in zip(["B1", "B2", "B3", "B4", "B5", "B6"], [443, 492, 560, 665, 704, 740]):
    a = np.array(r[nn("rhos", wl)][:], dtype="float32"); a[(a > 1e30) | (a < -1e30)] = np.nan; arr[f"rhos_{b}"] = a
a = np.array(r[nn("rhos", 1610)][:], dtype="float32"); a[(a > 1e30) | (a < -1e30)] = np.nan; arr["rhos_1610"] = a
arr["lat"] = np.array(r["lat"][:], dtype="float32"); arr["lon"] = np.array(r["lon"][:], dtype="float32")
meta = {k: (float(r.getncattr(k)) if k in ("sza", "vza", "raa", "ac_aot_550_mean") and k in r.ncattrs() else None) for k in ("sza", "vza", "raa", "ac_aot_550_mean")}
meta.update(isodate=r.getncattr("isodate"), sensor=r.getncattr("sensor"), mgrs_tile=getattr(r, "mgrs_tile", ""), shape=list(arr["lat"].shape), limit_SWNE=box, s2_target_res=res, zip_mb=have / 1e6)
r.close()
np.savez_compressed(os.path.join(FD, f"{sc.replace(':','')}_rhos.npz"), **arr)
json.dump(meta, open(os.path.join(FD, f"{sc.replace(':','')}_acolite_meta.json"), "w"), indent=1)
shutil.rmtree(work, ignore_errors=True); shutil.rmtree(out, ignore_errors=True)
try: os.remove(zp)
except OSError: pass
log(f"DONE total {(time.time()-T0)/60:.1f} min; shape {meta['shape']}")
