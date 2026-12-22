"""Resumable full-band ACOLITE DSF match-up pipeline (download L1C -> ACOLITE -> extract -> delete).
usage: py -3.14 scripts/fullband/run_pipeline.py [--limit-scenes N] [--only scene_id ...]
Stop gracefully: create results/fullband/STOP (finishes the scene in progress)."""
import os, sys, time, threading, queue, subprocess, shutil, zipfile, glob, argparse, requests, keyring
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import *
os.makedirs(os.path.join(RES, "logs"), exist_ok=True); os.makedirs(ZIPDIR, exist_ok=True); os.makedirs(TMP, exist_ok=True)
ap = argparse.ArgumentParser(); ap.add_argument("--limit-scenes", type=int, default=0); ap.add_argument("--only", nargs="*", default=[])
ap.add_argument("--pixels", default=PIXELS); args = ap.parse_args()
PX = args.pixels
lock = threading.Lock()
TOKEN_URL = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
NET_FAIL_MAX_S = 30 * 60

def token():
    u = keyring.get_password('cdse', 'username'); p = keyring.get_password('cdse', u)
    r = requests.post(TOKEN_URL, data=dict(client_id="cdse-public", grant_type="password", username=u, password=p), timeout=60)
    r.raise_for_status(); return r.json()["access_token"]

def load_q(): return pd.read_csv(QUEUE, keep_default_na=False)
def set_status(scene, status, note=None, **kw):
    with lock:
        q = load_q(); m = q.scene == scene
        q.loc[m, "status"] = status
        if note is not None: q.loc[m, "note"] = str(note)[:200]
        for k, v in kw.items():
            if k not in q.columns: q[k] = ""
            q[k] = q[k].astype(object); q.loc[m, k] = v
        q.to_csv(QUEUE + ".tmp", index=False); os.replace(QUEUE + ".tmp", QUEUE)

def download(row):
    """returns (ok, zip_path, reason)"""
    dest = os.path.join(ZIPDIR, row.l1c_name + ".zip"); size = int(row.size_bytes)
    have = os.path.getsize(dest) if os.path.exists(dest) else 0
    if have > size: os.remove(dest); have = 0
    t_progress = time.time(); backoff = 15; auth_fail = 0
    while have < size:
        if os.path.exists(STOPFILE): return False, dest, "stopped"
        if time.time() - t_progress > NET_FAIL_MAX_S: return False, dest, "failed_network"
        try:
            h = {"Authorization": f"Bearer {token()}"}
            if have: h["Range"] = f"bytes={have}-"
            with requests.get(f"https://download.dataspace.copernicus.eu/odata/v1/Products({row.product_id})/$value",
                              headers=h, stream=True, timeout=(30, 120)) as r:
                if r.status_code in (401, 403):
                    auth_fail += 1
                    if auth_fail >= 3: return False, dest, f"failed_auth_http{r.status_code}"
                    time.sleep(10); continue
                if r.status_code not in (200, 206):
                    log(f"download {row.scene}: HTTP {r.status_code}, backoff {backoff}s"); time.sleep(backoff); backoff = min(backoff * 2, 300); continue
                if r.status_code == 200 and have: have = 0  # server ignored Range
                with open(dest, "ab" if have else "wb") as fh:
                    for ch in r.iter_content(1 << 20):
                        fh.write(ch); have += len(ch); t_progress = time.time(); backoff = 15
        except Exception as e:
            log(f"download {row.scene}: {type(e).__name__}, backoff {backoff}s"); time.sleep(backoff); backoff = min(backoff * 2, 300)
        have = os.path.getsize(dest) if os.path.exists(dest) else 0
    return True, dest, "ok"

pairs = pd.read_csv(PAIRS)
slots = threading.Semaphore(2)       # at most 2 L1C zips on disk (one processing, one downloading/waiting)
ready = queue.Queue()
stats = {"auth_fail_streak": 0}

def producer(scenes):
    for sc in scenes:
        if os.path.exists(STOPFILE): break
        slots.acquire()
        if os.path.exists(STOPFILE): slots.release(); break
        if not guard(): slots.release(); break
        row = load_q().set_index("scene", drop=False).loc[sc]
        set_status(sc, "downloading"); t0 = time.time()
        ok, zp, why = download(row)
        mb = (os.path.getsize(zp) / 1e6) if os.path.exists(zp) else 0
        if not ok:
            if why == "stopped": set_status(sc, "queued", "stopped during download"); slots.release(); break
            set_status(sc, why if why.startswith("failed_") else "failed_network", why)
            log(f"SCENE {sc} {why} after {(time.time()-t0)/60:.1f} min ({mb:.0f} MB); zip kept for resume on restart" if why == "failed_network" else f"SCENE {sc} {why}")
            if why.startswith("failed_auth"):
                stats["auth_fail_streak"] += 1
                if stats["auth_fail_streak"] >= 3: log("BLOCKED: CDSE returns 401/403 on 3 scenes in a row; stopping"); slots.release(); break
            slots.release(); continue
        stats["auth_fail_streak"] = 0
        ready.put((sc, row, zp, (time.time() - t0) / 60, mb))
    ready.put(None)

def process(sc, row, zp, dl_min, mb):
    t0 = time.time(); set_status(sc, "processing")
    work = os.path.join(TMP, sc.replace(":", "")); shutil.rmtree(work, ignore_errors=True); os.makedirs(work)
    try:
        with zipfile.ZipFile(zp) as z: z.extractall(work)
        safes = glob.glob(os.path.join(work, "*.SAFE"))
        if not safes: raise RuntimeError("no SAFE in zip")
        sub = pairs[pairs.scene_id == sc][["GLORIA_ID", "Latitude", "Longitude", "scene_id"]]
        scsv = os.path.join(work, "sites.csv"); sub.to_csv(scsv, index=False)
        rcsv = os.path.join(work, "result.csv"); outd = os.path.join(work, "out")
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        lg = os.path.join(RES, "logs", sc.replace(":", "") + ".log")
        with open(lg, "w", encoding="utf-8", errors="replace") as lf:
            p = subprocess.run([ACPY, os.path.join(os.path.dirname(__file__), "run_scene.py"), safes[0], outd, scsv, rcsv],
                               stdout=lf, stderr=subprocess.STDOUT, env=env, timeout=3 * 3600)
        if p.returncode != 0 or not os.path.exists(rcsv): raise RuntimeError(f"run_scene rc={p.returncode} (see {lg})")
        new = pd.read_csv(rcsv); new["l1c_name"] = row.l1c_name
        with lock:
            if os.path.exists(PX):
                old = pd.read_csv(PX); old = old[old.scene_id != sc]; new = pd.concat([old, new], ignore_index=True)
            new.to_csv(PX + ".tmp", index=False); os.replace(PX + ".tmp", PX)
        nok = int((pd.read_csv(rcsv).status == "ok").sum()); ac_min = (time.time() - t0) / 60
        set_status(sc, "done", f"rows ok {nok}/{len(sub)}; dl {dl_min:.1f} min, acolite {ac_min:.1f} min, {mb:.0f} MB")
        log(f"SCENE {sc} DONE: {nok}/{len(sub)} rows ok; download {dl_min:.1f} min ({mb:.0f} MB, {mb/60/max(dl_min,1e-6):.1f} MB/s), "
            f"acolite+extract {ac_min:.1f} min; total {dl_min+ac_min:.1f} min")
        if os.path.exists(lg) and nok == len(sub): os.remove(lg)
    except Exception as e:
        set_status(sc, "failed_acolite", f"{type(e).__name__}: {e}"); log(f"SCENE {sc} FAILED processing: {type(e).__name__}: {str(e)[:200]}")
    finally:
        shutil.rmtree(work, ignore_errors=True)
        try: os.remove(zp)
        except OSError: pass
        slots.release()

def main():
    log(f"pipeline start pid={os.getpid()} free disk {free_disk_gb():.1f} GB, free RAM {free_ram_gb():.1f} GB")
    if os.path.exists(STOPFILE): os.remove(STOPFILE)
    q = load_q()
    for st in ("downloading", "processing"):
        for sc in q[q.status == st].scene: set_status(sc, "queued", f"reset from {st} on restart")
    # failed_network scenes are retried on restart (zip resumes)
    for sc in load_q().query("status == 'failed_network'").scene: set_status(sc, "queued", "retry after failed_network")
    q = load_q(); todo = q[q.status == "queued"].scene.tolist()
    if args.only: todo = [s for s in args.only if s in set(q.scene)]
    if args.limit_scenes: todo = todo[:args.limit_scenes]
    log(f"{len(todo)} scenes to do, {int((q.status=='done').sum())} done already")
    th = threading.Thread(target=producer, args=(todo,), daemon=True); th.start()
    while True:
        it = ready.get()
        if it is None: break
        process(*it)
    th.join(); log("pipeline finished (queue exhausted or stopped)")

if __name__ == "__main__": main()
