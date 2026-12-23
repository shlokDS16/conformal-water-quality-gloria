"""R5 controller: for each product in results/fullband/r5_queue.csv: download (resumable, backoff) -> unzip -> ACOLITE (run_scene.py, only if need_acolite)
-> C2RCC (c2rcc_scene.py, all) -> mark done -> delete zip/SAFE/outputs. At most 2 products on disk, RAM/disk guard, STOP_R5 file, <=3 tries per scene.
usage: py -3.14 scripts/r5/run_pipeline_r5.py [--only scene_id ...] [--limit-scenes N]
Stop gracefully: create results/fullband/STOP_R5. Never reads in situ or label columns (pair table: GLORIA_ID, Latitude, Longitude, scene_id only)."""
import os, sys, time, threading, queue, subprocess, shutil, zipfile, glob, argparse
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r5common as C
from r5common import r5log, R5Q, R5STOP, RES, TMP, ACPY, PAIRS, PIXELS, C2PIX, QUEUE
import c2rcc_scene
ap = argparse.ArgumentParser(); ap.add_argument("--limit-scenes", type=int, default=0); ap.add_argument("--only", nargs="*", default=[]); args = ap.parse_args()
C.NET_FAIL_MAX_S = 60 * 60          # one download attempt tolerates a 60 min network outage before the scene is re-queued
MAX_TRIES = 3
lock = threading.Lock()
os.makedirs(os.path.join(RES, "logs"), exist_ok=True); os.makedirs(TMP, exist_ok=True)

def load_q(): return pd.read_csv(R5Q, keep_default_na=False)
def set_q(scene, **kw):
    with lock:
        q = load_q(); m = q.scene == scene
        for k, v in kw.items():
            q[k] = q[k].astype(object); q.loc[m, k] = v
        q.to_csv(R5Q + ".tmp", index=False); C.replace_retry(R5Q + ".tmp", R5Q)
def set_old_done(scene, note):
    with lock:   # keep the old scene_queue.csv consistent for ACOLITE-processed pass-3 scenes
        q = pd.read_csv(QUEUE, keep_default_na=False); m = q.scene == scene
        q.loc[m, "status"] = "done"; q["note"] = q["note"].astype(object); q.loc[m, "note"] = note[:200]
        q.to_csv(QUEUE + ".tmp", index=False); C.replace_retry(QUEUE + ".tmp", QUEUE)
def merge_csv(path, new, sc):
    with lock:
        if os.path.exists(path):
            old = pd.read_csv(path); old = old[old.scene_id != sc]; new = pd.concat([old, new], ignore_index=True)
        new.to_csv(path + ".tmp", index=False); C.replace_retry(path + ".tmp", path)

pairs = pd.read_csv(PAIRS, usecols=["GLORIA_ID", "Latitude", "Longitude", "scene_id"])
slots = threading.Semaphore(2)       # at most 2 products on disk (one processing, one downloading or waiting)
ready = queue.Queue()

def producer(scenes):
    for sc in scenes:
        if os.path.exists(R5STOP): break
        slots.acquire()
        if os.path.exists(R5STOP) or not C.guard_r5(): slots.release(); break
        row = load_q().set_index("scene", drop=False).loc[sc]
        set_q(sc, status="downloading"); t0 = time.time()
        ok, zp, why = C.download(row.product_id, row.l1c_name, row.size_bytes, sc)
        mb = os.path.getsize(zp) / 1e6 if os.path.exists(zp) else 0
        if not ok:
            if why == "stopped": set_q(sc, status="fresh", note="stopped during download"); slots.release(); break
            tries = int(row.tries) + 1
            set_q(sc, status="fresh" if tries < MAX_TRIES else why, tries=tries, note=why)
            r5log(f"SCENE {sc} {why} (try {tries}/{MAX_TRIES}); zip kept for resume")
            slots.release()
            if why == "failed_network": time.sleep(300)   # pause before the next scene after an outage
            continue
        ready.put((sc, row, zp, (time.time() - t0) / 60, mb))
    ready.put(None)

def process(sc, row, zp, dl_min, mb):
    t0 = time.time(); set_q(sc, status="processing")
    work = os.path.join(TMP, "r5_" + sc.replace(":", "")); shutil.rmtree(work, ignore_errors=True); os.makedirs(work)
    note = ""
    try:
        with zipfile.ZipFile(zp) as z: z.extractall(work)
        safes = glob.glob(os.path.join(work, "*.SAFE"))
        if not safes: raise RuntimeError("no SAFE in zip")
        sub = pairs[pairs.scene_id == sc][["GLORIA_ID", "Latitude", "Longitude", "scene_id"]]
        scsv = os.path.join(work, "sites.csv"); sub.to_csv(scsv, index=False)
        if not C.guard_r5(): raise RuntimeError("stopped by guard")
        if str(row.acolite_done) != "True":
            rcsv = os.path.join(work, "result.csv"); lg = os.path.join(RES, "logs", "r5_" + sc.replace(":", "") + ".log")
            with open(lg, "w", encoding="utf-8", errors="replace") as lf:
                p = subprocess.run([ACPY, os.path.join(C.ROOT, "scripts", "fullband", "run_scene.py"), safes[0], os.path.join(work, "out"), scsv, rcsv],
                                   stdout=lf, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONIOENCODING="utf-8"), timeout=3 * 3600)
            if p.returncode != 0 or not os.path.exists(rcsv): raise RuntimeError(f"ACOLITE run_scene rc={p.returncode} (see {lg})")
            new = pd.read_csv(rcsv); new["l1c_name"] = row.l1c_name; merge_csv(PIXELS, new, sc)
            nok = int((new.status == "ok").sum()); set_q(sc, acolite_done=True); set_old_done(sc, f"R5 pass-3 ACOLITE rows ok {nok}/{len(sub)}")
            note += f"acolite ok {nok}/{len(sub)} {(time.time()-t0)/60:.1f} min; "; r5log(f"SCENE {sc} ACOLITE rows ok {nok}/{len(sub)}")
            shutil.rmtree(os.path.join(work, "out"), ignore_errors=True)
        t1 = time.time()
        if not C.guard_r5(): raise RuntimeError("stopped by guard")
        st, df, info = c2rcc_scene.run_c2rcc(safes[0], sub, os.path.join(work, "c2"))
        if st != "ok": raise RuntimeError("C2RCC " + st[:150])
        df["l1c_name"] = row.l1c_name; merge_csv(C2PIX, df, sc)
        nok = int((df.status == "ok").sum()); set_q(sc, c2rcc_done=True)
        note += f"c2rcc ok {nok}/{len(sub)} gpt {info['gpt_s']:.0f}s total {(time.time()-t1)/60:.1f} min; dl {dl_min:.1f} min {mb:.0f} MB"
        set_q(sc, status="done", note=note)
        r5log(f"SCENE {sc} DONE: {note}")
    except Exception as e:
        tries = int(row.tries) + 1
        set_q(sc, status="fresh" if tries < MAX_TRIES else "failed", tries=tries, note=f"{type(e).__name__}: {str(e)[:150]}")
        r5log(f"SCENE {sc} FAILED (try {tries}/{MAX_TRIES}): {type(e).__name__}: {str(e)[:200]}")
    finally:
        shutil.rmtree(work, ignore_errors=True)
        try: os.remove(zp)
        except OSError: pass
        slots.release()

def main():
    r5log(f"R5 pipeline start pid={os.getpid()} free disk {C.free_disk_gb():.1f} GB, free RAM {C.free_ram_gb():.1f} GB")
    if os.path.exists(R5STOP): os.remove(R5STOP)
    q = load_q()
    for st in ("downloading", "processing"):
        for sc in q[q.status == st].scene: set_q(sc, status="fresh", note=f"reset from {st} on restart")
    rounds = 0
    while rounds < MAX_TRIES + 1 and not os.path.exists(R5STOP):
        q = load_q(); todo = q[(q.status == "fresh") & (q.tries.astype(int) < MAX_TRIES)].scene.tolist()
        if args.only: todo = [s for s in todo if s in args.only]
        if args.limit_scenes: todo = todo[:args.limit_scenes]
        if not todo: break
        r5log(f"round {rounds}: {len(todo)} scenes to do, {int((q.status=='done').sum())} done")
        th = threading.Thread(target=producer, args=(todo,), daemon=True); th.start()
        while True:
            it = ready.get()
            if it is None: break
            process(*it)
        th.join(); rounds += 1
        if args.limit_scenes: break
    q = load_q(); r5log("R5 pipeline finished: " + str(q.status.value_counts().to_dict()))

if __name__ == "__main__": main()
