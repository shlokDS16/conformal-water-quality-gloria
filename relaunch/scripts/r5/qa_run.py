"""QA driver: run c2rcc_scene.py on a scene dir, measure runtime and peak RAM of the process tree. usage: qa_run.py <scene_id> <extract_dir> <out_csv>"""
import sys, os, glob, time, subprocess, psutil, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r5common import *
sc, d, out = sys.argv[1:4]
safe = glob.glob(os.path.join(d, "*.SAFE"))[0]
p = pd.read_csv(PAIRS, usecols=["GLORIA_ID", "Latitude", "Longitude", "scene_id"]); sub = p[p.scene_id == sc]
work = os.path.join(d, "work"); os.makedirs(work, exist_ok=True); sub.to_csv(os.path.join(work, "sites.csv"), index=False)
t0 = time.time()
pr = subprocess.Popen([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "c2rcc_scene.py"), safe, work, os.path.join(work, "sites.csv"), out])
peak = 0; me = psutil.Process(pr.pid)
while pr.poll() is None:
    try: peak = max(peak, sum(x.memory_info().rss for x in [me] + me.children(recursive=True)))
    except Exception: pass
    time.sleep(1)
print(f"rc={pr.returncode} wall_s={time.time()-t0:.0f} peak_rss_gb={peak/1e9:.2f} sites={len(sub)}")
