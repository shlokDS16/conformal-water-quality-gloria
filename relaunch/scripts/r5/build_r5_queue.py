"""Build results/fullband/r5_queue.csv from scene_queue.csv (all scenes with a product, i.e. status != not_found)."""
import sys, os, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r5common import QUEUE, R5Q
q = pd.read_csv(QUEUE, keep_default_na=False)
q = q[q.status != "not_found"].copy()
q["need_acolite"] = (q["pass"] == 3) & (q.status != "done")
q["acolite_done"] = ~q.need_acolite
q["c2rcc_done"] = False
q["status"] = "fresh"; q["tries"] = 0; q["note"] = ""
q = q[["scene", "l1c_name", "product_id", "size_bytes", "n_pairs", "pass", "need_acolite", "acolite_done", "c2rcc_done", "status", "tries", "note"]]
if os.path.exists(R5Q): raise SystemExit("r5_queue.csv exists; not overwritten")
q.to_csv(R5Q, index=False); print(len(q), "scenes;", int(q.need_acolite.sum()), "need ACOLITE")
