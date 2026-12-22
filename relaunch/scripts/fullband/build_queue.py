"""Map the GLORIA scene_ids (tile_acqtime) to L1C products on CDSE; order by G1 water-body coverage; write results/fullband/scene_queue.csv
pass 1 = greedy cover of Chla-labelled water bodies (strict samples), pass 2 = TSS-labelled, pass 3 = rest by n_pairs.
Only counts / identifiers are used from the pair table (no comparison with in situ values)."""
import os, sys, re, time, requests, pandas as pd
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(__file__))
from common import *
d = pd.read_csv(PAIRS)
d["strict"] = d["strict"].astype(bool)
g = d.groupby("scene_id").agg(tile=("scene", "first"), acq=("acq", "first"), platform=("platform", "first"),
        n_pairs=("GLORIA_ID", "size"), n_strict=("strict", "sum"), n_wb=("wb_group", "nunique")).reset_index()
URL = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"

def look(s):
    t = pd.Timestamp(s.acq); day0 = t.floor("D"); day1 = day0 + pd.Timedelta(days=1)
    sat = "S2A" if s.platform.endswith("2A") else "S2B" if s.platform.endswith("2B") else "S2"
    f = (f"startswith(Name,'{sat}_MSIL1C') and contains(Name,'_T{s.tile}_') and "
         f"ContentDate/Start ge {day0:%Y-%m-%dT%H:%M:%S}.000Z and ContentDate/Start lt {day1:%Y-%m-%dT%H:%M:%S}.000Z")
    v = []
    for k in range(5):
        try:
            r = requests.get(URL, params={"$filter": f, "$top": 20}, timeout=90); r.raise_for_status(); v = r.json().get("value", []); break
        except Exception:
            time.sleep(5 * (k + 1))
    cand = []
    for x in v:
        cs = pd.Timestamp(x["ContentDate"]["Start"]).tz_localize(None)
        m = re.search(r"_N(\d{4})_", x["Name"]); nb = int(m.group(1)) if m else 0
        cand.append((abs((cs - t).total_seconds()), -nb, x["Name"], x["Id"], x.get("ContentLength"), x.get("Online")))
    cand.sort(key=lambda c: (round(c[0] / 120), c[1], c[0]))  # same datatake first, then newest baseline
    base = dict(scene=s.scene_id, n_pairs=s.n_pairs, n_strict=s.n_strict, n_wb=s.n_wb)
    if cand:
        c = cand[0]
        return dict(base, l1c_name=c[2].replace(".SAFE", ""), product_id=c[3], size_bytes=c[4], online=c[5], dt_s=round(c[0]),
                    n_cand=len(cand), status="queued" if c[5] else "offline")
    return dict(base, l1c_name="", product_id="", size_bytes=0, online=False, dt_s=-1, n_cand=0, status="not_found")

with ThreadPoolExecutor(8) as ex: rows = list(ex.map(look, [s for _, s in g.iterrows()]))
q = pd.DataFrame(rows)
ok_scenes = set(q.scene[q.status != "not_found"])

def greedy(label, covered, taken):
    sub = d[d.strict & d[label].notna()]
    wbs = {sc: set(x.wb_group) for sc, x in sub.groupby("scene_id")}
    nst = sub.groupby("scene_id").size().to_dict()
    avail = ok_scenes - set(taken); chosen = []
    while True:
        best = max(((len(wbs.get(sc, set()) - covered), nst.get(sc, 0), sc) for sc in avail), default=None)
        if best is None or best[0] == 0: break
        chosen.append(best[2]); covered |= wbs[best[2]]; avail.discard(best[2]); taken.append(best[2])
    return chosen, covered

taken = []
p1, cov_c = greedy("log10_Chla", set(), taken)
sub_t = d[d.strict & d["log10_TSS"].notna()]
cov_t = set()
for sc in p1: cov_t |= set(sub_t[sub_t.scene_id == sc].wb_group)
p2, cov_t = greedy("log10_TSS", cov_t, taken)
rest = q[~q.scene.isin(taken)].sort_values(["n_pairs", "n_strict"], ascending=False).scene.tolist()
order = {sc: (1 if sc in p1 else 2 if sc in p2 else 3, i) for i, sc in enumerate(p1 + p2 + rest)}
q["pass"] = q.scene.map(lambda x: order[x][0]); q["_o"] = q.scene.map(lambda x: order[x][1])
q = q.sort_values("_o").drop(columns="_o").reset_index(drop=True)
q["note"] = ""
q = q[["scene", "l1c_name", "n_pairs", "n_strict", "n_wb", "status", "pass", "product_id", "size_bytes", "online", "dt_s", "n_cand", "note"]]
# keep done scenes done if a previous queue exists
if os.path.exists(QUEUE):
    old = pd.read_csv(QUEUE, keep_default_na=False)
    dn = set(old[old.status == "done"].scene); q.loc[q.scene.isin(dn), "status"] = "done"
q.to_csv(QUEUE, index=False)
print(q.status.value_counts().to_dict()); print("pass counts", q["pass"].value_counts().to_dict(),
      "| Chla wbs covered", len(cov_c), "| TSS wbs covered (incl. pass 1)", len(cov_t))
print("total GB", round(q.size_bytes.astype(float).sum() / 1e9, 1)); print("dt_s", q.dt_s.describe().round(0).to_dict())
print(q.head(6).drop(columns=["product_id"]).to_string())
