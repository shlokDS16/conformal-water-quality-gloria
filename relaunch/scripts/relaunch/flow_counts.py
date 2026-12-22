"""F2 / T1 data: match-up flow from queued scenes to analysed pairs. Counts only. Run from the project root:
py -3.14 scripts/relaunch/flow_counts.py   ->  results/relaunch_r4a2/figdata/flow_counts.csv
Rules follow scripts/fullband/orchestrate_a2.py (loose-valid count) and src/relaunch/r4a2/run.py (protocol_mask, positivity)."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
FB = ROOT / "results" / "fullband"
OUT = ROOT / "results" / "relaunch_r4a2" / "figdata"
OUT.mkdir(parents=True, exist_ok=True)

q = pd.read_csv(FB / "scene_queue.csv")
px = pd.read_csv(FB / "fullband_pixels.csv")
ai = pd.read_csv(FB / "acolite_input.csv")
pt = pd.read_csv(ROOT / "results" / "relaunch_pilot_v0" / "pair_table_v0.csv",
                 usecols=["GLORIA_ID", "scene_id", "wb_group", "log10_Chla", "log10_TSS"])

rows = []


def add(step, rule, n_scenes=None, n_rows=None, n_wb=None, excl=None, reason=""):
    rows.append(dict(step=step, rule=rule, scenes=n_scenes, rows=n_rows, water_bodies=n_wb,
                     excluded_vs_previous=excl, exclusion_reason=reason))


q12 = q[q["pass"].isin([1, 2])]
add("S0", "scenes in the full queue (all passes)", len(q), int(q["n_pairs"].sum()), None, None, "212 scene ids of the pair table")
add("S1", "queued for ACOLITE: product found on CDSE (all passes)", int((q["status"] != "not_found").sum()), None, None,
    int((q["status"] == "not_found").sum()), "1 scene excluded (unit: scenes) (17TLG_2015-08-24) has no CDSE L1C product under the 2015 naming")
add("S2", "confirmatory scenes: queue passes 1+2 (greedy cover of labelled water bodies)", len(q12), int(q12["n_pairs"].sum()),
    None, len(q) - 1 - len(q12), "unit: scenes; pass 3 (127 queued + 6 done) deferred by lead decision; not in the confirmatory set")
add("S3", "passes 1+2 attempted", int((~q12["status"].isin({"queued", "downloading", "processing"})).sum()), None, None, 0, "all attempted")
add("S4", "passes 1+2 done (ACOLITE run and extraction ok)", int((q12["status"] == "done").sum()), None, None,
    int((q12["status"] != "done").sum()), "failed scenes: none")

done = set(q12.loc[q12["status"] == "done", "scene"])
pxd = px[px["scene_id"].isin(done)].drop_duplicates("GLORIA_ID", keep="last")
add("P0", "pair rows extracted (acolite_input.csv, one row per GLORIA_ID, scenes of passes 1+2)", pxd["scene_id"].nunique(), len(ai),
    None, int(q12["n_pairs"].sum()) - len(ai), "rows queued minus rows extracted (0 means every queued pair was extracted)")
m = ai.merge(pt[["GLORIA_ID", "wb_group", "log10_Chla", "log10_TSS"]], on="GLORIA_ID", how="left")
assert m["wb_group"].notna().all()


def step(step_id, rule, d, prev, reason):
    add(step_id, rule, d["scene_id"].nunique(), len(d), d["wb_group"].nunique(), prev - len(d), reason)
    return len(d)


n = len(m)
v5 = m[m["n_valid"] >= 5]
n = step("P1", "n_valid >= 5 of 9 water pixels", v5, n, "fewer than 5 of the 3x3 pixels are water (rhos_1610 <= 0.0215) or the window is outside the subscene")
l24 = v5[v5["lag_h"] <= 24]
n = step("P2", "and time lag <= 24 h", l24, n, "satellite overpass more than 24 h from the in situ sample")
loose = l24
add("P3", "loose-valid (n_valid >= 5 and lag <= 24 h), before the positivity rule", loose["scene_id"].nunique(), len(loose),
    loose["wb_group"].nunique(), 0, "equal to P2 by definition")
strict = loose[(loose["lag_h"] <= 3) & (loose["n_valid"] == 9)]
add("P4", "strict-valid (lag <= 3 h and 9/9 valid pixels; CV(B3) not available, deviation D-A1)", strict["scene_id"].nunique(), len(strict),
    strict["wb_group"].nunique(), len(loose) - len(strict), "lag between 3 and 24 h, or fewer than 9 valid pixels")

# positivity rule of load_pairs: every in situ and satellite band > 0 (ln needed)
from src.relaunch.r4a2.run import load_pairs, protocol_mask  # read-only import of the frozen module
d = load_pairs("acolite", str(FB / "acolite_input.csv"))
add("A0", "rows entering the analysis table (load_pairs: all 12 in situ and satellite bands > 0)", d["scene"].nunique(), len(d),
    d["wb"].nunique(), len(ai) - len(d), f"non-positive band or missing satellite value ({d.attrs['n_dropped_nonpositive']} rows dropped; NaN satellite rows from n_valid=0 windows included)")
for prot, tag in (("loose", "A1"), ("strict", "A2")):
    pm = d[protocol_mask(d, prot, "acolite")]
    add(tag, f"{prot} protocol rows after the positivity rule", pm["scene"].nunique(), len(pm), pm["wb"].nunique(),
        len(loose if prot == "loose" else strict) - len(pm), "non-positive band after the protocol filter")
    for tgt in ("Chla", "TSS"):
        lab = pm[pm[f"y_{tgt}"].notna()]
        add(f"{tag}-{tgt}", f"{prot}: rows with a {tgt} label (primary mask)", lab["scene"].nunique(), len(lab), lab["wb"].nunique(),
            len(pm) - len(lab), f"no {tgt} value in GLORIA for that sample")

# orchestrator-style counts (pair-table labels, before the positivity rule): must match the orchestrator log
for tgt, tag in (("Chla", "L-Chla"), ("TSS", "L-TSS")):
    lab = loose[loose[f"log10_{tgt}"].notna()]
    add(tag, f"loose-valid rows with a {tgt} label (orchestrator rule, before positivity)", lab["scene_id"].nunique(), len(lab),
        lab["wb_group"].nunique(), len(loose) - len(lab), f"no {tgt} value")

out = pd.DataFrame(rows)
out.to_csv(OUT / "flow_counts.csv", index=False)
pd.set_option("display.width", 250, "display.max_colwidth", 60)
print(out.drop(columns="exclusion_reason").to_string())
print("orchestrator log targets: rows 332, loose-valid 286, Chla WB 63, TSS WB 78")
