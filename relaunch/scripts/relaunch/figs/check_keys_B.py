"""Assert every number printed in FIG-B figures equals its ledger key, to the printed precision.
Reads scripts/relaunch/figs/_printed/{F08..F14,S09}*.json written by style.save(). Unkeyed numbers are listed as 'needs ledger key'."""
import json, glob, os, sys
import pandas as pd
ROOT = r"C:\Users\Shlok\Downloads\Machine learning\Research paper"
L = pd.read_csv(os.path.join(ROOT, "results", "relaunch_r4a2", "ledger_core.csv")).set_index("key")
bad, n, unk = 0, 0, []
for f in sorted(glob.glob(os.path.join(ROOT, "scripts", "relaunch", "figs", "_printed", "*.json"))):
    nm = os.path.basename(f)
    if not (nm[:3] in ("F08", "F09", "F10", "F11", "F12", "F13", "F14", "S09")):
        continue
    ents = json.load(open(f))
    keys = set()
    for e in ents:
        if e.get("key") is None:
            w, pr = e.get("what", ""), str(e.get("printed"))
            import re
            m1 = re.match(r"n_wb (Chla|TSS) (.+?) \(per_region", w)
            if m1:
                k, nd = f"region.{m1.group(1)}.{m1.group(2)}.n_wb", 0
            elif w.startswith("median width factor f0"):
                k, nd = "scene_map.f0.width_factor_median", 1
            elif w.startswith("median width factor f_aug10"):
                k, nd = "scene_map.fstar.width_factor_median", 1
            elif w.startswith("water pixels"):
                k, nd = "scene_map.n_water_px", 0
            else:
                unk.append((nm, w, pr)); continue
            n += 1
            if f"{L.loc[k, 'est']:.{nd}f}" != pr:
                bad += 1; print("MISMATCH", nm, k, pr, "vs ledger", L.loc[k, "est"])
            continue
        v = L.loc[e["key"], e.get("col", "est")]
        want = f"{v:.{e['nd']}f}"
        n += 1
        keys.add((e["key"], e.get("col", "est")))
        if want != e["printed"]:
            bad += 1; print("MISMATCH", nm, e["key"], e.get("col"), e["printed"], "vs ledger", want)
    if nm.startswith("F13"):
        need = {f"expl.E4.{T}.{v}__minus__fstar.B2.iscore" for T in ("Chla", "TSS") for v in ("e4a_f0", "e4b", "satref", "idx")}
        have = {e["key"] for e in ents if e.get("key")}
        miss = need - have
        if miss:
            bad += 1; print("MISSING E4 keys in F13 registry:", sorted(miss))
    print(f"{nm}: {len(ents)} entries, {len(keys)} distinct keys")
print(f"checked {n} printed numbers, mismatches {bad}")
for u in unk: print("needs ledger key:", *u)
sys.exit(1 if bad else 0)
