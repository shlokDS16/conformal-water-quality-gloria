"""Key check for FIG-A (F1-F7): every number printed in a figure equals its ledger key (to the printed precision).
Run after the fig_*.py scripts. Registry: scripts/relaunch/figs/_printed/F0N_*.json (written by style.save)."""
import json, sys
from pathlib import Path
import pandas as pd
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import style as S
led = pd.read_csv(S.LEDGER).set_index("key")
flow = pd.read_csv(S.ROOT / "results/relaunch_r4a2/figdata/flow_counts.csv").set_index("step")
sc = pd.read_csv(S.ROOT / "results/relaunch_r4a2/figdata/site_coords.csv")
fails, nkey, nunk = [], 0, 0
for f in sorted((HERE / "_printed").glob("F0[1-7]_*.json")):
    for e in json.loads(f.read_text()):
        if e.get("key"):
            nkey += 1
            v = led.loc[e["key"], e["col"]]
            if f"{v:.{e['nd']}f}" != e["printed"]:
                fails.append((f.name, e["key"], e["printed"], v))
        else:
            nunk += 1
            w, pr = e["what"], e["printed"]
            if w.startswith("flow_counts"):
                step, col = w.split()[1].split(".")
                if int(flow.loc[step, col]) != int(pr): fails.append((f.name, w, pr, flow.loc[step, col]))
            elif w.startswith("loose rows after positivity"):
                if int(flow.loc["A1", "rows"]) != int(pr): fails.append((f.name, w, pr, None))
            elif w.startswith("A4 n"):
                st = "A1-Chla" if "Chla" in w else "A1-TSS"
                if int(flow.loc[st, "rows"]) != int(pr): fails.append((f.name, w, pr, flow.loc[st, "rows"]))
            elif w.startswith("F1") or "confirmatory pair WB" in w:
                tgt = w.split()[0]
                a, b = pr.split(" / ")
                nl = sc[sc.role == "confirmatory pair"][f"n_loose_{tgt.lower()}"]
                n_aq = ((sc.role == "AquaCorr cluster") & (sc.target_availability == tgt)).sum()
                if int((nl > 0).sum()) != int(a) or int(n_aq) != int(b): fails.append((f.name, w, pr, (int((nl > 0).sum()), int(n_aq))))
            elif w.startswith("Spearman r_B"):
                i, j = w.split()[1][3:], w.split()[3][3:]
                v = led.loc[f"resid_corr.B{i}.B{j}", "est"]
                if f"{v:.2f}" != pr: fails.append((f.name, w, pr, v))
            if w.startswith("loose rows after positivity") and int(led.loc["resid_corr.n_rows", "est"]) != int(pr): fails.append((f.name, w, pr, "resid_corr.n_rows"))
            if w.startswith("A4 n") and int(led.loc[f"a4.{'Chla' if 'Chla' in w else 'TSS'}.norm_r.partial_spearman", "n_reps"]) != int(pr): fails.append((f.name, w, pr, "a4 n_reps"))
            if w.startswith("flow_counts"):
                s_, c_ = w.split()[1].split(".")
                if int(led.loc[f"flow.{s_}.{c_}", "est"]) != int(pr): fails.append((f.name, w, pr, "ledger flow key"))
print(f"keyed numbers checked: {nkey}; unkeyed (checked against source CSV where possible): {nunk}")
if fails:
    print("FAIL"); [print(" ", x) for x in fails]; sys.exit(1)
print("PASS")
