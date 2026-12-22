"""E1 (EXPLORATORY, G2_DECISION s.5): attribution of the H14b gain. Zero refits; reads frozen per-sample rows.
Writes results/relaunch_r4a2/exploratory/E1_attribution_expl.csv and E1_check_expl.csv. Stops if H14/H14b do not reproduce the ledger."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
from src.relaunch.r4a2.analyze import load, assemble, Boot, diff

X = ROOT / "results" / "relaunch_r4a2" / "exploratory"; X.mkdir(parents=True, exist_ok=True)
led = pd.read_csv(ROOT / "results" / "relaunch_r4a2" / "ledger_core.csv").set_index("key")
LT = ("terc_true", 0)
C = [(("fstar", "B2"), ("f0", "B2")), (("fstar", "B1"), ("f0", "B1")), (("fstar", "B1"), ("fstar", "B2")),
     (("fstar", "TRC"), ("fstar", "B2")), (("fstar", "TRC"), ("f0", "B2")),
     (("fstar", "B2"), ("fstar", "B4_m10")), (("fstar", "B2"), ("fstar", "B4_m20")),
     (("fstar", "B2"), ("fstar", "TRC_m10")), (("fstar", "B2"), ("fstar", "B4all_m10")),
     (("fstar", "B2", LT), ("f0", "B2", LT))]
lab = lambda k: ".".join(str(x) if not isinstance(x, tuple) else f"{x[0]}={x[1]}" for x in k)
rows, chk, ok = [], [], True
TAGS = ["loose_random", "strict_random", "loose_region", "loose_contrib"]
for tag in TAGS:
    for t in ("Chla", "TSS"):
        D = load("acolite", tag, t)
        if D is None:
            print("no data", tag, t); continue
        bt = Boot(assemble(D))
        for a, b in C:
            for kind in ("iscore", "cov_wb", "width"):
                r = diff(bt, a, b, kind)
                rows.append(dict(tag=tag, target=t, a=lab(a), b=lab(b), metric=kind, est=r["est"], lo=r["lo"], hi=r["hi"], p_le0=r["p_le0"], n_reps=r["n_reps"]))
        if tag in ("loose_random", "strict_random"):
            arm = "acolite_" + tag.split("_")[0]
            for h, (a, b) in (("H14", C[3]), ("H14b", C[4])):
                r = [x for x in rows if x["tag"] == tag and x["target"] == t and x["a"] == lab(a) and x["b"] == lab(b) and x["metric"] == "iscore"][-1]
                L = led.loc[f"{arm}.{t}.hyp.{h}"]
                good = all(np.isclose(r[k], L[k2], rtol=0, atol=1e-9) for k, k2 in (("est", "est"), ("lo", "lo"), ("hi", "hi")))
                ok &= bool(good)
                chk.append(dict(tag=tag, target=t, hyp=h, est=r["est"], ledger_est=L["est"], lo=r["lo"], ledger_lo=L["lo"], hi=r["hi"], ledger_hi=L["hi"], match=good))
                print("CHECK", arm, t, h, "match" if good else "MISMATCH", flush=True)
        pd.DataFrame(rows).to_csv(X / "E1_attribution_expl.csv", index=False)
        pd.DataFrame(chk).to_csv(X / "E1_check_expl.csv", index=False)
print("E1 check", "PASS" if ok else "FAIL")
if not ok:
    sys.exit(2)
