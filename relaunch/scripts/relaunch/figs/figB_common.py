"""Shared helpers for FIG-B figures (F8-F14, S9). Reads frozen CSVs only. Never writes into result folders."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = r"C:\Users\Shlok\Downloads\Machine learning\Research paper"
R = os.path.join(ROOT, "results", "relaunch_r4a2")
A = os.path.join(R, "acolite", "analysis")
Q = os.path.join(R, "aquacorr_acolite", "analysis", "aquacorr")
D = os.path.join(R, "dev_sen2cor_v0", "analysis")
X = os.path.join(R, "exploratory")
FD = os.path.join(R, "figdata")
FIGDIR = os.path.join(ROOT, "submission", "RSE", "manuscript", "figures")
CAPT = os.path.join(FIGDIR, "captions.md")
REG = os.path.join(ROOT, "scripts", "relaunch", "figs", "_printed_B.json")
os.makedirs(FIGDIR, exist_ok=True)

MC = {"B2": "#0072B2", "TRC": "#D55E00", "B1": "#999999", "B4": "#009E73", "B7": "#CC79A7",
      "B8": "#E69F00", "B9": "#56B4E9", "B10": "#56B4E9", "B11": "#F0E442", "TRCo": "#000000"}
mm = 1 / 25.4
W1 = W15 = W2 = 166.0 * mm  # printed width (linewidth of the manuscript text block), scale 1.0

_LED = None
def ledger():
    global _LED
    if _LED is None:
        _LED = pd.read_csv(os.path.join(R, "ledger_core.csv")).set_index("key")
    return _LED

import style as S
from style import apply, letter, save, lk, val, COL, LABEL, register_unkeyed, MM
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def caption(num, text):
    """Replace the block '## <num>' in captions.md if present, else append (other agents' blocks untouched)."""
    import re
    head = "## " + num
    old = open(CAPT, encoding="utf-8").read() if os.path.exists(CAPT) else ""
    pat = re.compile(r"(?ms)^" + re.escape(head) + r"[ \t]*\n.*?(?=^## |\Z)")
    block = head + "\n" + text.strip() + "\n\n"
    if pat.search(old):
        old = pat.sub(lambda m: block, old, count=1)
    else:
        old = old.rstrip("\n") + ("\n\n" if old.strip() else "") + block
    open(CAPT, "w", encoding="utf-8", newline="").write(old)

def rd(path):
    return pd.read_csv(path)

def hyp(tag, T, root=A):
    return rd(os.path.join(root, tag, f"hypotheses_{T}.csv")).set_index("hyp")
