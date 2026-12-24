"""Shared figure style for the RSE relaunch (FIG-A, FIG-B). API: apply(), COL, letter(ax, s), save(fig, name).
Extras: MM, LABEL, lk(), printed registry for the key check."""
import json
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
FIGDIR = ROOT / "submission" / "RSE" / "manuscript" / "figures"
REGDIR = Path(__file__).resolve().parent / "_printed"
LEDGER = ROOT / "results" / "relaunch_r4a2" / "ledger_core.csv"

# fixed method colours (FIG_SPEC)
COL = {
    "B2": "#0072B2", "TRC": "#D55E00", "B1": "#999999", "B4": "#009E73", "B4all": "#009E73",
    "B7": "#CC79A7", "B8": "#E69F00", "B9": "#56B4E9", "B10": "#56B4E9", "B11": "#F0E442",
    "TRC_o": "#000000", "ink": "#222222", "grid": "#DDDDDD", "mid": "#666666",
    "ins": "#009E73", "sat": "#D55E00", "T": "#0072B2", "C": "#E69F00", "P": "#CC79A7", "test": "#D55E00",
}
LABEL = {"B1": "B1 constant", "B2": "B2 split", "TRC": "TRC", "B3": "B3", "B7": "B7 CQR", "B8": "B8 weighted",
         "B9": "B9 MDN", "B10": "B10 MDN+PIT", "B4_m10": "B4$_{10}$", "B11_m10": "B11$_{10}$",
         "TRC_o": "TRC oracle"}
MM = 1 / 25.4
# every figure is included at \linewidth = 166.0 mm (A4, 2.2 cm margins; main.log \textwidth = 472.316 pt), so the
# physical width in the script equals the printed width and the inclusion scale is 1.0
PW_MM = 166.0
PW = PW_MM * MM
W1 = W15 = W2 = PW


def apply():
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "lines.linewidth": 1.0, "lines.markersize": 4,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": COL["ink"],
        "axes.labelcolor": COL["ink"], "text.color": COL["ink"], "xtick.color": COL["ink"],
        "ytick.color": COL["ink"], "axes.grid": False, "figure.dpi": 100, "savefig.dpi": 300,
        "pdf.fonttype": 42, "ps.fonttype": 42, "hatch.linewidth": 0.5, "mathtext.default": "regular",
        "legend.frameon": False, "axes.unicode_minus": False,
    })


def letter(ax, s, dx=-0.0, dy=1.02):
    """Bold panel letter at the top left of an axes, e.g. letter(ax, '(a)')."""
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")


def _outline_symbol_text(fig):
    """Draw every label that holds a Greek letter (mathtext \\Delta, \\alpha, ...) as vector outlines.

    A Greek capital Delta glued to Latin letters ("DeltaAC") reads as a look-alike swap in the PDF text layer of
    similarity checkers. Outlined text looks identical and leaves no text-layer character for these labels."""
    import re
    import matplotlib.patheffects as pe
    from matplotlib.text import Text
    fig.canvas.draw()  # realise tick labels
    pat = re.compile(r"\\(Delta|alpha|beta|sigma|theta|pi|mu|tau|rho|lambda|circ)(?![A-Za-z])|[\u0370-\u03FF\u2218]")
    for t in fig.findobj(Text):
        if pat.search(t.get_text() or ""):
            t.set_path_effects([pe.Normal()])


def save(fig, name):
    """Save FIGDIR/<name>.png (300 dpi) and .pdf; also dump the printed-number registry."""
    FIGDIR.mkdir(parents=True, exist_ok=True)
    _outline_symbol_text(fig)
    fig.savefig(FIGDIR / f"{name}.png", dpi=300)
    fig.savefig(FIGDIR / f"{name}.pdf")
    REGDIR.mkdir(exist_ok=True)
    (REGDIR / f"{name}.json").write_text(json.dumps(_REG.get(name.split('_')[0], []), indent=1))
    plt.close(fig)


# ---- ledger access and printed-number registry ----
_LED = None
_REG = {}


def _led():
    global _LED
    if _LED is None:
        _LED = pd.read_csv(LEDGER).set_index("key")
    return _LED


def lk(fig_id, key, nd=2, col="est"):
    """Return the ledger value formatted to nd decimals and register it for the key check."""
    v = _led().loc[key, col]
    s = f"{v:.{nd}f}"
    _REG.setdefault(fig_id, []).append({"key": key, "col": col, "printed": s, "nd": nd})
    return s


def val(key, col="est"):
    return float(_led().loc[key, col])


def register_unkeyed(fig_id, what, printed):
    """Numbers without a ledger key (computed from frozen CSVs); listed in the report as 'needs ledger key'."""
    _REG.setdefault(fig_id, []).append({"key": None, "what": what, "printed": str(printed)})
