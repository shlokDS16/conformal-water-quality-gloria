"""F7 coverage and width of every method on f0 (open markers) and f* (filled), loose protocol, ACOLITE.
Data: results/relaunch_r4a2/acolite/analysis/loose_random/summary_{Chla,TSS}.csv (cov_wb, cov_wb_lo/hi, width_lo/hi, width_factor; 60 Chla and 76 TSS water bodies).
Printed numbers: ledger keys acolite_loose.<T>.<base>.{B2,TRC}.cov_wb."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import style as S
from style import COL
S.apply()
A = S.ROOT / "results/relaunch_r4a2/acolite/analysis/loose_random"
INK = COL["ink"]
# (method, label, colour, ls)
M = [("B1", "B1 constant width", COL["B1"], "-"), ("B2", "B2 split", COL["B2"], "-"), ("B3", "B3 Mondrian", "#555555", "-"),
     ("B8", "B8 weighted", COL["B8"], "-"), ("TRC", "TRC", COL["TRC"], "-"), ("TRC_o", "TRC oracle", "#000000", "--"),
     ("TRC_m10", "TRC, m = 10", COL["TRC"], "-"), ("B4_m10", "B4, m = 10", COL["B4"], "-"), ("B11_m10", "B11, m = 10", COL["B11"], "-")]
OWN = [("ref", "B0", "B0 climatology", COL["B1"]), ("qr", "B7", "B7 CQR", COL["B7"]), ("mdn", "B9", "B9 MDN", COL["B9"]), ("mdn", "B10", "B10 MDN + PIT", COL["B9"])]
ypos = {}; y = 0
for m, *_ in M: ypos[m] = y; y += 1
y += 0.8
for b, m, *_ in OWN: ypos[m] = y; y += 1
ymax = y
fig, axs = plt.subplots(2, 4, figsize=(S.W2, 5.2), sharey=True, gridspec_kw=dict(height_ratios=[1, 1], wspace=0.08, hspace=0.32))
cols = [("Chla", "f0"), ("Chla", "f_aug10"), ("TSS", "f0"), ("TSS", "f_aug10")]
letters = "abcdefgh"
for c, (tgt, base) in enumerate(cols):
    s = pd.read_csv(A / f"summary_{tgt}.csv")
    for r in (0, 1):
        ax = axs[r, c]
        filled = base == "f_aug10"
        for m, lab, col, ls in M:
            row = s[(s.base == base) & (s.method == m)]
            if row.empty: continue
            row = row.iloc[0]; yy = ypos[m]
            mfc = col if filled else "white"
            if r == 0:
                x, lo, hi = row.cov_wb, row.cov_wb_lo, row.cov_wb_hi
            else:
                x, lo, hi = row.width_factor, 10 ** row.width_lo, 10 ** row.width_hi
            ec = INK if m == "B11_m10" else col
            eb = ax.errorbar(x, yy, xerr=[[x - lo], [hi - x]], fmt="o", ms=4.2, color=col if m != "B11_m10" else "#B5A800", mfc=mfc, mec=ec, mew=0.9,
                        elinewidth=0.8, capsize=1.3, capthick=0.6, ls="none", zorder=3)
            if ls == "--":
                for lc in eb[2]: lc.set_linestyle((0, (3, 1.5)))
            if r == 0 and m in ("B2", "TRC"):
                k = f"acolite_loose.{tgt}.{'fstar' if filled else 'f0'}.{m}.cov_wb"
                ax.text(0.52, yy, S.lk("F07", k, 2), fontsize=7, va="center", ha="left")
        if base == "f0":
            for b, m, lab, col in OWN:
                row = s[(s.base == b) & (s.method == m)].iloc[0]; yy = ypos[m]
                if r == 0: x, lo, hi = row.cov_wb, row.cov_wb_lo, row.cov_wb_hi
                else: x, lo, hi = row.width_factor, 10 ** row.width_lo, 10 ** row.width_hi
                ax.errorbar(x, yy, xerr=[[x - lo], [hi - x]], fmt="o", ms=4.2, color=col, mfc="white", mec=col, mew=0.9, elinewidth=0.8, capsize=1.3, capthick=0.6, ls="none", zorder=3)
        else:
            ax.text(0.5, ypos["B7"] + 0.5, "own base\n(left)", transform=ax.get_yaxis_transform(), fontsize=7, color=COL["mid"], ha="center", va="center") if False else None
        if r == 0:
            ax.axvline(0.9, color=COL["mid"], lw=0.7, ls="--", zorder=1)
            ax.set_xlim(0.5, 1.0); ax.set_xlabel("Coverage")
            ax.set_xticks([0.5, 0.7, 0.9])
        else:
            ax.set_xscale("log"); ax.set_xlim(2, 8000); ax.set_xlabel("Width factor (x)")
            ax.set_xticks([10, 100, 1000]); ax.set_xticklabels(["10", "100", "1000"])
        ax.set_ylim(ymax - 0.3, -0.7)
        S.letter(ax, f"({letters[r * 4 + c]})")
        if r == 0:
            ax.text(0.3, 1.02, f"{tgt}, {'f0' if base == 'f0' else 'f*'}", transform=ax.transAxes, fontsize=7.5, va="bottom")
        ax.axhline(len(M) - 0.5 + 0.4, color=COL["grid"], lw=0.5)
yt = [ypos[m] for m, *_ in M] + [ypos[m] for _, m, *_ in OWN]
yl = [l for _, l, *_ in M] + [l for _, _, l, _ in OWN]
for r in (0, 1):
    axs[r, 0].set_yticks(yt); axs[r, 0].set_yticklabels(yl)
    for c in (1, 2, 3): axs[r, c].tick_params(left=False)
fig.subplots_adjust(left=0.15, right=0.995, top=0.94, bottom=0.08)
S.save(fig, "F07_coverage_width")
