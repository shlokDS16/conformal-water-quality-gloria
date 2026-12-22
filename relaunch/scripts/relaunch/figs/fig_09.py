"""F9: matched budget vs m. ACOLITE loose, base f*. Reference lines B2(f*) and B1(f*) use no satellite label."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figB_common import *
FID = "F09"
apply()
C = COL
SUM = {T: rd(os.path.join(A, "loose_random", f"summary_{T}.csv")).set_index(["base", "method"]) for T in ("Chla", "TSS")}
ms = ["m10", "m20", "m40", "mall"]
xl = ["10", "20", "40", "all"]
SER = [("TRC_", "TRC$_m$ (residuals of the m water bodies)", C["TRC"], "o", "-", C["TRC"]),
       ("B4_", "B4$_m$ (split conformal, one pair per water body)", C["B4"], "s", "-", C["B4"]),
       ("B4all_", "B4all$_m$ (split conformal, all their pairs)", C["B4"], "^", "--", C["B4"]),
       ("B11_", "B11$_m$ (B2 scaled by satellite/in situ 0.9 quantile ratio)", C["B11"], "D", ":", "#4D4D00")]
off = [-0.18, -0.06, 0.06, 0.18]
fig, axs = plt.subplots(2, 2, figsize=(W2, 112 * MM), sharex=True)
for j, T in enumerate(["Chla", "TSS"]):
    for r, (met, lab) in enumerate([("iscore", "Interval score"), ("cov_wb", "Coverage")]):
        ax = axs[r, j]
        for (pre, nm, col, mk, ls, ec), o in zip(SER, off):
            e, lo, hi = (np.array([SUM[T].loc[("fstar", pre + m), c] for m in ms]) for c in (met, met + "_lo", met + "_hi"))
            x = np.arange(4) + o
            ax.errorbar(x, e, yerr=[e - lo, hi - e], fmt=mk + ls, color=col, ecolor=col if col != C["B11"] else "#4D4D00",
                        mec=ec, mfc=col, ms=4, lw=0.8, elinewidth=0.5, capsize=1.2, alpha=0.9, label=nm, zorder=3)
        for pre, nm, col, ls in [("B2", "B2 split (f*, no satellite label)", C["B2"], "-"), ("B1", "B1 constant width (f*)", C["B1"], (0, (5, 1.5, 1, 1.5)))]:
            v, a, b = (SUM[T].loc[("fstar", pre), c] for c in (met, met + "_lo", met + "_hi"))
            ax.axhline(v, color=col, ls=ls, lw=1.0, label=nm, zorder=2)
        if met == "cov_wb":
            ax.axhline(0.9, color="#777777", ls="--", lw=0.6, zorder=0)
            ax.set_ylim(0.78, 1.02)
        ax.set_xticks(range(4)); ax.set_xticklabels(xl)
        ax.set_xlim(-0.5, 3.5)
        if j == 0: ax.set_ylabel(lab)
        if r == 1: ax.set_xlabel("Matched satellite match-up budget m (water bodies)")
        letter(ax, "(" + "abcd"[2 * r + j] + ")")
        if r == 0:
            s = f"{T}: H16 at m = 10: {lk(FID, f'acolite_loose.{T}.hyp.H16:m10', 3)} [{lk(FID, f'acolite_loose.{T}.hyp.H16:m10', 3, 'lo')}, {lk(FID, f'acolite_loose.{T}.hyp.H16:m10', 3, 'hi')}]"
            ax.set_title(s, fontsize=7, loc="right", pad=3)
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 0.0), handlelength=2.2)
fig.subplots_adjust(left=0.08, right=0.995, top=0.94, bottom=0.27, hspace=0.14, wspace=0.18)
caption("F09", f"""Matched satellite match-up budget, ACOLITE loose protocol, noise-aware base f* (f_aug10), 20 repetitions; whiskers are two-stage
bootstrap 95 % CIs. Top row interval score (lower is better), bottom row water-body-weighted coverage; the dashed grey line is the
90 % nominal level. Panels (a, c) Chla, (b, d) TSS, 60 and 76 water bodies in the frozen tables (63 and 78 before the positivity rule).
The x axis is the matched budget m: the number of labelled match-up water bodies drawn from the pool (10 draws each; all = every pair in the pool, including pairs without the target label for TRC). TRC$_m$ builds the residual law from those water bodies only; B4$_m$ calibrates split conformal on one random labelled satellite pair per water body, B4all$_m$ on all their pairs, and B11$_m$ rescales B2 by the ratio of the satellite to the in situ 0.9 score quantiles. Horizontal lines are the two rules that use no satellite label at all,
B2 split conformal (blue) and B1 constant width (grey). Printed text: preregistered H16 contrast at m = 10 (TRC minus B4,
estimate [lower, upper]); it is supported in loose only and not at m = 20. Note that B2 on f* has a lower point interval score than B4 at m = 10, so
H16 shows that ten labelled match-up water bodies are a noisy calibration set (exploratory E1 contrast, see F08). Data:
results/relaunch_r4a2/acolite/analysis/loose_random/summary_{{Chla,TSS}}.csv, hypotheses_{{Chla,TSS}}.csv. Ledger keys:
acolite_loose.{{Chla,TSS}}.hyp.H16:m10 (printed text). The plotted points and bands are read directly from summary_{{Chla,TSS}}.csv (ledger keys exist for m = 10 and 20 of TRC, B4 and B11 and for B2 and B1; m = 40, all and B4all are not in the ledger and no value is printed).""")
save(fig, "F09_matched_budget")
