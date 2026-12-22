"""F11: coverage by true tercile, predicted tercile and region. ACOLITE loose, base f* (frozen exports hold f* only)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figB_common import *
FID = "F11"
apply()
C = COL
METH = [("B2", "B2 split", C["B2"], "o"), ("TRC", "TRC", C["TRC"], "s"), ("B8", "B8 weighted", C["B8"], "^")]
off = [-0.2, 0.0, 0.2]
fig, axs = plt.subplots(3, 2, figsize=(W15, 130 * MM), sharey=True)
for j, T in enumerate(["Chla", "TSS"]):
    tt = rd(os.path.join(A, "loose_random", f"per_tercile_{T}.csv"))
    rg = rd(os.path.join(A, "loose_random", f"per_region_{T}.csv"))
    for r in range(3):
        ax = axs[r, j]
        ax.axhline(0.9, color="#777777", ls="--", lw=0.6, zorder=0)
        for (m, lab, col, mk), o in zip(METH, off):
            if r < 2:
                kind = ["terc_true", "terc_pred"][r]
                d = tt[(tt.base == "fstar") & (tt.method == m) & (tt.tercile_kind == kind)].sort_values("tercile")
                x = d.tercile.values + o
            else:
                d = rg[(rg.base == "fstar") & (rg.method == m)].sort_values("region")
                x = np.arange(len(d)) + o
            ax.errorbar(x, d.est, yerr=[d.est - d.lo, d.hi - d.est], fmt=mk, color=col, ms=4, elinewidth=0.7, capsize=1.5, label=lab)
        if r < 2:
            ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["low", "middle", "high"]); ax.set_xlim(-0.5, 2.5)
            ax.set_xlabel(["True concentration tercile", "Predicted concentration tercile"][r])
        else:
            d = rg[(rg.base == "fstar") & (rg.method == "B2")].sort_values("region")
            labs = []
            for _, q in d.iterrows():
                register_unkeyed(FID, f"n_wb {T} {q.region} (per_region_{T}.csv)", int(q.n_wb))
                labs.append(f"{q.region}\n({int(q.n_wb)})")
            ax.set_xticks(range(len(d))); ax.set_xticklabels(labs); ax.set_xlim(-0.5, len(d) - 0.5)
            ax.set_xlabel("Region (number of water bodies)")
        if j == 0: ax.set_ylabel("Coverage")
        letter(ax, "(" + "abcdef"[2 * r + j] + ")")
        if r == 0:
            k = f"acolite_loose.{T}.hyp.H19"
            ax.text(0.02, 0.03, f"H19 TRC minus B2, lowest true tercile:\n{lk(FID, k, 3)} [{lk(FID, k, 3, 'lo')}, {lk(FID, k, 3, 'hi')}]", transform=ax.transAxes, fontsize=7, va="bottom", ha="left")
            ax.set_title(T, fontsize=7.5, loc="right", pad=3)
axs[0, 0].set_ylim(0.45, 1.03)
axs[1, 0].legend(loc="lower right", frameon=False, fontsize=7, ncol=1)
fig.subplots_adjust(left=0.09, right=0.99, top=0.95, bottom=0.09, hspace=0.62, wspace=0.08)
caption("F11", f"""Coverage of the 90 % intervals by concentration tercile and by region, ACOLITE loose protocol, noise-aware base f* only (the frozen exports hold f*
only), 20 repetitions, two-stage bootstrap 95 % CI, water-body-weighted. Rows: (a, b) tercile of the true concentration, (c, d) tercile of the predicted
concentration, (e, f) region (number of water bodies in brackets; the Chla and TSS tables hold 60 and 76 water bodies). Left Chla, right TSS. Dashed grey line: 90 %
nominal. Printed above the top row: preregistered H19, the difference in lowest-true-tercile coverage of TRC minus B2 (estimate [lower, upper]); it is
not supported in any arm, so TRC does not improve the lowest tercile. Low-concentration samples and some regions stay under-covered; groups are small (for example
Europe Chla has 9 water bodies) and the region panels are descriptive. Data: results/relaunch_r4a2/acolite/analysis/loose_random/per_tercile_{{Chla,TSS}}.csv,
per_region_{{Chla,TSS}}.csv, hypotheses_{{Chla,TSS}}.csv. Ledger keys (printed): acolite_loose.{{Chla,TSS}}.hyp.H19. Water-body counts are read from per_region_*.csv (no ledger key).""")
save(fig, "F11_tercile_region")
