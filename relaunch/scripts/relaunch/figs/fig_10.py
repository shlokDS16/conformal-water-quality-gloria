"""F10: per-water-body and per-scene coverage distributions (ECDFs), ACOLITE loose, base f*, methods B2, B8, TRC."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figB_common import *
FID = "F10"
apply()
C = COL
METH = [("B2", "B2 split", C["B2"], "-"), ("B8", "B8 weighted", C["B8"], "-"), ("TRC", "TRC", C["TRC"], "--")]
fig, axs = plt.subplots(2, 2, figsize=(W15, 108 * MM), sharex=True, sharey=True)
for j, T in enumerate(["Chla", "TSS"]):
    for r, (unit, fn, nm, nmp) in enumerate([("wb", "per_wb", "water body", "water bodies"), ("scene", "per_scene", "scene", "scenes")]):
        ax = axs[r, j]
        d = rd(os.path.join(A, "loose_random", f"{fn}_{T}.csv"))
        ax.axvline(0.9, color="#777777", ls="--", lw=0.6, zorder=0)
        ax.axvline(0.7, color="#777777", ls=":", lw=0.6, zorder=0)
        for i, (m, lab, col, ls) in enumerate(METH):
            v = np.sort(d.loc[d.method == m, "cov"].values)
            x = np.r_[0, v, 1.0]
            yy = np.r_[0, np.arange(1, len(v) + 1) / len(v), 1.0]
            ax.step(x, yy, where="post", color=col, ls=ls, lw=1.1, label=lab, zorder=3 - i * 0.1)
            kk = f"acolite_loose.{T}.dist.{unit}.{m}"
            n = lk(FID, kk + ".n", 0)
            sh = lk(FID, kk + ".share_below_070", 3)
            yt = 0.835 - 0.085 * i
            ax.plot([0.03, 0.09], [yt - 0.012] * 2, transform=ax.transAxes, color=col, ls=ls, lw=1.1, clip_on=False)
            ax.text(0.11, yt, f"{lab}: {sh}", transform=ax.transAxes, color=C["ink"], fontsize=7, va="center", zorder=6, bbox=dict(fc="white", ec="none", pad=0.5))
        ax.text(0.03, 0.97, f"Share of {nmp} below 0.70 (n = {n})", transform=ax.transAxes, fontsize=7, color=C["ink"], va="top", zorder=6, bbox=dict(fc="white", ec="none", pad=0.6))
        ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02)
        letter(ax, "(" + "abcd"[2 * r + j] + ")")
        if r == 0:
            ax.set_title("Chla" if T == "Chla" else "TSS", fontsize=7.5, loc="right", pad=3)
        if r == 1: ax.set_xlabel(f"Coverage of the 90 % interval per {nm}")
        if j == 0: ax.set_ylabel("Cumulative share of units")
fig.subplots_adjust(left=0.1, right=0.985, top=0.94, bottom=0.12, hspace=0.18, wspace=0.08)
caption("F10", f"""Distribution of coverage across units, ACOLITE loose protocol, noise-aware base f* only (the frozen per-unit exports hold f* only, so no f0
panel is shown). Each curve is the empirical cumulative distribution of the per-unit coverage of the 90 % interval, pooled over 20 repetitions,
for B2 split conformal, B8 weighted conformal and TRC. Top row: water bodies with at least five distinct test samples; bottom row: scenes with at
least three. Panels (a, c) Chla, (b, d) TSS. Dashed grey line: 0.90 nominal; dotted: 0.70, the threshold of the share printed in each panel. A curve that rises late is
better; marginal validity does not imply coverage in every unit. B8 improves the low tail but gives infinite intervals in 31 % of Chla cases
(acolite_loose.Chla.fstar.B8.inf). Data: results/relaunch_r4a2/acolite/analysis/loose_random/per_wb_{{Chla,TSS}}.csv and per_scene_{{Chla,TSS}}.csv. Ledger
keys (printed): acolite_loose.{{Chla,TSS}}.dist.{{wb,scene}}.{{B2,B8,TRC}}.{{n,share_below_070}}.""")
save(fig, "F10_unit_coverage")
