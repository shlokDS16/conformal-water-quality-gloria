"""F14 (new main figure): forest plot of the preregistered replication (R5) next to the R4A2 contrasts.
All plotted values are read from results/relaunch_r4a2/ledger_core.csv (est, lo, hi, verdict)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figB_common import *
import matplotlib.ticker, matplotlib.transforms
from matplotlib.lines import Line2D

FID = "F14"
apply()
C = COL
BLUE, VERM, GREY = "#0072B2", "#D55E00", "#7F7F7F"
L = ledger()

# (label, key template, colour, WB test key or None, Holm key or None)
ROWS = [
    ("R4A2 H14b (78 scenes)", "acolite_loose.{T}.hyp.H14b", BLUE, None, None),
    ("R4A2 B2(f*) $-$ B2(f$_0$)", "expl.E1.loose_random.{T}.fstar.B2__minus__f0.B2.iscore", BLUE, None, None),
    ("P1 new scenes, TRC(f*) $-$ B2(f$_0$)", "r5.primary.P1.{T}.iscore", BLUE, "P1", "P1"),
    ("P3N new scenes, B2(f*) $-$ B2(f$_0$)", "r5.primary.P3N.{T}.iscore", BLUE, "P3N", "P3N"),
    ("P2 C2RCC, TRC(f*) $-$ B2(f$_0$)", "r5.primary.P2.{T}.iscore", VERM, "P2", "P2"),
    ("P3C C2RCC, B2(f*) $-$ B2(f$_0$)", "r5.primary.P3C.{T}.iscore", VERM, "P3C", "P3C"),
    ("Pooled 78 + new (secondary)", "r5_P.{T}.hyp.H14b", GREY, None, None),
]
n = len(ROWS)
y = np.arange(n)[::-1].astype(float)
XL = (-4.5, 0.5)

fig, axs = plt.subplots(2, 1, figsize=(W2, 118 * MM), sharex=True)
for ax, T, tl in zip(axs, ["Chla", "TSS"], ["Chl-a", "TSS"]):
    ax.axvline(0, color=C["mid"], lw=0.7, zorder=1)
    ax.axhline((y[1] + y[2]) / 2, color="#BBBBBB", lw=0.6, ls=(0, (3, 2)), zorder=0)
    for k, (lab, kt, col, wb, hk) in enumerate(ROWS):
        r = L.loc[kt.format(T=T)]
        e, lo, hi = float(r["est"]), float(r["lo"]), float(r["hi"])
        sup = hi < 0  # CI upper bound below zero (agrees with the ledger verdict where one exists)
        v = r["verdict"]
        if isinstance(v, str):
            assert (v == "supported") == sup, (kt, v)
        ax.plot([lo, hi], [y[k]] * 2, color=col, lw=1.4, solid_capstyle="butt", zorder=3)
        ax.plot(e, y[k], "o", ms=5.2, mfc=(col if sup else "white"), mec=col, mew=1.2, zorder=4)
        dag = ""
        if hk is not None and float(L.loc[f"r5.primary.{hk}.{T}.holm_p", "est"]) < 0.05:
            dag = " \u2020"
        ax.text(-0.012, y[k], lab + dag, transform=matplotlib.transforms.blended_transform_factory(ax.transAxes, ax.transData),
                ha="right", va="center", fontsize=7.2, color=C["ink"])
        if wb is not None:
            nwb = int(round(float(L.loc[f"r5.primary.{wb}.{T}.n_wb_test", "est"])))
            ax.text(1.012, y[k], f"{nwb}", transform=matplotlib.transforms.blended_transform_factory(ax.transAxes, ax.transData),
                    ha="left", va="center", fontsize=7.2, color=C["ink"])
    ax.text(1.012, n - 0.45, "Water\nbodies", transform=matplotlib.transforms.blended_transform_factory(ax.transAxes, ax.transData),
            ha="left", va="bottom", fontsize=7, color=C["mid"], linespacing=0.95)
    ax.set_xlim(*XL)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.5 if False else 1.0))
    ax.set_title(tl, fontsize=8, fontweight="bold", loc="left", pad=12 if False else 3, x=-0.55 if False else 0.0)
    letter(ax, "(" + "ab"[0 if T == "Chla" else 1] + ")", dx=-0.58, dy=0.92)
axs[1].set_xlabel("Interval-score difference (log$_{10}$ units; negative favours the first-named method), 95 % CI")
leg = [Line2D([], [], marker="o", ls="", mfc=BLUE, mec=BLUE, label="ACOLITE, supported"),
       Line2D([], [], marker="o", ls="", mfc=VERM, mec=VERM, label="C2RCC, supported"),
       Line2D([], [], marker="o", ls="", mfc=GREY, mec=GREY, label="Pooled, supported"),
       Line2D([], [], marker="o", ls="", mfc="white", mec=C["ink"], label="Not supported (CI includes 0)")]
fig.legend(handles=leg, loc="lower center", ncol=4, fontsize=7, handletextpad=0.2, columnspacing=1.2, bbox_to_anchor=(0.5, 0.0))
fig.subplots_adjust(left=0.385, right=0.935, top=0.955, bottom=0.165, hspace=0.22)
save(fig, "F14_replication_forest")
