"""F6 base-model skill (MAE, log10 units) on in situ and ACOLITE input, and the E2 shift index (exploratory).
Data: A/loose_random/base_errors_{T}.csv (keys acolite_loose.<T>.base.<b>.mae_{ins,sat,const}); X/E2_noise_law_expl_{T}.csv (column shift; exploratory, no ledger key for printed values: none printed)."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import style as S
from style import COL
S.apply()
R = S.ROOT / "results/relaunch_r4a2"
fig, axs = plt.subplots(2, 2, figsize=(S.W2, 4.6), gridspec_kw=dict(height_ratios=[1, 1]))
bases = [("const", "constant"), ("idx", "index\n(expl.)"), ("f3", "f3\n(3-band)"), ("f0", "f0"), ("f_aug10", "f*")]
w = 0.36
for j, tgt in enumerate(["Chla", "TSS"]):
    ax = axs[0, j]
    for i, (b, lab) in enumerate(bases):
        if b == "const":
            k = f"acolite_loose.{tgt}.base.f0.mae_const"; v = S.val(k)
            ax.bar(i, v, 2 * w, color="#BBBBBB", ec=COL["ink"], lw=0.6)
            ax.text(i, v + 0.008, S.lk("F06", k, 2), ha="center", va="bottom", fontsize=7)
            continue
        for off, col, c, fc in [(-w / 2, "mae_ins", "#000000", "white"), (w / 2, "mae_sat", "#555555", "#555555")]:
            if b == "idx":  # exploratory E4 index baseline (NDCI for Chla, red band for TSS), hatched
                k = f"expl.E4.{tgt}.idx.{col}"; v = S.val(k)
                ax.bar(i + off, v, w, facecolor="white" if col == "mae_ins" else "#BBBBBB", edgecolor=c, hatch="////", lw=0.9)
            else:
                k = f"acolite_loose.{tgt}.base.{b}.{col}"; v = S.val(k)
                ax.bar(i + off, v, w, color=fc, ec=c, lw=0.9)
            ax.text(i + off, v + 0.008, S.lk("F06", k, 2), ha="center", va="bottom", fontsize=7)
    ax.set_xticks(range(len(bases))); ax.set_xticklabels([l for _, l in bases]); ax.set_ylabel("MAE (log$_{10}$ units)")
    ax.set_ylim(0, 0.72 if tgt == "Chla" else 0.62)
    if j == 0:
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(fc="white", ec="#000000", lw=0.9, label="in situ input"), Patch(fc="#555555", ec="#555555", label="ACOLITE input")], loc="upper right")
    S.letter(ax, "(a)" if j == 0 else "(b)"); ax.text(0.09, 1.02, tgt, transform=ax.transAxes, fontsize=7.5, va="bottom")
    # exploratory shift
    ax = axs[1, j]
    e = pd.read_csv(R / f"exploratory/E2_noise_law_expl_{tgt}.csv").set_index("variant")
    vs = [("f0", "f0"), ("gen0.05", "s =\n0.05"), ("gen0.1", "s =\n0.1"), ("gen0.2", "s =\n0.2"), ("gen0.4", "s =\n0.4"), ("iid", "iid"), ("gauss", "Gauss"), ("wrongproc", "Sen2Cor\nlaw"), ("xfree", "x-free"), ("trc", "TRC\nlaw")]
    for i, (v, lab) in enumerate(vs):
        ax.bar(i, e.loc[v, "shift"], 0.7, facecolor="white", edgecolor=COL["TRC"] if v == "trc" else COL["mid"], hatch="////", lw=0.8)
    ax.set_xticks(range(len(vs))); ax.set_xticklabels([l.replace("\n", " ") for _, l in vs], rotation=40, ha="right", rotation_mode="anchor"); ax.set_ylabel("Shift index (log$_{10}$)")
    ax.set_ylim(0, 0.32)
    ax.text(0.02, 0.96, "exploratory", transform=ax.transAxes, fontsize=7, style="italic", va="top")
    S.letter(ax, "(c)" if j == 0 else "(d)")
fig.tight_layout(h_pad=1.4, w_pad=1.5)
S.save(fig, "F06_base_skill")
