"""F5 decomposition of the coverage shortfall into Delta_pop and Delta_AC by base, loose, strict, Sen2Cor development (hatched).
Data: A/{loose,strict}_random/decomposition_{T}.csv; D/loose_random/decomposition_{T}.csv (A = results/relaunch_r4a2/acolite/analysis, D = dev_sen2cor_v0/analysis).
Printed numbers: ledger keys acolite_loose.<T>.dec.<base>.delta_AC."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import style as S
from style import COL
S.apply()
R = S.ROOT / "results/relaunch_r4a2"
paths = {"loose": R / "acolite/analysis/loose_random", "strict": R / "acolite/analysis/strict_random", "dev": R / "dev_sen2cor_v0/analysis/loose_random"}
rows = []  # (group, base, label)
for b in ["f0", "f3", "fstar", "mdn"]: rows.append(("loose", b))
for b in ["f0", "f3", "fstar"]: rows.append(("strict", b))
for b in ["f0", "f3", "fstar", "mdn"]: rows.append(("dev", b))
blab = {"f0": "f0", "f3": "f3 (3-band)", "fstar": "f*", "mdn": "MDN"}
glab = {"loose": "ACOLITE, loose", "strict": "ACOLITE, strict", "dev": "Sen2Cor, loose\n(development)"}
ypos, y = [], 0.0
for i, (g, b) in enumerate(rows):
    if i and rows[i - 1][0] != g: y += 0.7
    ypos.append(y); y += 1
fig, axs = plt.subplots(1, 2, figsize=(S.W2, 4.0), sharey=True)
for ax, tgt, lt in zip(axs, ["Chla", "TSS"], ["(a) Chla", "(b) TSS"]):
    tabs = {g: pd.read_csv(paths[g] / f"decomposition_{tgt}.csv").set_index("base") for g in paths}
    # hatched band for development rows
    dev_y = [yy for yy, (g, b) in zip(ypos, rows) if g == "dev"]
    ax.axhspan(min(dev_y) - 0.5, max(dev_y) + 0.5, facecolor="white", edgecolor="#AAAAAA", hatch="////", lw=0, zorder=0, alpha=0.6)
    ax.axvline(0, color=COL["ink"], lw=0.6, zorder=1)
    for yy, (g, b) in zip(ypos, rows):
        t = tabs[g].loc[b]
        filled = b == "fstar"
        for off, q, mk, c in [(-0.17, "delta_pop", "s", COL["mid"]), (0.17, "delta_AC", "o", COL["TRC"])]:
            est, lo, hi = t[q], t[q + "_lo"], t[q + "_hi"]
            ax.errorbar(est, yy + off, xerr=[[est - lo], [hi - est]], fmt=mk, ms=4.2, color=c, mfc=c if filled else "white", mec=c, mew=0.9, elinewidth=0.8, capsize=1.5, capthick=0.7, zorder=3)
        if g == "loose" and b in ("f0", "fstar"):
            s = S.lk("F05", f"acolite_loose.{tgt}.dec.{b}.delta_AC", 2)
            ax.text(0.33, yy + 0.17, f"$\\Delta_{{AC}}$ = {s}", fontsize=7, va="center", ha="left")
    ax.set_yticks(ypos); ax.set_yticklabels([blab[b] for g, b in rows])
    ax.set_ylim(max(ypos) + 0.8, -0.8); ax.set_xlim(-0.15, 0.50)
    ax.set_xlabel("Coverage points (water-body weighted)")
    # group labels
    for g in ["loose", "strict", "dev"]:
        ys_ = [yy for yy, (gg, b) in zip(ypos, rows) if gg == g]
        ax.text(0.99, np.mean(ys_), glab[g], transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7, color=COL["mid"])
    S.letter(ax, lt.split()[0]); ax.text(0.08, 1.02, lt.split()[1], transform=ax.transAxes, fontsize=7.5, va="bottom")
    if tgt == "Chla":
        ax.plot([], [], "s", color=COL["mid"], mfc="white", label="$\\Delta_{pop}$ (nominal minus in situ coverage)")
        ax.plot([], [], "o", color=COL["TRC"], mfc="white", label="$\\Delta_{AC}$ (in situ minus satellite coverage)")
        ax.plot([], [], "o", color=COL["ink"], mfc=COL["ink"], label="filled: noise-aware base f*; open: other bases")
fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=7, handletextpad=0.3, columnspacing=1.2)
fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=1.0)
S.save(fig, "F05_decomposition")
