"""F4 in situ vs ACOLITE spectra, per-band log residual, band correlation, A4 partial Spearman.
Data: results/fullband/acolite_input.csv + results/relaunch_pilot_v0/pair_table_v0.csv (loose protocol, positivity rule as load_pairs),
results/relaunch_r4a2/acolite/analysis/loose_random/a4_{Chla,TSS}.csv."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
import style as S
from style import COL
S.apply()
R = S.ROOT / "results"
a = pd.read_csv(R / "fullband/acolite_input.csv").drop_duplicates("GLORIA_ID")
p = pd.read_csv(R / "relaunch_pilot_v0/pair_table_v0.csv")
d = p.merge(a, on="GLORIA_ID", how="inner", suffixes=("", "_ac"))
ins = d[[f"ins_msi_B{k}" for k in range(1, 7)]].to_numpy(float)
sat = d[[f"acolite_B{k}" for k in range(1, 7)]].to_numpy(float)
ok = np.all(ins > 0, 1) & np.all(sat > 0, 1) & (d["lag_h"] <= 24) & (d["n_valid"] >= 5)
ins, sat = ins[ok], sat[ok]; n = len(ins)
wl = np.array([443, 490, 560, 665, 705, 740])
r = np.log(sat) - np.log(ins)
S.register_unkeyed("F04", "loose rows after positivity (A1 rows)", n)
print("n rows", n)
fig, axs = plt.subplots(2, 2, figsize=(S.W2, 4.6))
# (a) spectra
ax = axs[0, 0]
for arr, c, lab, ls in [(ins, "#000000", "in situ", "-"), (sat, "#777777", "ACOLITE", "-")]:
    q = np.percentile(arr, [10, 50, 90], axis=0)
    ax.fill_between(wl, q[0], q[2], color=c, alpha=0.2, lw=0)
    ax.plot(wl, q[1], color=c, marker="o", ms=3, label=lab, lw=1.2)
ax.set_yscale("log"); ax.set_xlabel("Wavelength (nm)"); ax.set_ylabel("Rrs (sr$^{-1}$), median and 10-90 %")
ax.set_xticks(wl); ax.legend(loc="lower right"); S.letter(ax, "(a)")
# (b) log residual per band
ax = axs[0, 1]
bp = ax.boxplot([r[:, k] for k in range(6)], positions=range(6), widths=0.55, whis=(5, 95), showfliers=False, patch_artist=True,
                medianprops=dict(color=COL["ink"], lw=1.0), boxprops=dict(lw=0.6), whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
for b in bp["boxes"]: b.set_facecolor("#DDDDDD")
rng = np.random.default_rng(0)
for k in range(6): ax.scatter(k + rng.uniform(-0.2, 0.2, n), r[:, k], s=1.5, c="#999999", alpha=0.4, lw=0, zorder=0, rasterized=True)
ax.axhline(0, color=COL["mid"], lw=0.6, ls=":")
ax.set_xticks(range(6)); ax.set_xticklabels([f"B{k+1}\n{w}" for k, w in enumerate(wl)])
ax.set_ylabel("ln(ACOLITE) minus ln(in situ)"); ax.set_xlabel("Band and wavelength (nm)")
ax.set_ylim(np.percentile(r, 0.5) - 0.2, np.percentile(r, 99.5) + 0.2)
S.letter(ax, "(b)")
# (c) correlation of residuals (Spearman)
ax = axs[1, 0]
C = spearmanr(r).statistic
# lighter ends of RdBu_r (0.2 to 0.8) so that dark ink is legible on every cell: no white text in the PDF text layer
from matplotlib.colors import LinearSegmentedColormap
_cm = LinearSegmentedColormap.from_list("RdBu_r_light", plt.get_cmap("RdBu_r")(np.linspace(0.2, 0.8, 256)))
im = ax.imshow(C, vmin=-1, vmax=1, cmap=_cm)
for i in range(6):
    for j in range(6):
        v = C[i, j]; ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color=COL["ink"])
        S.register_unkeyed("F04", f"Spearman r_B{i+1} vs r_B{j+1}", f"{v:.2f}")
ax.set_xticks(range(6)); ax.set_yticks(range(6)); ax.set_xticklabels([f"B{k+1}" for k in range(6)]); ax.set_yticklabels([f"B{k+1}" for k in range(6)])
for s in ax.spines.values(): s.set_visible(False)
ax.tick_params(length=0)
cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03); cb.set_label("Spearman correlation of residuals"); cb.outline.set_linewidth(0.4)
S.letter(ax, "(c)")
# (d) A4 partial Spearman
ax = axs[1, 1]
A = S.ROOT / "results/relaunch_r4a2/acolite/analysis/loose_random"
vars_ = ["r_B1", "r_B2", "r_B3", "r_B4", "r_B5", "r_B6", "norm_r"]
xlab = [f"B{k}" for k in range(1, 7)] + ["norm"]
w = 0.38
for off, tgt, c in [(-w / 2, "Chla", "#000000"), (w / 2, "TSS", "#999999")]:
    t = pd.read_csv(A / f"a4_{tgt}.csv").set_index("variable").loc[vars_]
    ax.bar(np.arange(7) + off, t["partial_spearman"], w, color=c, label=f"{tgt} (n = {int(t['n'].iloc[0])})", lw=0)
    for i, (v, pv) in enumerate(zip(t["partial_spearman"], t["p"])):
        if pv < 0.05:
            ax.text(i + off, v + (0.02 if v > 0 else -0.02), "*", ha="center", va="bottom" if v > 0 else "top", fontsize=8)
    S.register_unkeyed("F04", f"A4 n {tgt}", int(t['n'].iloc[0]))
ax.axhline(0, color=COL["ink"], lw=0.6)
ax.set_xticks(range(7)); ax.set_xticklabels(xlab); ax.set_ylabel("Partial Spearman, residual vs label,\ngiven in situ spectrum")
ax.set_xlabel("Residual band (norm: vector norm)"); ax.legend(loc="upper right", ncol=1); ax.set_ylim(-0.55, 0.45)
S.letter(ax, "(d)")
fig.tight_layout(h_pad=1.2, w_pad=1.5)
S.save(fig, "F04_spectra_residuals_A4")
