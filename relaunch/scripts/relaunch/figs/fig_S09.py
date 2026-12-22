"""S9 (supplement): why calibration-side transport fails. d_KS by base, d_KS vs gap (Spearman), ablations of the TRC law."""
import sys, os, matplotlib.ticker
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figB_common import *
FID = "S09"
apply()
C = COL
fig = plt.figure(figsize=(W2, 100 * MM))
gs = fig.add_gridspec(2, 2, hspace=0.75, wspace=0.28, left=0.185, right=0.99, top=0.94, bottom=0.115)
# (a) d_KS by base
ax = fig.add_subplot(gs[0, 0])
BASES = [("f0", "f0", "white"), ("f3", "f3 (3-band)", "white"), ("f_aug10", "f* (f_aug10)", None)]
for j, (T, colr) in enumerate([("Chla", "#000000"), ("TSS", "#999999")]):
    d = rd(os.path.join(A, "loose_random", f"dks_{T}.csv")).set_index("base")
    for i, (b, nm, fc) in enumerate(BASES):
        r = d.loc[b]; x = i + (j - 0.5) * 0.25
        ax.plot([x, x], [r.d_ks_lo, r.d_ks_hi], color=colr, lw=1.2)
        ax.plot(x, r.d_ks_mean, "o", ms=4.5, mfc=(colr if fc is None else "white"), mec=colr, mew=1.0, label=T if i == 0 else None, zorder=4)
        lk(FID, f"acolite_loose.{T}.dks.{b}.d_ks", 3)
ax.set_xticks(range(3)); ax.set_xticklabels([b[1] for b in BASES]); ax.set_xlim(-0.5, 2.5)
ax.set_ylabel("$d_{KS}$ (TRC vs satellite scores)"); ax.yaxis.set_label_coords(-0.165, 0.5); ax.legend(frameon=False, loc="upper right", fontsize=7)
letter(ax, "(a)")
# (b) Spearman
ax = fig.add_subplot(gs[0, 1])
ax.axhline(0, color=C["mid"], lw=0.6)
for j, (T, colr) in enumerate([("Chla", "#000000"), ("TSS", "#999999")]):
    k = f"acolite_loose.{T}.dksgap.spearman"
    e = val(k)
    ax.plot(j, e, "o", ms=5, mfc=colr, mec=colr)
    ax.text(j, e + 0.03, f"{lk(FID, k, 3)}\np = {lk(FID, k, 3, 'p')}", ha="center", va="bottom", fontsize=7)
ax.set_xticks([0, 1]); ax.set_xticklabels(["Chla", "TSS"]); ax.set_xlim(-0.6, 1.6); ax.set_ylim(-0.4, 0.35)
ax.set_ylabel("Spearman, $d_{KS}$ vs coverage gap"); ax.yaxis.set_label_coords(-0.165, 0.5)
letter(ax, "(b)")
# (c, d) ablations
AB = [("TRC", "TRC (kNN law)"), ("TRC_iid", "bands independent"), ("TRC_gauss", "Gaussian law"), ("TRC_lam", "inflated (lam)"),
      ("TRC_wrongproc", "Sen2Cor residuals"), ("TRC_o", "oracle pool (TRC$_o$)")]
n = len(AB); y = np.arange(n)[::-1].astype(float)
for j, T in enumerate(["Chla", "TSS"]):
    ax = fig.add_subplot(gs[1, j])
    p = rd(os.path.join(A, "loose_random", f"paired_{T}.csv"))
    ax.axvline(0, color=C["mid"], lw=0.6)
    for i, (m, nm) in enumerate(AB):
        q = p[(p.base == "fstar") & (p.a == m) & (p.b == "B2") & (p.metric == "iscore")].iloc[0]
        colr = "#000000" if m == "TRC_o" else C["TRC"]
        ax.plot([q.lo, q.hi], [y[i]] * 2, color=colr, lw=1.3, ls=("--" if m == "TRC_o" else "-"), zorder=3)
        ax.plot(q.est, y[i], "o", ms=4.5, mfc=colr, mec=colr, zorder=4)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_yticks(y)
    ax.set_yticklabels([a[1] for a in AB] if j == 0 else [])
    ax.set_xlabel("Interval score minus B2 (f*)")
    ax.set_title(T, fontsize=7.5, loc="right", pad=3)
    letter(ax, "(" + "cd"[j] + ")")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
caption("S09", f"""Why calibration-side transport of match-up residuals does not help (supplement; descriptive). ACOLITE loose protocol, 20 repetitions, 95 % bootstrap CIs. (a) The Kolmogorov-Smirnov distance d_KS between the
transported-residual (TRC) calibration scores and the satellite scores of the test samples, for the clean base f0, the three-band base f3 and the noise-aware base f*; Chla black, TSS grey; open markers are the other bases, filled the base f*. (b) Spearman correlation between d_KS and the observed coverage gap
over 300 units per target; the Chla value is negative ({lk(FID, 'acolite_loose.Chla.dksgap.spearman', 3)}), and the TSS value is weakly positive (shown with its p-value); neither supports d_KS, the quantity in the guarantee bound of Proposition 1, as a predictor of the gap, so the bound is uninformative in practice.
(c, d) Paired interval-score difference of each TRC variant minus split conformal B2 on f*: the kNN law (TRC), independent bands, Gaussian law, inflated law, residuals of the other processor (Sen2Cor) and the oracle pool; no variant is
resolved from zero, so a richer residual law buys no efficiency. The residual independence assumption A4 is violated (R4A2_RESULTS section 3). Data: results/relaunch_r4a2/acolite/analysis/loose_random/dks_{{Chla,TSS}}.csv, dks_vs_gap_{{Chla,TSS}}.csv, paired_{{Chla,TSS}}.csv.
Ledger keys (printed or underlying panel a and b): acolite_loose.{{Chla,TSS}}.dks.{{f0,f3,f_aug10}}.d_ks, acolite_loose.{{Chla,TSS}}.dksgap.spearman (est, p). Panels (c, d) plot paired_*.csv rows (no ledger key for the paired ablation differences; none printed).""")
save(fig, "S09_why_transport_fails")
