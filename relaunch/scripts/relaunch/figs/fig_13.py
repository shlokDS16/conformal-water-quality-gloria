"""F13: EXPLORATORY E2 (noise law and level) and E3 (pool size). ACOLITE loose, R = 10 (E2) and R = 5 (E3)."""
import sys, os, matplotlib.ticker
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figB_common import *
FID = "F13"
apply()
C = COL
V = [("f0", "f0, no augmentation", "#444444", False),
     ("gen0.05", "generic noise s = 0.05", "#444444", False), ("gen0.1", "generic noise s = 0.1", "#444444", False),
     ("gen0.2", "generic noise s = 0.2", "#444444", False), ("gen0.4", "generic noise s = 0.4", "#444444", False),
     ("gen_sel", "generic, label-free s", "#444444", False),
     ("iid", "match-up residual, bands independent", C["TRC"], False), ("gauss", "match-up residual, Gaussian kNN law", C["TRC"], False),
     ("xfree", "match-up residual, no x conditioning", C["TRC"], False), ("wrongproc", "Sen2Cor residuals (other processor)", C["TRC"], False),
     ("trc", "TRC residual law (= f*)", C["TRC"], True)]
# exploratory post hoc E4 rows (panels a, b only): ledger keys expl.E4.<T>.<variant>.iscore, B2 on each base
E4 = [("e4a_f0", "E4a f0, offset-corrected input", "#444444", False),
      ("e4b", "E4b centred-residual augmentation", C["TRC"], False),
      ("satref", "SATREF satellite-trained reference", C["B4"], False),
      ("idx", "INDEX NDCI (Chla), red band (TSS)", "#000000", False)]
n = len(V); n4 = len(E4); GAP = 1.1
y = np.arange(n + n4)[::-1].astype(float)
y[n:] -= GAP   # E4 rows sit below E2 rows with a gap for the band label
y2 = np.arange(n)[::-1].astype(float)
fig = plt.figure(figsize=(W2, 178 * MM))
gs = fig.add_gridspec(2, 2, height_ratios=[1.75, 1.2], hspace=0.42, wspace=0.08, left=0.335, right=0.995, top=0.972, bottom=0.30)
gs3 = fig.add_gridspec(1, 2, wspace=0.16, left=0.085, right=0.995, top=0.205, bottom=0.075)
def hatchbg(ax):
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False, hatch="////", ec="#D0D0D0", lw=0, zorder=0))
def sgn(t):
    return t if t.startswith("-") else "+" + t
axs_all = {}
for j, T in enumerate(["Chla", "TSS"]):
    for r, (col_, lab) in enumerate([("iscore", "Interval score (loose, 90 %)"), ("delta_AC", "Coverage loss from AC, $\\Delta_{AC}$")]):
        ax = fig.add_subplot(gs[r, j])
        axs_all[(r, j)] = ax
        hatchbg(ax)
        yy = y if r == 0 else y2
        for i, (k, nm, colr, filled) in enumerate(V):
            key = f"expl.E2.{T}.{k}.{col_}"
            e = val(key)
            if col_ == "iscore":
                lo, hi = val(key, "lo"), val(key, "hi")
                ax.plot([lo, hi], [yy[i]] * 2, color=colr, lw=1.2, zorder=3)
            ax.plot(e, yy[i], "o", ms=4.5, mfc=(colr if filled else "white"), mec=colr, mew=1.0, zorder=4)
        ax.axhline(yy[5] - 0.5, color="#888888", lw=0.4, ls=":"); ax.axhline(yy[5] + 0.5, color="#888888", lw=0.4, ls=":")
        if r == 0:
            # E4 band: darker cross-hatch, own label, number = B2 interval score minus TRC (f*), est
            ax.axhspan(y[n + n4 - 1] - 0.55, y[n] + 0.55, facecolor="#F1F1F1", edgecolor="#999999", hatch="\\\\\\\\", lw=0, zorder=0.5)
            ax.axhline(y[n - 1] - 0.5, color="#555555", lw=0.6, ls="--")
            xs_hi = []
            for i, (k, nm, colr, filled) in enumerate(E4):
                key = f"expl.E4.{T}.{k}.iscore"
                e, lo, hi = val(key), val(key, "lo"), val(key, "hi")
                xs_hi.append(hi)
                ax.plot([lo, hi], [y[n + i]] * 2, color=colr, lw=1.2, zorder=3)
                mk = "s" if k == "idx" else "o"
                ax.plot(e, y[n + i], mk, ms=4.5, mfc="white", mec=colr, mew=1.0, zorder=4)
            ax.text(0.01, (y[n - 1] - 0.5 + y[n] + 0.55) / 2, "E4, exploratory, post hoc; number: minus TRC", transform=ax.get_yaxis_transform(),
                    ha="left", va="center", fontsize=7, style="italic", color="#333333", zorder=6)
            for i, (k, nm, colr, filled) in enumerate(E4):
                kk = f"expl.E4.{T}.{k}__minus__fstar.B2.iscore"
                ax.text(0.99, y[n + i] + 0.0, sgn(lk(FID, kk, 2)), transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7,
                        color="#222222", bbox=dict(fc="white", ec="none", pad=0.5, alpha=0.9), zorder=7)
            ax.set_ylim(y[n + n4 - 1] - 0.7, y[0] + 0.6)
            ax.set_yticks(np.r_[y[:n], y[n:]]); ax.set_yticklabels([v[1] for v in V] + [e_[1] for e_ in E4]) if j == 0 else ax.set_yticklabels([])
        else:
            ax.set_ylim(-0.6, n - 0.4)
            ax.set_yticks(y2); ax.set_yticklabels([v[1] for v in V]) if j == 0 else ax.set_yticklabels([])
        if j == 1: ax.tick_params(labelleft=False)
        ax.set_xlabel(lab)
        if col_ == "delta_AC" and T == "TSS": ax.set_xlim(-0.01, 0.215)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
        letter(ax, "(" + "abcdef"[2 * r + j] + ")")
        ax.set_title(f"{T}, exploratory", fontsize=7, loc="right", pad=3)
        if r == 1:
            kk = f"expl.E2.{T}.gen_sel.d_iscore_vs_trc"
            ax.text(0.98, 0.04, f"label-free generic minus TRC (E2):\n{lk(FID, kk, 3, 'est')} [{lk(FID, kk, 3, 'lo')}, {lk(FID, kk, 3, 'hi')}]",
                    transform=ax.transAxes, ha="right", va="bottom", fontsize=7, bbox=dict(fc="white", ec="none", pad=0.8))
    # leave room on the right of panel (a, b) for the E4 numbers
    a0 = axs_all[(0, j)]; x0, x1 = a0.get_xlim(); a0.set_xlim(x0, x1 + 0.12 * (x1 - x0))
# E3
MS = [("m5", 5), ("m10", 10), ("m20", 20), ("m40", 40), ("full", None)]
for j, T in enumerate(["Chla", "TSS"]):
    ax = fig.add_subplot(gs3[0, j])
    hatchbg(ax)
    f0 = val(f"expl.E3.{T}.f0.iscore"); fp = val(f"expl.E3.{T}.full.iscore")
    ax.axhline(f0, color=C["B2"], lw=1.0, ls="--", zorder=2)
    ax.axhline(fp, color=C["TRC"], lw=1.0, ls="-", zorder=2)
    xs = np.arange(len(MS))
    for x, (k, m) in zip(xs, MS):
        key = f"expl.E3.{T}.{k}.iscore"
        e, lo, hi = val(key), val(key, "lo"), val(key, "hi")
        sm = val(f"expl.E3.{T}.{k}.small")
        ax.plot([x, x], [lo, hi], color=C["TRC"], lw=1.2, zorder=3)
        ax.plot(x, e, "o", ms=4.5, mfc=(C["TRC"] if sm < 0.25 else "white"), mec=C["TRC"], mew=1.0, zorder=4)
        if sm > 0:
            ax.text(x, lo - 0.0, f"{lk(FID, f'expl.E3.{T}.{k}.small', 2)}", ha="center", va="top", fontsize=7, color="#444444", bbox=dict(fc="white", ec="none", pad=0.4), zorder=6)
    ax.set_xticks(xs); ax.set_xticklabels(["5", "10", "20", "40", "full pool"])
    ax.set_xlabel("Water bodies in residual pool (m)")
    ax.set_xlim(-0.5, len(MS) - 0.5)
    lo_all = min(val(f"expl.E3.{T}.{k}.iscore", "lo") for k, _ in MS)
    hi_all = max(f0, max(val(f"expl.E3.{T}.{k}.iscore", "hi") for k, _ in MS))
    ax.set_ylim(lo_all - 0.4, hi_all + 0.15)
    if j == 0: ax.set_ylabel("Interval score")
    letter(ax, "(" + "abcdef"[4 + j] + ")")
    ax.text(0.99, 0.03, "number: share of draws in small-pool mode", transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color="#444444", bbox=dict(fc="white", ec="none", pad=0.4), zorder=6)
    ax.set_title(f"{T}, exploratory (dashed: f0; solid: full pool)", fontsize=7, loc="right", pad=3)
caption("F13", f"""EXPLORATORY (E2, E3 and E4; E2 and E3 were run after unblinding; the grids and the reading rule were fixed beforehand; no preregistered verdict is changed). ACOLITE loose protocol,
Chla left, TSS right, two-stage bootstrap 95 % CI. Rows (a, b) and (c, d): E2, 10 repetitions, interval score and the coverage loss from atmospheric correction
(Delta_AC) of the base model trained with different augmentations (10 noisy copies per training spectrum): no augmentation (f0, open circle), isotropic generic Gaussian noise in ln Rrs at four
levels s and at the level chosen without labels per fold (grey), and noise built from the match-up residuals (vermillion: bands drawn independently, Gaussian kNN law, no conditioning on x,
residuals of the other processor Sen2Cor, and the TRC law, which is f*). Interval scores here are for B2 on each base. No generic level lowers the score against f0 with a CI excluding zero,
while the TRC law does; the label-free generic level stays worse than the TRC law (printed in panels a and b). Among the match-up laws the Gaussian, no-conditioning and other-processor variants are
within the CI of TRC, so the spectrally correlated match-up residual matters more than conditioning on x or the processor. Delta_AC has no CI in the export. Panels (a, b) also show, below the dashed line and on the darker hatched band, four POST HOC exploratory rows (E4; grids and reading rules written down before the E4 run, run after E2 and E3, same 10 repetitions and seeds, B2 interval score with 95 % CI): E4a, base f0 applied to an input shifted by the median pool residual (input-offset correction, no refit; grey); E4b, augmentation with centred residuals (offset removed, correlated spread kept; vermillion); SATREF, a LightGBM reference trained on satellite spectra and labels of pool pairs of the training water bodies only (green); INDEX, a one-band empirical algorithm, NDCI for Chla and the red band (665 nm) for TSS, fitted by least squares (black square). The number at the right of each E4 row is the paired B2 interval-score difference from TRC (= f*), estimate only: Chla E4a {sgn(lk('F13','expl.E4.Chla.e4a_f0__minus__fstar.B2.iscore',3,'est'))} [{lk('F13','expl.E4.Chla.e4a_f0__minus__fstar.B2.iscore',3,'lo')}, {lk('F13','expl.E4.Chla.e4a_f0__minus__fstar.B2.iscore',3,'hi')}], E4b {sgn(lk('F13','expl.E4.Chla.e4b__minus__fstar.B2.iscore',3,'est'))} [{lk('F13','expl.E4.Chla.e4b__minus__fstar.B2.iscore',3,'lo')}, {lk('F13','expl.E4.Chla.e4b__minus__fstar.B2.iscore',3,'hi')}], SATREF {sgn(lk('F13','expl.E4.Chla.satref__minus__fstar.B2.iscore',3,'est'))} [{lk('F13','expl.E4.Chla.satref__minus__fstar.B2.iscore',3,'lo')}, {lk('F13','expl.E4.Chla.satref__minus__fstar.B2.iscore',3,'hi')}], INDEX {sgn(lk('F13','expl.E4.Chla.idx__minus__fstar.B2.iscore',3,'est'))} [{lk('F13','expl.E4.Chla.idx__minus__fstar.B2.iscore',3,'lo')}, {lk('F13','expl.E4.Chla.idx__minus__fstar.B2.iscore',3,'hi')}]; TSS E4a {sgn(lk('F13','expl.E4.TSS.e4a_f0__minus__fstar.B2.iscore',3,'est'))} [{lk('F13','expl.E4.TSS.e4a_f0__minus__fstar.B2.iscore',3,'lo')}, {lk('F13','expl.E4.TSS.e4a_f0__minus__fstar.B2.iscore',3,'hi')}], E4b {sgn(lk('F13','expl.E4.TSS.e4b__minus__fstar.B2.iscore',3,'est'))} [{lk('F13','expl.E4.TSS.e4b__minus__fstar.B2.iscore',3,'lo')}, {lk('F13','expl.E4.TSS.e4b__minus__fstar.B2.iscore',3,'hi')}], SATREF {sgn(lk('F13','expl.E4.TSS.satref__minus__fstar.B2.iscore',3,'est'))} [{lk('F13','expl.E4.TSS.satref__minus__fstar.B2.iscore',3,'lo')}, {lk('F13','expl.E4.TSS.satref__minus__fstar.B2.iscore',3,'hi')}], INDEX {sgn(lk('F13','expl.E4.TSS.idx__minus__fstar.B2.iscore',3,'est'))} [{lk('F13','expl.E4.TSS.idx__minus__fstar.B2.iscore',3,'lo')}, {lk('F13','expl.E4.TSS.idx__minus__fstar.B2.iscore',3,'hi')}]. Reading: for Chla the offset correction alone does not recover the gain (CI above 0) and the satellite-trained reference and the NDCI index are worse than TRC; centred augmentation is within the CI of TRC. For TSS, the offset-only correction, centred augmentation and the red-band index are each within the CI of TRC, so the data cannot say which component dominates; the satellite-trained reference is worse. The E4 rows have no counterpart in panels (c, d) (no Delta_AC was computed for them). Rows (e, f): E3, 5 repetitions, the TRC augmentation built from m
unlabelled water bodies drawn from the pool (3 draws each, labels unused); dashed line f0, solid line the full pool (about 68 Chla and 61 TSS water bodies). Open circles with a number mark pools
that fell back to the global bootstrap (fewer than 30 pairs); the number printed under each open circle is the share of draws in that mode (ledger key expl.E3.{{T}}.m5 and m10 .small), not a p-value. Chla gains grow with m and are unresolved against f0 up to m = 20; for TSS five water bodies already give the full-pool gain.
Data: results/relaunch_r4a2/exploratory/E2_noise_law_expl_{{Chla,TSS}}.csv, E3_pool_size_expl_{{Chla,TSS}}.csv and E4/E4_variants_expl_{{Chla,TSS}}.csv, E4/E4_contrasts_expl_{{Chla,TSS}}.csv. Ledger keys: expl.E2.{{Chla,TSS}}.{{f0,gen0.05,gen0.1,gen0.2,gen0.4,gen_sel,iid,gauss,xfree,wrongproc,trc}}.{{iscore,delta_AC}} (est, lo, hi),
expl.E2.{{Chla,TSS}}.gen_sel.d_iscore_vs_trc, expl.E3.{{Chla,TSS}}.{{f0,m5,m10,m20,m40,full}}.iscore and .small, expl.E4.{{Chla,TSS}}.{{e4a_f0,e4b,satref,idx}}.iscore (est, lo, hi) and expl.E4.{{Chla,TSS}}.{{e4a_f0,e4b,satref,idx}}__minus__fstar.B2.iscore (est, lo, hi).""")
save(fig, "F13_exploratory_E2_E3")
