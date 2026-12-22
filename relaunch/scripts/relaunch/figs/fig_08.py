"""F8: paired interval-score contrasts (H14, H14b, H15) plus exploratory E1 rows (hatched). ACOLITE loose arm."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figB_common import *
FID = "F08"
apply()
C = COL
# (label, ledger key template, colour, exploratory)
ROWS = [
    ("H14  TRC $-$ B2 (f*)", "acolite_loose.{T}.hyp.H14", C["TRC"], False),
    ("H14b  TRC (f*) $-$ B2 (f0)", "acolite_loose.{T}.hyp.H14b", C["TRC"], False),
    ("H15  TRC $-$ B7 CQR", "acolite_loose.{T}.hyp.H15:B7", C["B7"], False),
    ("H15  TRC $-$ B8 weighted", "acolite_loose.{T}.hyp.H15:B8", C["B8"], False),
    ("H15  TRC $-$ B9 MDN", "acolite_loose.{T}.hyp.H15:B9", C["B9"], False),
    ("H15  TRC $-$ B10 MDN+PIT", "acolite_loose.{T}.hyp.H15:B10", C["B10"], False),
    ("B2 (f*) $-$ B2 (f0)", "expl.E1.loose_random.{T}.fstar.B2__minus__f0.B2.iscore", C["B2"], True),
    ("B1 (f*) $-$ B1 (f0)", "expl.E1.loose_random.{T}.fstar.B1__minus__f0.B1.iscore", C["B1"], True),
    ("B1 (f*) $-$ B2 (f*)", "expl.E1.loose_random.{T}.fstar.B1__minus__fstar.B2.iscore", C["B1"], True),
    ("B2 (f*) $-$ B4$_{10}$ (f*)", "expl.E1.loose_random.{T}.fstar.B2__minus__fstar.B4_m10.iscore", C["B4"], True),
]
n = len(ROWS)
y = np.arange(n)[::-1].astype(float)
y[6:] -= 0.75  # gap row for the exploratory label
fig = plt.figure(figsize=(W2, 90 * MM))
gs = fig.add_gridspec(1, 4, width_ratios=[1, 0.92, 1, 0.92], wspace=0.0, left=0.205, right=0.998, top=0.90, bottom=0.17)
axs = [fig.add_subplot(gs[0, 0])]
axs.append(fig.add_subplot(gs[0, 2], sharey=axs[0]))
txt = [fig.add_subplot(gs[0, 1], sharey=axs[0]), fig.add_subplot(gs[0, 3], sharey=axs[0])]
for k, (T, ax, tx) in enumerate(zip(["Chla", "TSS"], axs, txt)):
    ax.axvline(0, color=C["mid"], lw=0.6)
    for i, (lab, tpl, col, expl) in enumerate(ROWS):
        key = tpl.format(T=T)
        est, lo, hi = val(key), val(key, "lo"), val(key, "hi")
        if expl:
            ax.axhspan(y[i] - 0.5, y[i] + 0.5, facecolor="none", edgecolor="#BBBBBB", hatch="////", lw=0)
        ax.plot([lo, hi], [y[i]] * 2, color=col, lw=1.4, solid_capstyle="butt", zorder=3)
        ax.plot(est, y[i], "o", ms=4.5, mfc=("white" if expl else col), mec=col, mew=1.0, zorder=4)
        s = f"{lk(FID, key, 3)} [{lk(FID, key, 3, 'lo')}, {lk(FID, key, 3, 'hi')}]"
        tx.text(0.045, y[i], s, va="center", ha="left", fontsize=7, transform=tx.get_yaxis_transform())
    ax.axhline(y[5] - 0.5, color=C["mid"], lw=0.5, ls=":")
    ax.set_xlim(-2.0, 1.4)
    ax.set_ylim(-0.6 - 0.75, n - 0.4)
    ax.set_xlabel("Paired interval-score difference (log10 units)")
    ax.set_title("Chla (60 water bodies)" if T == "Chla" else "TSS (76 water bodies)", fontsize=7.5, loc="right", pad=3)
    letter(ax, "(a)" if k == 0 else "(b)", dx=0.0)
    tx.axis("off")
    if k == 1:
        ax.tick_params(labelleft=False)
axs[0].set_yticks(y)
axs[0].set_yticklabels([r[0] for r in ROWS])
axs[0].text(-1.96, y[5] - 0.85, "exploratory (E1)", ha="left", va="center", fontsize=7, style="italic", color="#444444")
axs[1].text(-1.96, y[5] - 0.85, "exploratory (E1)", ha="left", va="center", fontsize=7, style="italic", color="#444444")
fig.text(0.003, 0.5, "", fontsize=7)

caption("F08", f"""Paired interval-score contrasts (log10 units; lower is better; negative values favour the first-named method), ACOLITE
loose protocol, 20 repetitions, two-stage bootstrap 95 % CI, 60 Chla and 76 TSS water bodies in the frozen analysis tables
(63 and 78 before the positivity rule). Panel (a) Chla, panel (b) TSS. Filled circles: preregistered contrasts H14 (TRC minus split
conformal B2 on the same noise-aware base f*), H14b (secondary, added after development: TRC on f* minus B2 on the clean base f0) and
H15 (TRC minus B7 CQR, B8 weighted, B9 MDN, B10 MDN with PIT; Holm over four, none of the Chla rows survives). Hatched rows with open
circles are EXPLORATORY (E1, run after unblinding): B2 and B1 on f* minus the same rule on f0 (base-model effect), B1 minus B2 on f*
(calibration rule), and B2 on f* minus direct satellite calibration with ten labelled match-up water bodies (B4$_{10}$). Printed values are
estimate [lower, upper]. Data: results/relaunch_r4a2/acolite/analysis/loose_random/hypotheses_{{Chla,TSS}}.csv and
results/relaunch_r4a2/exploratory/E1_attribution_expl.csv. Ledger keys: acolite_loose.{{Chla,TSS}}.hyp.{{H14,H14b,H15:B7,H15:B8,H15:B9,H15:B10}} and
expl.E1.loose_random.{{Chla,TSS}}.{{fstar.B2__minus__f0.B2, fstar.B1__minus__f0.B1, fstar.B1__minus__fstar.B2, fstar.B2__minus__fstar.B4_m10}}.iscore (est, lo, hi).
Reading: H14 is not supported (CIs include 0); the lower interval score of H14b is carried by the base model (B2(f*) minus B2(f0),
{lk('F08','expl.E1.loose_random.Chla.fstar.B2__minus__f0.B2.iscore',3)} for Chla and {lk('F08','expl.E1.loose_random.TSS.fstar.B2__minus__f0.B2.iscore',3)} for TSS).""")

save(fig, "F08_paired_contrasts")
