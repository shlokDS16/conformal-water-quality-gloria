"""F14: robustness forest of key contrasts across settings. Plot-only figure; no numbers printed (values read from frozen CSVs)."""
import sys, os, matplotlib.ticker, matplotlib.transforms
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figB_common import *
FID = "F14"
apply()
C = COL
SET = [("loose", "ACOLITE loose", "A", "loose_random"), ("strict", "ACOLITE strict", "A", "strict_random"),
       ("region", "Region hold-out", "E", "loose_region"), ("contrib", "Contributor hold-out", "E", "loose_contrib"),
       ("devl", "Sen2Cor loose (development)", "D", "loose_random"), ("devs", "Sen2Cor strict (development)", "D", "strict_random"),
       ("aq", "AquaCorr 3-band", "Q", None)]
CON = [("H11", "H11: $\\Delta_{AC}$ of f0 (coverage loss)", "hyp", "H11", C["B2"]),
       ("H14", "H14: TRC $-$ B2 on f*", "hyp", "H14", C["TRC"]),
       ("H14b", "H14b: TRC (f*) $-$ B2 (f0)", "hyp", "H14b", C["TRC"]),
       ("E1", "B2 (f*) $-$ B2 (f0), exploratory (E1)", "e1", None, C["B2"])]
E1 = rd(os.path.join(X, "E1_attribution_expl.csv"))
def get(kind, T, s):
    _, _, src, tag = next(x for x in SET if x[0] == s[0])
    if kind[0] == "hyp":
        if src not in ("A", "D", "Q") or (src == "A" and tag not in ("loose_random", "strict_random")):
            return "nr_hold"
        root = {"A": A, "D": D, "Q": None}[src]
        h = rd(os.path.join(Q, f"hypotheses_{T}.csv") if src == "Q" else os.path.join(root, tag, f"hypotheses_{T}.csv")).set_index("hyp")
        r = h.loc[kind[1]]
        if not np.isfinite(r["est"]):
            return "nc"
        return r["est"], r["lo"], r["hi"]
    if src in ("A", "E"):
        q = E1[(E1.tag == tag) & (E1.target == T) & (E1.a == "fstar.B2") & (E1.b == "f0.B2") & (E1.metric == "iscore")]
        return (q.est.iloc[0], q.lo.iloc[0], q.hi.iloc[0])
    return "nr_e1"
ns = len(SET)
y = np.arange(ns)[::-1].astype(float)
fig, axs = plt.subplots(4, 2, figsize=(W2, 150 * MM), sharey=True)
for i, (cid, cl, kind, hk, colr) in enumerate(CON):
    for j, T in enumerate(["Chla", "TSS"]):
        ax = axs[i, j]
        ax.axvline(0, color=C["mid"], lw=0.6)
        for k, s in enumerate(SET):
            dev = s[0].startswith("dev")
            if dev:
                ax.axhspan(y[k] - 0.5, y[k] + 0.5, facecolor="none", edgecolor="#BBBBBB", hatch="////", lw=0)
            r = get((kind, hk), T, s)
            if isinstance(r, str) and r.startswith("nr"):
                msg = "not run (hold-outs descriptive)" if r == "nr_hold" else ("not run (no f0 base)" if s[0] == "aq" else "not run (no E1 on development data)")
                ax.text(0.5, y[k], msg, transform=matplotlib.transforms.blended_transform_factory(ax.transAxes, ax.transData), ha="center", va="center", fontsize=7, style="italic", color="#444444")
                continue
            if r == "nc":
                ax.text(0.5, y[k], "not computed", transform=ax.get_yaxis_transform().__class__(ax.transAxes, ax.transData) if False else matplotlib.transforms.blended_transform_factory(ax.transAxes, ax.transData), ha="center", va="center", fontsize=7, style="italic", color="#444444")
                continue
            e, lo, hi = r
            mk = {"aq": "s"}.get(s[0], "o")
            ax.plot([lo, hi], [y[k]] * 2, color=colr, lw=1.3, zorder=3)
            ax.plot(e, y[k], mk, ms=4.5, mfc=("white" if (dev or cid == "E1") else colr), mec=colr, mew=1.0, zorder=4)
        ax.set_ylim(-0.6, ns - 0.4)
        if j == 0:
            ax.set_yticks(y); ax.set_yticklabels([s[1] for s in SET])
        letter(ax, "(" + "abcdefgh"[2 * i + j] + ")")
        ax.set_title(f"{T}: {cl}" if True else "", fontsize=7, loc="right", pad=2)
        if i == 3:
            ax.set_xlabel("Estimate with 95 % CI")
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
fig.subplots_adjust(left=0.215, right=0.99, top=0.96, bottom=0.095, hspace=0.62, wspace=0.07)
caption("F14", """Robustness of the key contrasts across settings (plot only; no value is printed). Rows: (a, b) H11, the coverage loss Delta_AC of the clean base f0 when moving from in situ to Sentinel-2 input; (c, d) H14, TRC minus
split conformal on f*; (e, f) H14b, TRC on f* minus B2 on f0 (secondary, added after development); (g, h) EXPLORATORY E1 contrast, B2 on f* minus B2 on f0. Left Chla, right TSS. Within each panel, rows are
ACOLITE loose and strict protocols (R = 20), region and contributor hold-outs (R = 5; E1 contrast only; the other panels say "not run (hold-outs descriptive)" because no hypothesis test was run on the hold-outs; some groups are small),
the Sen2Cor development replicate (hatched with open markers; development data, not confirmatory) and the AquaCorr 3-band replicate (the E1 panels say "not run" where no E1 was computed: development data and AquaCorr have no E1 rows). AquaCorr H11 and H14b are shown as "not computed": the arm has no f0 base and no in situ twin,
so the estimate is empty (the earlier label "not supported" was an artefact). Coverage-point units for H11; log10 interval-score units for the other rows; negative interval-score differences favour the first-named method. 95 % CIs
are two-stage bootstrap. Open markers in (g, h) mark the exploratory contrast. Data: results/relaunch_r4a2/acolite/analysis/{loose_random,strict_random}/hypotheses_*.csv, dev_sen2cor_v0/analysis/{loose_random,strict_random}/hypotheses_*.csv,
aquacorr_acolite/analysis/aquacorr/hypotheses_*.csv, exploratory/E1_attribution_expl.csv. Ledger keys behind the plotted ACOLITE and AquaCorr points: acolite_{loose,strict}.{Chla,TSS}.hyp.{H11,H14,H14b},
aquacorr.{Chla,TSS}.hyp.{H14,H11,H14b}, expl.E1.{loose_random,strict_random,loose_region,loose_contrib}.{Chla,TSS}.fstar.B2__minus__f0.B2.iscore; the Sen2Cor development rows have no ledger key (needs ledger key if values are quoted).""")
save(fig, "F14_robustness_forest")
