"""Fig. 12: Sentinel-2 match-up test (double column), pre-registration Amendment 6, window +-24 h, descriptive.

(a) Sentinel-2 Level-2A remote-sensing reflectance (Sen2Cor, rho / pi) against the in situ simulated MSI reflectance of
    the same 91 samples, bands B2 to B5, log-log with the 1:1 line. The satellite columns of
    results/satellite_v1/matchups_w24.csv are named msi_B*; the in situ simulated values are the msi_B* columns of
    data/processed/gloria.parquet, joined on GLORIA_ID.
(b) Water-body-averaged coverage at alpha = 0.10 by arm (R in situ simulated input, A satellite input, C satellite
    recalibration) and target; split conformal (circle) and CQR (square); whiskers 2.5th to 97.5th percentile over model
    seeds (R, A) or random partitions of the water bodies (C). Nominal 0.90 and the 0.88 tolerance as grey lines.
(c) Median multiplicative interval width, logarithmic axis, same encoding.
Chl-a has no arm C (six water bodies). Data: results/satellite_v1/summary_w24.csv.
Run: python -m src.figures.fig_satellite [--outdir figures/_preview]
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from . import resultsio as R
from . import style as S

NAME = "fig_satellite"
RES = S.ROOT / "results" / "satellite_v1"
ARM_COLOR = {"R": S.OKABE_ITO["green"], "A": S.OKABE_ITO["vermillion"], "C": S.OKABE_ITO["blue"]}
ARM_LABEL = {"R": "R, in situ simulated input", "A": "A, satellite input", "C": "C, satellite recalibration"}
METH = {"split_gsub": ("o", "Split conformal"), "cqr_gsub": ("s", "CQR")}
BANDS = [("B2", "B02"), ("B3", "B03"), ("B4", "B04"), ("B5", "B05")]
BAND_NM = {"B2": "B2 (490 nm)", "B3": "B3 (560 nm)", "B4": "B4 (665 nm)", "B5": "B5 (705 nm)"}
BAND_MARK = ["o", "s", "^", "D"]


def main() -> None:
    args = R.cli(__doc__)
    S.apply()
    V = pd.read_csv(RES / "summary_w24.csv").set_index("key")["value"]
    m = pd.read_csv(RES / "matchups_w24.csv")
    g = S.load_gloria(["GLORIA_ID"] + [f"msi_B{i}" for i in range(2, 6)])
    j = m.merge(g, on="GLORIA_ID", suffixes=("_sat", "_situ"))
    assert len(j) == len(m)

    fig = plt.figure(figsize=(S.DOUBLE_COL, 3.35))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.15, 1.15], left=0.095, right=0.995, top=0.915, bottom=0.30, wspace=0.34)
    # ---- (a) reflectance scatter
    ax = fig.add_subplot(gs[0])
    lo, hi = 5e-4, 1.2e-1
    ax.plot([lo, hi], [lo, hi], color=S.GREY, linewidth=0.9, zorder=0)
    for k, (b, _) in enumerate(BANDS):
        c = S.CATEGORICAL[k]
        ax.plot(j[f"msi_{b}_situ"], j[f"msi_{b}_sat"], BAND_MARK[k], color=c, markersize=3.4, markeredgewidth=0.4,
                markeredgecolor=S.INK, alpha=0.85, linestyle="none", label=BAND_NM[b])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(r"In situ simulated $R_\mathrm{rs}$ (sr$^{-1}$)")
    ax.set_ylabel(r"Sentinel-2 $R_\mathrm{rs}$ (sr$^{-1}$)")
    ax.legend(loc="lower right", fontsize=S.SIZE_LEGEND, handletextpad=0.2, borderaxespad=0.1, labelspacing=0.25)
    ax.text(0.04, 0.95, "1:1", transform=ax.transAxes, color=S.GREY, fontsize=S.SIZE_LEGEND, va="top")
    S.panel_letter(ax, "a", x=-0.02, y=1.02)

    # ---- (b), (c) coverage and width by arm, target and method
    targets = ["Chla", "TSS", "aCDOM440", "Secchi_depth"]
    xt = {t: i for i, t in enumerate(targets)}
    off = {("R", "split_gsub"): -0.30, ("R", "cqr_gsub"): -0.18, ("A", "split_gsub"): -0.06, ("A", "cqr_gsub"): 0.06,
           ("C", "split_gsub"): 0.18, ("C", "cqr_gsub"): 0.30}
    axb, axc = fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
    for t in targets:
        for arm in "RAC":
            for meth, (mk, _) in METH.items():
                key = f"sat.w24.{t}.{arm}.{meth}.a0.10."
                if key + "cov_wb.mean" not in V.index:
                    continue
                x = xt[t] + off[(arm, meth)]
                cv, lo_, hi_ = V[key + "cov_wb.mean"], V[key + "cov_wb.p025"], V[key + "cov_wb.p975"]
                axb.errorbar(x, cv, yerr=[[cv - lo_], [hi_ - cv]], fmt=mk, color=ARM_COLOR[arm], ecolor=ARM_COLOR[arm],
                             elinewidth=0.8, capsize=1.2, **R.MARKER_KW)
                w, wl, wh = V[key + "width_wb.mean"], V[key + "width_wb.p025"], V[key + "width_wb.p975"]
                axc.errorbar(x, w, yerr=[[w - wl], [wh - w]], fmt=mk, color=ARM_COLOR[arm], ecolor=ARM_COLOR[arm],
                             elinewidth=0.8, capsize=1.2, **R.MARKER_KW)
    R.nominal_line(axb, 0.10)
    axb.set_ylim(0.38, 1.03)
    axb.set_ylabel("Water-body-averaged coverage")
    axc.set_yscale("log")
    axc.set_ylim(3, 4e3)
    axc.set_ylabel("Median width factor")
    for a_, letter in ((axb, "b"), (axc, "c")):
        a_.set_xticks(range(4))
        a_.set_xticklabels([S.TARGET_SHORT[t].replace("(440)", "") for t in targets], rotation=25, ha="right")
        a_.set_xlim(-0.55, 3.55)
        a_.grid(True, axis="y")
        S.panel_letter(a_, letter, x=-0.02, y=1.02)

    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    plain = FuncFormatter(lambda v, _: f"{v:g}")
    for axis, ticks in ((ax.xaxis, [1e-3, 1e-2, 1e-1]), (ax.yaxis, [1e-3, 1e-2, 1e-1]), (axc.yaxis, [10, 100, 1000])):
        axis.set_major_locator(FixedLocator(ticks))
        axis.set_major_formatter(plain)
        axis.set_minor_locator(NullLocator())
    handles = [Line2D([], [], marker="o", color=ARM_COLOR[a], linestyle="none", label=ARM_LABEL[a], **R.MARKER_KW) for a in "RAC"]
    handles += [Line2D([], [], marker=mk, color=S.GREY, linestyle="none", label=lab, **R.MARKER_KW) for mk, lab in METH.values()]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.58, 0.0), handletextpad=0.3, columnspacing=1.2,
               fontsize=S.SIZE_LEGEND)
    S.save(fig, NAME, R.outdir_of(args))


if __name__ == "__main__":
    main()
