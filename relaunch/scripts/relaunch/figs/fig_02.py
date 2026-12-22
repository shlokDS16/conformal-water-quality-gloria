"""F2 match-up flow. Data: results/relaunch_r4a2/figdata/flow_counts.csv (all counts read from it)."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import pandas as pd, numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import style as S
from style import COL
S.apply()
f = pd.read_csv(S.ROOT / "results/relaunch_r4a2/figdata/flow_counts.csv").set_index("step")
def g(step, col):
    v = f.loc[step, col]
    S.register_unkeyed("F02", f"flow_counts {step}.{col}", int(v))
    return f"{int(v):,}"
fig, ax = plt.subplots(figsize=(S.W15, 5.4))
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
def box(x, y, w, h, txt, fc="#FFFFFF", ec=COL["ink"], ls="-", fs=7):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fc, ec=ec, lw=0.6, ls=ls))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, linespacing=1.25)
def arrow(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.6, color=COL["ink"], mutation_scale=6, shrinkA=0, shrinkB=0))
def line(xs, ys):
    ax.plot(xs, ys, color=COL["ink"], lw=0.6, solid_capstyle="butt")
LX, LW, RX, RW, H = 1, 52, 58, 41, 9.5
ys = [88, 74, 60, 46, 32]
main = [
    f"Scene queue, all passes\n{g('S0','scenes')} scenes, {g('S0','rows')} pair rows",
    f"Confirmatory scenes (passes 1, 2), extracted\n{g('S4','scenes')} scenes, {g('P0','rows')} pair rows",
    f"At least 5 of 9 water pixels\n{g('P1','scenes')} scenes, {g('P1','rows')} rows, {g('P1','water_bodies')} water bodies",
    f"Time lag 24 h or less (loose-valid)\n{g('P3','scenes')} scenes, {g('P3','rows')} rows, {g('P3','water_bodies')} water bodies",
    f"All 12 bands positive (loose protocol)\n{g('A1','scenes')} scenes, {g('A1','rows')} rows, {g('A1','water_bodies')} water bodies",
]
excl = [
    f"Not run: 1 scene without a CDSE product\nand {g('S2','excluded_vs_previous')} scenes of pass 3 (deferred)",
    None,
    f"{g('P1','excluded_vs_previous')} rows with fewer than\n5 water pixels",
    f"{g('P2','excluded_vs_previous')} row with a lag above 24 h",
    f"{g('A1','excluded_vs_previous')} rows with a non-positive band",
]
for i, (y, t, e) in enumerate(zip(ys, main, excl)):
    box(LX, y, LW, H, t, fc="#F4F4F4")
    if i: arrow(LX + LW / 2, ys[i - 1], LX + LW / 2, y + H)
    if e:
        box(RX, y + 0.7, RW, H - 1.4, e, ec="#888888", ls="--")
        line([LX + LW, RX], [y + H / 2, y + H / 2])
# strict branch box
box(RX, 17.5, RW, 11, f"Strict subset (lag 3 h or less, 9 of 9 pixels)\n{g('A2','scenes')} scenes, {g('A2','rows')} rows, {g('A2','water_bodies')} water bodies\n({g('P4','excluded_vs_previous')} loose-valid rows removed)", fc="#F4F4F4")
line([LX + LW * 0.92, LX + LW * 0.92], [ys[4], 23.0]); arrow(LX + LW * 0.92, 23.0, RX, 23.0)
cw = 23; xs = [1, 26, 51.5, 76.5]
fin = [("Loose, Chla", "A1-Chla", COL["B2"]), ("Loose, TSS", "A1-TSS", COL["B2"]),
       ("Strict, Chla", "A2-Chla", COL["TRC"]), ("Strict, TSS", "A2-TSS", COL["TRC"])]
for x, (n, st, c) in zip(xs, fin):
    box(x, 0.5, cw, 11.5, f"{n}\n{g(st,'scenes')} scenes\n{g(st,'rows')} rows\n{g(st,'water_bodies')} water bodies", ec=c)
# loose bracket
line([LX + LW * 0.5, LX + LW * 0.5], [ys[4], 19.5]); line([xs[0] + cw / 2, xs[1] + cw / 2], [19.5, 19.5])
arrow(xs[0] + cw / 2, 19.5, xs[0] + cw / 2, 12.0); arrow(xs[1] + cw / 2, 19.5, xs[1] + cw / 2, 12.0)
# strict bracket
line([RX + RW / 2, RX + RW / 2], [17.5, 15.5]); line([xs[2] + cw / 2, xs[3] + cw / 2], [15.5, 15.5])
arrow(xs[2] + cw / 2, 15.5, xs[2] + cw / 2, 12.0); arrow(xs[3] + cw / 2, 15.5, xs[3] + cw / 2, 12.0)
fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
S.save(fig, "F02_matchup_flow")
