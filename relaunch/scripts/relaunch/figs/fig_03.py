"""F3 schematic: data roles T, C, P, test and the two entry points of a transported residual. No data (diagram).
Definitions: research/relaunch/R4A2_BUILD.md s.1-3; src/relaunch/r4a2/run.py build_task."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import style as S
from style import COL
S.apply()
fig, ax = plt.subplots(figsize=(S.W2, 3.7))
ax.set_xlim(0, 100); ax.set_ylim(0, 60); ax.axis("off")
def box(x, y, w, h, title, body, c, fc="#FFFFFF"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.0", fc=fc, ec=c, lw=0.9))
    ax.text(x + 1.0, y + h - 1.2, title, ha="left", va="top", fontsize=7.5, fontweight="bold", color=COL["ink"])
    ax.text(x + 1.0, y + h - 4.6, body, ha="left", va="top", fontsize=7, linespacing=1.25)
def arr(x0, y0, x1, y1, dashed=False):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.7, color=COL["ink"], mutation_scale=7, shrinkA=0, shrinkB=0, ls="--" if dashed else "-"))
def ln(xs, ys): ax.plot(xs, ys, color=COL["ink"], lw=0.7, solid_capstyle="butt")
box(1, 45, 24, 13.5, "T  training", "GLORIA in situ spectra\nwith labels; water bodies\nnot in the test set", COL["T"])
box(1, 23, 24, 14.5, "P  pool", "match-ups: in situ and\nACOLITE spectra, no labels;\nother water bodies, other scenes", COL["P"])
box(1, 1, 24, 14.5, "C  calibration", "GLORIA in situ spectra\nwith labels; one sample\nper water body", COL["C"])
box(29, 21, 22, 18, "Transported residual", "r = ln(satellite) minus\nln(in situ), drawn from the\nK = 10 nearest pool pairs\n(in situ spectrum, one per\nscene; own water body\nexcluded)", COL["ink"], fc="#F4F4F4")
box(56, 43, 24, 15.5, "Entry 1: training set", "add 10 perturbed copies\nof T (one draw of r each),\nrefit f (noise-aware base\nf*); then split conformal", COL["B2"])
box(56, 1, 24, 15.5, "Entry 2: calibration scores", "shift each C spectrum by\none draw of r before\nscoring (TRC); base f0\nor f*", COL["TRC"])
box(84, 19, 15, 22, "Test", "held-out water\nbodies: ACOLITE\nspectra as input,\nlabels from\nin situ", COL["test"])
arr(25, 51.5, 56, 51.5)  # T -> Entry 1
arr(25, 8.5, 56, 8.5)                      # C -> Entry 2
arr(25, 30, 29, 30)                        # P -> Q
ln([51, 61], [34, 34]); arr(61, 34, 61, 43)   # Q -> Entry 1
ln([51, 61], [26, 26]); arr(61, 26, 61, 16.5) # Q -> Entry 2
ln([80, 91.5], [50, 50]); arr(91.5, 50, 91.5, 41)
ln([80, 91.5], [9, 9]); arr(91.5, 9, 91.5, 19)
fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
S.save(fig, "F03_roles_schematic")
