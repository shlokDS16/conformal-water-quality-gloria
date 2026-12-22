"""Assert every text object in every RSE figure is >= 7 pt at printed size.
Runs each fig_*.py with style.save patched: before saving, draws the figure, measures the figure width in mm and every visible
Text (ticks, labels, legends, annotations, panel letters, colorbar) in pt, and applies scale = printed width / figure width.
Printed width = \\linewidth = 166.0 mm (main.log \\textwidth 472.316 pt; all 14 figures use \\figfile -> width=\\linewidth)."""
import sys, runpy, glob, os, io, contextlib
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import matplotlib
matplotlib.use("Agg")
import matplotlib.text as mtext
import style as S
PRINT_MM, MIN_PT = 166.0, 7.0
_orig = S.save
rows = []
def patched(fig, name):
    fig.canvas.draw()
    w_mm = fig.get_figwidth() * 25.4
    scale = PRINT_MM / w_mm
    mn, who = 1e9, ""
    for t in fig.findobj(mtext.Text):
        s = t.get_text().strip()
        if not s or not t.get_visible():
            continue
        sz = t.get_fontsize() * scale
        if sz < mn:
            mn, who = sz, s[:40].replace("\n", " ")
    rows.append((name, w_mm, scale, mn, who))
    _orig(fig, name)
S.save = patched
only = sys.argv[1:]
files = sorted(glob.glob(str(HERE / "fig_*.py")))
for f in files:
    tag = Path(f).stem[4:]
    if only and tag not in only:
        continue
    os.chdir(HERE)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            runpy.run_path(f, run_name="__main__")
    except Exception as e:
        print("ERROR", f, repr(e)); rows.append((tag, 0, 0, 0, "ERROR"))
bad = 0
for name, w, sc, mn, who in rows:
    ok = mn >= MIN_PT - 1e-6 and abs(w - PRINT_MM) < 0.3
    bad += (not ok)
    print(f"{'ok  ' if ok else 'FAIL'} {name:34s} width {w:6.1f} mm scale {sc:.3f} min {mn:5.2f} pt  ({who})")
print(f"{len(rows) - bad}/{len(rows)} figures at >= {MIN_PT} pt, scale 1.0")
sys.exit(1 if bad else 0)
