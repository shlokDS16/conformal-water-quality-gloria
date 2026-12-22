"""G3 S8: project the Sentinel-2 L1C detector-footprint mask (MSK_DETFOO_B8A, 20 m, tile T32TNT) onto the scene-map grid and test the seam.
Input: results/relaunch_r4a2/figdata_g3/detfoo/MSK_DETFOO_B8A.jp2 (fetched by g3_fetch_detfoo.py, node download of one QI_DATA file) and the figdata npz (lat, lon).
Output: figdata_g3/detfoo_B8A_on_grid.npz (int8 detector id per scene-map pixel) and the profile printed below."""
import numpy as np, rasterio, os
from pyproj import Transformer
from scipy import ndimage as ndi
ROOT = r"C:\Users\Shlok\Downloads\Machine learning\Research paper"
FD = os.path.join(ROOT, "results", "relaunch_r4a2", "figdata"); G3 = os.path.join(ROOT, "results", "relaunch_r4a2", "figdata_g3")
d = np.load(os.path.join(FD, "scene_map_32TNT_2020-09-03T101559.npz"))
with rasterio.open(os.path.join(G3, "detfoo", "MSK_DETFOO_B8A.jp2")) as s:
    a = s.read(1); tr = s.transform; crs = s.crs
x, y = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(d["lon"].astype(float), d["lat"].astype(float))
col = ((x - tr.c) / tr.a).astype(int); row = ((y - tr.f) / tr.e).astype(int)
ok = (col >= 0) & (col < a.shape[1]) & (row >= 0) & (row < a.shape[0])
det = np.zeros(d["lon"].shape, np.int8); det[ok] = a[row[ok], col[ok]]
np.savez_compressed(os.path.join(G3, "detfoo_B8A_on_grid.npz"), det=det)
w = d["water"]; p = d["pred_f0"].astype(float)
lab, n = ndi.label(w); big = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
inner = ndi.distance_transform_edt(big) > 40            # open lake only: more than 40 px (800 m) from the shore
A = det == 4; B = det == 5
sd = np.where(B, ndi.distance_transform_edt(B), np.where(A, -ndi.distance_transform_edt(A), np.nan))  # signed distance to the 4|5 edge, px
print("detector ids on water px:", {int(k): int(((det == k) & w).sum()) for k in np.unique(det[w])})
print("median predicted log10 Chla (f0), open lake, by signed distance to detector 4|5 edge (px of 20 m; negative = detector 4)")
for lo, hi in [(-60, -40), (-40, -20), (-20, -8), (-8, 0), (0, 8), (8, 20), (20, 40), (40, 60)]:
    m = inner & (sd > lo) & (sd <= hi); print(f"  ({lo:>4},{hi:>3}] n={m.sum():6d} median={np.nanmedian(p[m]):.3f}")
