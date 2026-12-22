import sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
R = Path(__file__).resolve().parents[2]; D = R / "results/relaunch_r4a2/figdata"; sc = sys.argv[1].replace(":", "")
d = np.load(D / f"scene_map_{sc}.npz")
fig, ax = plt.subplots(2, 3, figsize=(15, 8))
w = d["water"]; rows = np.where(w.any(1))[0]; cols = np.where(w.any(0))[0]; sl = (slice(rows.min(), rows.max() + 1), slice(cols.min(), cols.max() + 1))
items = [("rhos B3 (all px)", d["rhos_B3"], "gray", None), ("pred log10 Chla f0", d["pred_f0"], "viridis", None), ("pred log10 Chla f_aug10", d["pred_f_aug10"], "viridis", None),
         ("water mask", w.astype(float), "Blues", None), ("width log10 f0", d["width_f0"], "magma", None), ("width log10 f_aug10", d["width_f_aug10"], "magma", None)]
for a, (t, z, cm, _) in zip(ax.ravel(), items):
    z = z[sl] if t != "rhos B3 (all px)" else z
    lo, hi = np.nanpercentile(z, [2, 98]); im = a.imshow(z, cmap=cm, vmin=lo, vmax=hi); a.set_title(t, fontsize=9); plt.colorbar(im, ax=a, shrink=.7); a.axis("off")
plt.tight_layout(); plt.savefig(D / f"scene_map_{sc}_quicklook.png", dpi=80)
for k in ("pred_f0", "pred_f_aug10", "width_f0", "width_f_aug10"):
    z = d[k][w]; print(k, np.round(np.nanpercentile(z, [1, 50, 99]), 3), "nan in water", int(np.isnan(z).sum()))
print("lat", np.nanmin(d["lat"]), np.nanmax(d["lat"]), "lon", np.nanmin(d["lon"]), np.nanmax(d["lon"]))
