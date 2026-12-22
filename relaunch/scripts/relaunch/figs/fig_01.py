"""F1 study area. Data: results/relaunch_r4a2/figdata/site_coords.csv. Basemap: cartopy with Natural Earth 50m coastline (cached offline)."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import pandas as pd, numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs, cartopy.feature as cfeature
import style as S
from style import COL
S.apply()
d = pd.read_csv(S.ROOT / "results/relaunch_r4a2/figdata/site_coords.csv")
aq = d[d.role == "AquaCorr cluster"]; pr = d[d.role == "confirmatory pair"]; na = d[d.role.str.startswith("pair, not")]
fig, axs = plt.subplots(1, 2, figsize=(S.W2, 2.5), subplot_kw=dict(projection=ccrs.Robinson()))
proj = ccrs.PlateCarree()
for ax, tgt, lab in zip(axs, ["Chla", "TSS"], ["(a) Chla", "(b) TSS"]):
    ax.set_global(); ax.set_extent([-180, 180, -58, 85], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND.with_scale("110m"), facecolor="#F0F0F0", edgecolor="none")
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.3, edgecolor="#777777")
    ax.spines["geo"].set_linewidth(0.4)
    a = aq[aq.target_availability == tgt]
    ax.scatter(a.lon, a.lat, s=1.5, c="#999999", alpha=0.6, linewidths=0, transform=proj, label="AquaCorr cluster", rasterized=True)
    ax.scatter(na.lon, na.lat, s=14, facecolors="none", edgecolors=COL["ink"], linewidths=0.5, marker="o", transform=proj, label="pair water body, not analysed")
    nl = pr["n_loose_chla" if tgt == "Chla" else "n_loose_tss"]
    p = pr[nl > 0]
    ax.scatter(p.lon, p.lat, s=14 + 3 * np.sqrt(nl[nl > 0].values), c="#000000", edgecolors="white", linewidths=0.3, marker="^", transform=proj, label="confirmatory pair water body", zorder=5)
    ax.text(0.0, 1.02, lab.split()[0], transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")
    n_p = int((nl > 0).sum()); n_a = len(a)
    ax.text(0.09, 1.02, f"{tgt}: {n_p} pair water bodies, {n_a:,} AquaCorr clusters", transform=ax.transAxes, fontsize=7.5, va="bottom")
    S.register_unkeyed("F01", f"{tgt} confirmatory pair WB (n_loose>0) / AquaCorr clusters", f"{n_p} / {n_a}")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, fontsize=7, markerscale=1.6, handletextpad=0.3, columnspacing=1.5)
fig.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.10, wspace=0.03)
S.save(fig, "F01_study_area")
print("pair", len(pr), "not analysed", len(na), "aq", len(aq))
