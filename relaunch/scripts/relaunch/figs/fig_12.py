"""F12: Lake Constance scene map (descriptive, not validated). 32TNT 2020-09-03, ACOLITE 20 m, frozen f0 and f* = f_aug10, B2 interval."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figB_common import *
FID = "F12"
apply()
stem = os.path.join(FD, "scene_map_32TNT_2020-09-03T101559")
d = np.load(stem + ".npz")
meta = json.load(open(stem + "_meta.json"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "fullband"))
import scene_mask as SM
water = SM.clean_water(d["water"])            # G3 S8: components below SM.MIN_PX pixels (4 ha at 20 m) removed
n_removed = int(d["water"].sum() - water.sum())
det = np.load(os.path.join(R, "figdata_g3", "detfoo_B8A_on_grid.npz"))["det"]   # L1C detector footprint (MSK_DETFOO_B8A) on the map grid
rows = np.where(water.any(1))[0]; cols = np.where(water.any(0))[0]
r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
pad = 20
r0, c0 = max(0, r0 - pad), max(0, c0 - pad); r1, c1 = min(water.shape[0], r1 + pad), min(water.shape[1], c1 + pad)
sl = (slice(r0, r1), slice(c0, c1))
P = {"f0": d["pred_f0"][sl].astype(float), "f*": d["pred_f_aug10"][sl].astype(float)}
Wd = {"f0": d["width_f0"][sl].astype(float), "f*": d["width_f_aug10"][sl].astype(float)}
for D_ in (P, Wd):
    for k in D_: D_[k][~water[sl]] = np.nan
def rng(D_):
    v = np.concatenate([x[np.isfinite(x)] for x in D_.values()])
    return np.percentile(v, 1), np.percentile(v, 99)
pr, wr = rng(P), rng(Wd)
h, w = P["f0"].shape
LON = d["lon"][sl].astype(float); LAT = d["lat"][sl].astype(float); DET = det[sl]
lon_t = [9.2, 9.4, 9.6]; lat_t = [47.5, 47.6, 47.7, 47.8]
def edge_ticks(arr, vals, line, axis):
    """pixel positions where the coordinate field crosses vals along the last row (axis 'x') or first column (axis 'y')."""
    v = arr[-1, :] if axis == "x" else arr[:, 0]
    return [(float(np.interp(t, v if v[-1] > v[0] else v[::-1], np.arange(len(v)) if v[-1] > v[0] else np.arange(len(v))[::-1])), t) for t in vals]
xt = edge_ticks(LON, lon_t, None, "x"); yt = edge_ticks(LAT, lat_t, None, "y")
pw = 0.425 * W2
fig = plt.figure(figsize=(W2, 2 * pw * h / w + 14 * MM))
bot = 0.045; lef = 0.075
gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.045], wspace=0.02, hspace=0.03, left=lef, right=0.925, top=0.995, bottom=bot)
cm_p = plt.get_cmap("viridis").copy(); cm_w = plt.get_cmap("magma").copy()
specs = [(P, pr, cm_p, "log$_{10}$ Chla (mg m$^{-3}$)", ["(a)", "(b)"]), (Wd, wr, cm_w, "log$_{10}$ interval width (B2)", ["(c)", "(d)"])]
for r, (D_, (lo, hi), cm, cl, L) in enumerate(specs):
    for c, (k, nm) in enumerate([("f0", "f0, clean in situ model"), ("f*", "f*, trained on match-up residuals")]):
        ax = fig.add_subplot(gs[r, c])
        im = ax.imshow(D_[k], cmap=cm, vmin=lo, vmax=hi, interpolation="nearest")
        ax.contour(LON, levels=lon_t, colors="0.4", linewidths=0.3, alpha=0.7)
        ax.contour(LAT, levels=lat_t, colors="0.4", linewidths=0.3, alpha=0.7)
        if r == 0:
            ax.contour((DET >= 5).astype(float), levels=[0.5], colors="#D55E00", linewidths=0.6, linestyles="dashed")
        for s_ in ax.spines.values(): s_.set_visible(False)
        ax.set_xlim(-0.5, w - 0.5); ax.set_ylim(h - 0.5, -0.5)
        if r == 1:
            ax.set_xticks([x for x, _ in xt]); ax.set_xticklabels([f"{t:.1f}$^\\circ$E" for _, t in xt]); ax.tick_params(axis="x", length=2, pad=1.5)
        else:
            ax.set_xticks([])
        if c == 0:
            ax.set_yticks([y for y, _ in yt]); ax.set_yticklabels([f"{t:.1f}$^\\circ$N" for _, t in yt]); ax.tick_params(axis="y", length=2, pad=1.5)
        else:
            ax.set_yticks([])
        ax.text(0.0, 1.0, L[c], transform=ax.transAxes, va="top", ha="left", fontsize=9, fontweight="bold", bbox=dict(fc="white", ec="none", pad=1.0, alpha=0.85))
        ax.text(0.075, 0.995, nm, transform=ax.transAxes, va="top", ha="left", fontsize=7, bbox=dict(fc="white", ec="none", pad=1.0, alpha=0.85))
        if r == 1 and c == 0:
            px = 5000 / 20  # 5 km at 20 m
            ax.plot([w * 0.03, w * 0.03 + px], [h * 0.95] * 2, color="k", lw=1.5, solid_capstyle="butt")
            ax.text(w * 0.03 + px / 2, h * 0.935, "5 km", ha="center", va="bottom", fontsize=7)
        if r == 0 and c == 1:
            ax.plot([w * 0.50, w * 0.54], [h * 0.945] * 2, color="#D55E00", lw=0.8, ls=(0, (4, 3)))
            ax.text(w * 0.545, h * 0.945, "L1C detector 4|5 edge", va="center", ha="left", fontsize=7, bbox=dict(fc="white", ec="none", pad=0.8, alpha=0.85))
    cax = fig.add_subplot(gs[r, 2])
    cb = fig.colorbar(im, cax=cax); cb.set_label(cl, fontsize=7); cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=7, width=0.5)
v_f0 = lk("F12", "scene_map.f0.width_factor_median", 1); v_fs = lk("F12", "scene_map.fstar.width_factor_median", 1)
n_px = int(float(lk("F12", "scene_map.n_water_px", 0))); n_all = int(float(lk("F12", "scene_map.n_water_px_all", 0)))
assert n_px == int(water.sum()) and n_all == int(d["water"].sum())
mp = int(float(lk("F12", "scene_map.min_component_px", 0)))
caption("F12", f"""Lake Constance, Sentinel-2B tile 32TNT, 3 September 2020 (ACOLITE dark-spectrum fitting, 20 m, box 47.45 to 47.85 N and 9.0 to 9.8 E, cropped; {n_px:,} water pixels). DESCRIPTIVE ONLY: this
scene has no Chla labels (its 42 match-up pairs are TSS only), so the maps are not validated against in situ Chla. Rows: (a, b) predicted log10 Chla, (c, d) log10 width of the 90 %
B2 split-conformal interval; left f0 (clean in situ model), right f* (f_aug10, trained with transported match-up residuals). Each row shares one colour scale between f0 and f*
(1st to 99th percentile of the pooled values). The image follows the UTM pixel grid; the scale bar is 5 km and the grey lines are a 0.1 degree graticule (ticks on the left and bottom edges). Water pixels are those with all six bands finite and positive and a 1610 nm surface reflectance of at most 0.0215; connected water
components (8-connectivity) smaller than {mp} pixels (4 ha at 20 m) are then removed as probable water-mask false positives ({n_all:,} water pixels before and {n_px:,} after, {n_all - n_px:,} removed). The lake itself is excluded from training, calibration and the residual pool (leave-water-body-out). Median interval width factor
(10 to the power of the width; over the pixels shown): {v_f0} for f0 and {v_fs} for f*. What the arrays show: in both models a straight-edged boundary crosses the eastern basin (clear in a and b). It coincides with the edge between detectors 4 and 5 of the Level-1C detector footprint of tile 32TNT (dashed orange line in a and b; MSK_DETFOO_B8A, projected onto the map grid): in the open lake (more than 800 m from the shore) the median predicted log10 Chla of f0 is 0.17 to 0.18 within 40 pixels on the detector 4 side and 0.22 to 0.24 on the detector 5 side. The step is therefore a property of the input reflectance in one detector footprint (the physical cause was not tested), not of the models. In f0 the predictions and especially the interval widths are speckled pixel by pixel across the eastern basin, with curved bands of high width, whereas f* gives smoother maps with a narrower range of widths; the same boundary remains visible in f* at lower contrast. Widths are largest at the shores, in bays and in small inland waters, and smallest in the open eastern basin. The shared colour scales clip the 1 % tails. Data: results/relaunch_r4a2/figdata/scene_map_32TNT_2020-09-03T101559.npz and
_meta.json, results/relaunch_r4a2/figdata_g3/detfoo_B8A_on_grid.npz. The model was fitted once (rep 0, fold 0 convention); the medians are ledger keys scene_map.*.""")
save(fig, "F12_scene_map")
