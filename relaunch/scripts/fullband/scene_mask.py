"""Shared small-component mask for the F12 scene map and the scene_map.* ledger keys (G3 S8).
Water pixels in connected components (8-connectivity) smaller than MIN_PX pixels (100 px at 20 m = 4 ha) are removed as probable water-mask false positives."""
import numpy as np
from scipy import ndimage as ndi

MIN_PX = 100


def clean_water(water, min_px=MIN_PX):
    lab, n = ndi.label(water, structure=np.ones((3, 3), int))
    sz = np.bincount(lab.ravel())
    keep = sz >= min_px
    keep[0] = False
    return keep[lab]


def stats(d, water_kept):
    """d: npz; returns dict model -> stats over the kept water pixels (same definitions as scene_map.py)."""
    out = {}
    for mk, nm in (("f0", "f0"), ("f_aug10", "fstar")):
        w = d["width_" + mk].astype(float)[water_kept]
        p = d["pred_" + mk].astype(float)[water_kept]
        out[nm] = dict(width_factor_median=float(np.median(10 ** w)), width_factor_p10=float(np.quantile(10 ** w, .1)),
                       width_factor_p90=float(np.quantile(10 ** w, .9)), width_log10_median=float(np.median(w)),
                       pred_log10_chla_median=float(np.median(p)), pred_chla_median=float(10 ** np.median(p)))
    return out
