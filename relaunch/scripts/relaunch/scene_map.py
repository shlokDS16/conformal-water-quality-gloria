"""Scene-level product: Chla map and B2 interval width for f0 and f_aug10 on a full-lake ACOLITE subscene. Run from the project root (py -3.14):
py -3.14 scripts/relaunch/scene_map.py <scene_id>  [excluded water body names via --excl]
Reads results/fullband/scene_full/<scene>_rhos.npz (scripts/relaunch/scene_acolite.py), uses the frozen src/relaunch/r4a2 code READ-ONLY.
Training T and calibration C: in situ GLORIA Chla water bodies minus the scene's water bodies (frozen protocol: 60/40 split by water body, one calibration
sample per water body, seed 0). f_aug10: 10 TRC perturbation copies of T, with the TRC pool = ACOLITE pairs of other water bodies and other scenes.
Interval B2: log10 Chla +/- q2 * sigma(x), q2 = split-conformal quantile of |y - f|/sigma on in situ C (alpha 0.1). Width = 2 q2 sigma (log10 units)."""
import sys, json, time, argparse
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from src.relaunch.r4a2 import run as R
from src.relaunch.r4a2.qmodel import TransportQ

ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("--excl", nargs="*", default=["wb2:lake constance"]); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args(); sc = a.scene.replace(":", "")
FD = ROOT / "results" / "fullband" / "scene_full"; OUT = ROOT / "results" / "relaunch_r4a2" / "figdata"
t0 = time.time()
d = np.load(FD / f"{sc}_rhos.npz")
bands = [d[f"rhos_B{k}"] for k in range(1, 7)]
Xall = np.stack(bands, -1) / np.pi                       # Rrs = rhos / pi (as in the pair extraction)
sw = d["rhos_1610"]
water = np.all(np.isfinite(Xall), -1) & np.isfinite(sw) & (sw <= 0.0215) & np.all(Xall > 0, -1)
H, W = water.shape; print("grid", H, W, "water px", int(water.sum()), flush=True)

ctx = R.get_ctx(dict(input="acolite", protocol="loose", acolite_file=str(ROOT / "results/fullband/acolite_input.csv")))
task = R.build_task(ctx, "Chla", list(a.excl), seed=a.seed)
T, C, P = task["T"], task["C"], task["P"]
assert not (set(T["wb"]) | set(C["wb"])) & set(a.excl)
assert not set(P["wb"]) & set(a.excl)
sc_orig = a.scene
assert sc_orig not in set(P["scene"]), "scene in pool"
print("T wb", len(set(T["wb"])), "rows", len(T["y"]), "C wb", len(C["y"]), "P pairs", len(P["wb"]), "P wb", len(set(P["wb"])), flush=True)
prm = R.tuned("Chla", 6); bn = task["bnames"]; yC, wbC, wbT = C["y"], C["wb"], T["wb"]
tq = TransportQ(R.K).fit(P["ins"], P["sat"], P["wb"], P["scene"])
nbT = tq.neighbours(T["X"], wbT)
models = {}
models["f0"] = R.Base(bn, prm, a.seed).fit(T["X"], T["y"], wbT)
rA = np.random.default_rng(a.seed + 13)
Xa = np.vstack([T["X"]] + [tq.perturb(T["X"], wbT, rA, nb=nbT) for _ in range(R.NAUG)])
models["f_aug10"] = R.Base(bn, prm, a.seed).fit(Xa, np.tile(T["y"], R.NAUG + 1), np.tile(wbT, R.NAUG + 1))
print("fit done", round(time.time() - t0), "s", flush=True)
for m in models.values():
    for est in (m.f_, m.s_): est.set_params(n_jobs=4)
Xw = Xall[water].astype(float)
res = {}; meta = {}
for name, m in models.items():
    q2 = R.cq(np.abs(yC - m.f(C["X"])) / m.sigma(C["X"]))
    f = m.f(Xw); s = m.sigma(Xw); width = 2 * q2 * s
    meta[name] = dict(q2=float(q2), n_cal_wb=int(len(yC)), pred_log10_chla_median=float(np.median(f)), width_log10_median=float(np.median(width)),
                      width_factor_median=float(np.median(10 ** (width))), width_factor_p10_p90=[float(np.quantile(10 ** width, .1)), float(np.quantile(10 ** width, .9))])
    for k, v in (("pred", f), ("width", width)):
        full = np.full((H, W), np.nan, np.float32); full[water] = v; res[f"{k}_{name}"] = full
    print(name, meta[name], flush=True)
iso = json.load(open(FD / f"{sc}_acolite_meta.json"))
np.savez_compressed(OUT / f"scene_map_{sc}.npz", **res, water=water, lat=d["lat"], lon=d["lon"], rhos_B3=d["rhos_B3"].astype(np.float32))
mj = dict(scene_id=a.scene, acolite=iso, excluded_water_bodies=a.excl, seed=a.seed, units="pred = log10 Chla (ug/L); width = full interval width in log10 units (2*q2*sigma); width factor = 10**width",
          alpha=R.ALPHA, n_water_px=int(water.sum()), grid=[H, W], T_wb=int(len(set(T["wb"]))), T_rows=int(len(T["y"])), C_wb=int(len(yC)), pool_pairs=int(len(P["wb"])), pool_wb=int(len(set(P["wb"]))),
          water_mask="all 6 bands finite and > 0, rhos_1610 <= 0.0215 (as in the pair extraction)", models=meta, runtime_min=round((time.time() - t0) / 60, 1),
          tuned_params_file="results/relaunch_r4a2/tuned_params.json", input_rule="Rrs = rhos_B/pi, B1-B6 (443-740 nm), per pixel (no 3x3 median)")
json.dump(mj, open(OUT / f"scene_map_{sc}_meta.json", "w"), indent=1)
print("saved", flush=True)
