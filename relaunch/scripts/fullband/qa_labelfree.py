"""Label-free QA of fullband_pixels.csv (no in situ reflectance, no WQ labels used). Prints a text report."""
import numpy as np, pandas as pd
from scipy.stats import spearmanr
R = r"C:\Users\Shlok\Downloads\Machine learning\Research paper"
f = pd.read_csv(R + r"\results\fullband\fullband_pixels.csv")
print("rows", len(f), "scenes", f.scene_id.nunique()); print(f.status.value_counts().to_string())
ok = f[f.status == "ok"].copy()
print("\n-- geometry --")
print("dist_m quantiles", ok.dist_m.quantile([0, .5, .9, 1]).round(1).tolist())
print("n_finite dist", ok.n_finite.value_counts().sort_index().to_dict()); print("n_valid dist", ok.n_valid.value_counts().sort_index().to_dict())
print("mgrs match scene tile:", (ok.acolite_mgrs.astype(str).str.replace("T", "", n=1) == ok.scene_id.str.split("_").str[0].str[-5:]).mean() if "acolite_mgrs" in ok else "n/a")
for c in ["Rrs_B8A_m3", "Rrs_B8A_m3w", "rhos_1610_m3", "aot550"]:
    print(c, ok[c].quantile([.1, .5, .9]).round(5).tolist(), "frac B8A<0.01:", (ok.Rrs_B8A_m3 < 0.01).mean().round(3) if c == "Rrs_B8A_m3" else "")
print("\n-- spectral shape (medians over rows) --")
for b in ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A"]:
    print(b, ok[f"Rrs_{b}_m3"].median().round(5), "L2W", ok[f"RrsL2W_{b}_m3"].median())
print("B5/B4 median", (ok.Rrs_B5_m3 / ok.Rrs_B4_m3).median().round(3), "B6/B4", (ok.Rrs_B6_m3 / ok.Rrs_B4_m3).median().round(3))
print("neg B4 frac", (ok.Rrs_B4_m3 < 0).mean().round(3), "neg B2", (ok.Rrs_B2_m3 < 0).mean().round(3))
print("\n-- vs AquaCorr (satellite vs satellite) --")
a = pd.read_parquet(R + r"\data\raw\satellite\aquacorr_global\aquacorr_s2_columns.parquet")
a = a[a.source.astype(str).str.contains("GLORIA")].copy(); a["GLORIA_ID"] = a.site_id.str.replace("GLORIA_", "", regex=False)
a["g560"] = a.rrs_560_median.where(a.rrs_560_median.notna(), a.rrs_559_median)
pt = pd.read_csv(R + r"\results\relaunch_pilot_v0\pair_table_v0.csv")
pt = pt[["GLORIA_ID", "acq", "sat_msi_B1", "sat_msi_B2", "sat_msi_B3", "sat_msi_B4", "sat_msi_B5", "sat_msi_B6", "Latitude", "Longitude"]]
ok = ok.merge(pt, on="GLORIA_ID", how="left")
m = ok.merge(a[["GLORIA_ID", "date_satellite", "sensor", "passed_qc", "rrs_492_median", "g560", "rrs_665_median", "rrs_864_median"]], on="GLORIA_ID", how="inner")
m = m[m.date_satellite.astype(str).str[:10] == m.isodate.astype(str).str[:10]]
print("matched AquaCorr rows (same site, same date):", len(m), "passed_qc", int(m.passed_qc.sum()))
for ours, th in [("B2", "rrs_492_median"), ("B3", "g560"), ("B4", "rrs_665_median"), ("B8A", "rrs_864_median")]:
    x = m[(m[th] > 0) & (m[f"Rrs_{ours}_m3"] > 0)]
    if len(x) < 3: print(ours, "n<3", len(x)); continue
    ratio = (x[th] / np.pi) / x[f"Rrs_{ours}_m3"]
    print(ours, "n", len(x), "median AquaCorr/ours", ratio.median().round(3), "IQR", ratio.quantile([.25, .75]).round(3).tolist(), "spearman", round(spearmanr(x[th], x[f'Rrs_{ours}_m3'])[0], 3))
print("\n-- vs Sen2Cor L2A pair_table (satellite) --")
for k in ["B1", "B2", "B3", "B4", "B5", "B6"]:
    x = ok[(ok[f"sat_msi_{k}"] > 0) & (ok[f"Rrs_{k}_m3"] > 0)]
    if len(x) < 3: print(k, "n<3"); continue
    r = x[f"sat_msi_{k}"] / x[f"Rrs_{k}_m3"]
    print(k, "n", len(x), "median Sen2Cor/ours", r.median().round(3), "IQR", r.quantile([.25, .75]).round(3).tolist(), "spearman", round(spearmanr(x[f'sat_msi_{k}'], x[f'Rrs_{k}_m3'])[0], 3))
