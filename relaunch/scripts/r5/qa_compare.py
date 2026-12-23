"""Satellite-vs-satellite QA: C2RCC vs ACOLITE Rrs on the same GLORIA rows. No in situ, no label."""
import pandas as pd, numpy as np
from scipy.stats import spearmanr
ac = pd.read_csv("results/fullband/fullband_pixels.csv")
c = pd.concat([pd.read_csv(f"results/r5_qa/c2rcc_{t}.csv") for t in ("32TNT", "31UCR")])
m = c.merge(ac, on=["GLORIA_ID", "scene_id"], suffixes=("_c", "_a"))
m = m[(m.status_c == "ok") & (m.status_a == "ok")]
out = ["| scene | band | n pairs | median C2RCC/ACOLITE | IQR of ratio | Spearman rho | median C2RCC | median ACOLITE |", "|---|---|---|---|---|---|---|---|"]
for sc, g in list(m.groupby("scene_id")) + [("all", m)]:
    for b in range(1, 7):
        x = g[f"c2rcc_B{b}"]; y = g[f"Rrs_B{b}_m3w"]; k = x.notna() & y.notna() & (x > 0) & (y > 0)
        if k.sum() < 3: out.append(f"| {sc} | B{b} | {k.sum()} | NA | NA | NA | NA | NA |"); continue
        r = (x[k] / y[k]); rho = spearmanr(x[k], y[k])[0] if (x[k].nunique() > 1 and y[k].nunique() > 1) else np.nan
        out.append(f"| {sc} | B{b} | {k.sum()} | {r.median():.3f} | {r.quantile(.25):.2f}-{r.quantile(.75):.2f} | {rho:.3f} | {x[k].median():.5f} | {y[k].median():.5f} |")
print("\n".join(out))
print("\nn_valid C2RCC (of 9):", c.groupby("scene_id").n_valid.apply(lambda s: s.value_counts().sort_index().to_dict()).to_dict())
print("n_valid ACOLITE (of 9):", ac[ac.scene_id.isin(c.scene_id.unique())].groupby("scene_id").n_valid.apply(lambda s: s.value_counts().sort_index().to_dict()).to_dict())
fc = [x for x in c.columns if x.startswith("nflag_") or x == "n_flag_bad"]
print("\nflag pixel counts (summed over 3x3 windows):"); print(c.groupby("scene_id")[fc].sum().T.to_string())
print("rrs source:", c.rrs_source.unique(), "rows with n_valid==0:", int((c.n_valid == 0).sum()))
print("\nmerged rows:", len(m), "of", len(c))
