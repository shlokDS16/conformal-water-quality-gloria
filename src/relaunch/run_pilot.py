"""R4 pilot (v0): B1-B4 baselines and M1, M2 (=O5) on GLORIA to Sentinel-2 match-ups. Pilot, not confirmatory.

Disjoint water-body (wb_group) sets per repetition: train (f, sigma, GMM) | calibration | q-fit | anchor | test.
 pool = GLORIA primary-population rows whose water body has no S2 pair  -> split 75/25 into train / calibration
 L    = water bodies with a labelled pair (strict: SCL/band/CV rules; loose: any 'ok' pair) -> anchor + test
 Q    = water bodies with a pair that are not in L (their pairs, label not needed, fit the AC-error model)
Usage: python -m src.relaunch.run_pilot [--reps 20] [--jobs 8] [--targets Chla,TSS,aCDOM440,Secchi_depth]
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import ks_2samp
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from src import config
from src.conformal.core import conformal_quantile, group_subsample
from src.models.lgbm import LGBM_PARAMS, LGBMPoint, lgbm_matrix
from src.relaunch.methods import ACResidualModel, SoftOWT, gcc_multiplier, mondrian_quantile, qr_fit

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "relaunch_pilot_v0"
MSI = ["msi_B1", "msi_B2", "msi_B3", "msi_B4", "msi_B5", "msi_B6"]
ALPHA = 0.1
KS = [5, 10, 15, 25]
METHODS = ["B1_const", "B2_split_insitu", "B3_mondrian_owt", "B4_sat_anchor", "M1_gcc_stageA", "M1_gcc_nonneg", "M2_O5", "M2_q0_ablation"]


def frame(X):
    return pd.DataFrame(X, columns=MSI)


def load(target):
    g = pd.read_parquet(ROOT / "data" / "processed" / "gloria.parquet")
    p = pd.read_csv(OUT / "pair_table_v0.csv")
    ycol, pc = f"log10_{target}", config.PRIMARY_POPULATION[target]
    pop = g[g[pc].astype(bool) & g["complete_msi"].astype(bool) & g[ycol].notna()].reset_index(drop=True)
    pc_ok = p["complete_msi"].astype(bool) & np.all([p[f"sat_{c}"] > 0 for c in MSI], axis=0)
    p = p.assign(_complete=pc_ok)
    S_wb = set(p["wb_group"])
    lab = p["_complete"] & p[pc].astype(bool) & p[ycol].notna()
    return pop, p, S_wb, {"strict": lab & p["strict"].astype(bool), "loose": lab}, ycol


def agg(d, keys):
    d = d.assign(inf=~np.isfinite(d["hi"] - d["lo"]))
    fin = d[~d["inf"]]
    w = (fin["hi"] - fin["lo"]).groupby([fin[k] for k in keys]).sum()
    isc = ((fin["hi"] - fin["lo"]) + (2 / ALPHA) * np.maximum(fin["lo"] - fin["y"], 0) +
           (2 / ALPHA) * np.maximum(fin["y"] - fin["hi"], 0)).groupby([fin[k] for k in keys]).sum()
    cov = ((d["y"] >= d["lo"]) & (d["y"] <= d["hi"]))
    out = d.assign(cov=cov).groupby(keys).agg(n=("y", "size"), n_cov=("cov", "sum"), n_inf=("inf", "sum")).reset_index()
    out = out.merge(w.rename("w_sum").reset_index(), on=keys, how="left").merge(isc.rename("is_sum").reset_index(), on=keys, how="left")
    return out.fillna({"w_sum": 0.0, "is_sum": 0.0})


def run_rep(target, rep):
    t0 = time.time()
    pop, P, S_wb, labs, ycol = load(target)
    pool = pop[~pop["wb_group"].isin(S_wb)].reset_index(drop=True)
    tr_i, ca_i = next(GroupShuffleSplit(1, test_size=0.25, random_state=rep).split(pool, groups=pool["wb_group"]))
    tr, ca = pool.iloc[tr_i], pool.iloc[ca_i]
    ms = config.model_seed(rep)
    ytr = tr[ycol].to_numpy()
    f = LGBMPoint("msi", ms, n_jobs=2).fit(tr, ytr)
    oof = np.zeros(len(tr))
    for a, b in GroupKFold(3).split(tr, groups=tr["wb_group"]):
        oof[b] = np.abs(ytr[b] - LGBMPoint("msi", ms, n_jobs=2).fit(tr.iloc[a], ytr[a]).predict(tr.iloc[b]))
    sp = dict(LGBM_PARAMS); sp.update(n_estimators=300, num_leaves=15, min_child_samples=30)
    sig_m = lgb.LGBMRegressor(objective="regression", random_state=ms, n_jobs=2, **sp).fit(lgbm_matrix(tr, "msi"), oof)
    floor = 0.1 * float(oof.mean())
    sigma = lambda df: np.maximum(sig_m.predict(lgbm_matrix(df, "msi")), floor)
    owt = SoftOWT(seed=rep).fit(tr[MSI].to_numpy())
    c1 = float(np.quantile(oof, 1 - ALPHA))                       # B1 constant half-width (training OOF)
    gs = group_subsample(ca["wb_group"].to_numpy(), np.random.default_rng(1000 + rep))
    cu = ca.iloc[gs].reset_index(drop=True)                          # one calibration sample per water body
    ycu, fcu, scu = cu[ycol].to_numpy(), f.predict(cu), sigma(cu)
    S_ins = np.abs(ycu - fcu) / scu
    q_b2 = conformal_quantile(S_ins, ALPHA)[0]
    cls_cu = owt.hard(cu[MSI].to_numpy())
    Phi_ins = owt.memberships(cu[MSI].to_numpy())
    a0 = qr_fit(Phi_ins, S_ins, 1 - ALPHA, nonneg=True)
    g0_floor = 0.2 * q_b2
    wb_rows, cls_rows, leak, diag = [], [], [], []
    ks_spyrakos = None
    for uni, lm in labs.items():
        Lp = P[lm].reset_index(drop=True)
        Lwb = set(Lp["wb_group"])
        Qp = P[P["_complete"] & ~P["wb_group"].isin(Lwb)]
        Xq, Rq = Qp[[f"ins_{c}" for c in MSI]].to_numpy(), np.log(Qp[[f"sat_{c}" for c in MSI]].to_numpy() / Qp[[f"ins_{c}" for c in MSI]].to_numpy())
        qm = ACResidualModel(k=15, seed=rep).fit(Xq, Rq)
        rng = np.random.default_rng(5000 + rep)
        Xt = qm.perturb(cu[MSI].to_numpy(), rng)                     # one draw of e* per calibration unit
        dft = frame(Xt)
        S_sim = np.abs(ycu - f.predict(dft)) / sigma(dft)
        Phi_sim = owt.memberships(Xt)
        a_hat = qr_fit(Phi_sim, S_sim, 1 - ALPHA, nonneg=True)
        a_free = qr_fit(Phi_sim, S_sim, 1 - ALPHA)
        g_floor = 0.2 * conformal_quantile(S_sim, ALPHA)[0]
        # test-side quantities on all labelled pairs L (satellite input = observed input)
        Xs = Lp[[f"sat_{c}" for c in MSI]].to_numpy()
        dfs = frame(Xs)
        y, fs, ss = Lp[ycol].to_numpy(), f.predict(dfs), sigma(dfs)
        Phi_s = owt.memberships(Xs); cls_s = Phi_s.argmax(1)
        S_real = np.abs(y - fs) / ss
        g_sim = np.maximum(Phi_s @ a_hat, g_floor)
        g_q0 = np.maximum(Phi_s @ a0, g0_floor)
        t_m1 = np.array([gcc_multiplier(Phi_sim, S_sim, Phi_s[i], ALPHA)[0] for i in range(len(Lp))])
        t_nn = np.array([gcc_multiplier(Phi_sim, S_sim, Phi_s[i], ALPHA, nonneg=True)[0] for i in range(len(Lp))])
        q_b3, fb = mondrian_quantile(S_ins, cls_cu, cls_s, ALPHA, min_units=int(np.ceil(1 / ALPHA)))
        dfi = frame(Lp[[f"ins_{c}" for c in MSI]].to_numpy())
        diag.append(dict(target=target, universe=uni, rep=rep, K=owt.K, n_train_wb=tr["wb_group"].nunique(),
                         n_cal_wb=len(cu), n_q_wb=Qp["wb_group"].nunique(), n_q_pairs=len(Qp), n_L_wb=len(Lwb), n_L_rows=len(Lp),
                         ks_sim_vs_real=ks_2samp(S_sim, S_real).statistic, ks_insitu_vs_real=ks_2samp(S_ins, S_real).statistic,
                         mae_f_sat=float(np.mean(np.abs(y - fs))), mae_f_insitu=float(np.mean(np.abs(y - f.predict(dfi)))),
                         mae_const=float(np.mean(np.abs(y - np.median(ytr)))), q_b2=q_b2, mondrian_fallback_rows=fb,
                         sat_class_share=";".join(f"{np.mean(cls_s == c):.3f}" for c in range(owt.K)),
                         a_hat=";".join(f"{v:.3f}" for v in a_hat), a_free=";".join(f"{v:.3f}" for v in a_free), qfit_mean_shift=float(Rq.mean())))
        for k in KS:
            rk = np.random.default_rng(9000 + 100 * rep + k)
            wbs = np.array(sorted(Lwb))
            if len(wbs) - k < 5:
                continue
            anc_wb = set(rk.choice(wbs, k, replace=False))
            is_anc = Lp["wb_group"].isin(anc_wb).to_numpy()
            ai = np.array([rk.choice(np.flatnonzero(is_anc & (Lp["wb_group"] == w).to_numpy())) for w in sorted(anc_wb)])
            te = ~is_anc
            sets = {"train": set(tr["wb_group"]), "cal": set(cu["wb_group"]), "qfit": set(Qp["wb_group"]),
                    "anchor": anc_wb, "test": set(Lp.loc[te, "wb_group"])}
            names = list(sets)
            inter = {f"{a}&{b}": len(sets[a] & sets[b]) for i, a in enumerate(names) for b in names[i + 1:]}
            assert all(v == 0 for v in inter.values()), inter
            sp_overlap = len(set(tr["spec_hash"]) & set(P["GLORIA_ID"].map(pop.set_index("GLORIA_ID")["spec_hash"]).dropna())) if False else 0
            leak.append(dict(target=target, universe=uni, rep=rep, k=k, **{f"n_{n}_wb": len(s) for n, s in sets.items()}, **inter))
            q4 = conformal_quantile(S_real[ai], ALPHA)[0]
            q_m2 = conformal_quantile(S_real[ai] / g_sim[ai], ALPHA)[0]
            q_m2q0 = conformal_quantile(S_real[ai] / g_q0[ai], ALPHA)[0]
            hw = {"B1_const": np.full(len(Lp), c1), "B2_split_insitu": q_b2 * ss, "B3_mondrian_owt": q_b3 * ss,
                  "B4_sat_anchor": q4 * ss, "M1_gcc_stageA": t_m1 * ss, "M1_gcc_nonneg": t_nn * ss, "M2_O5": q_m2 * g_sim * ss, "M2_q0_ablation": q_m2q0 * g_q0 * ss}
            for m, h in hw.items():
                d = pd.DataFrame({"wb": Lp.loc[te, "wb_group"].to_numpy(), "cls": cls_s[te], "y": y[te],
                                  "lo": (fs - h)[te], "hi": (fs + h)[te], "target": target, "universe": uni, "rep": rep, "k": k, "method": m})
                wb_rows.append(agg(d, ["target", "universe", "rep", "k", "method", "wb"]))
                cls_rows.append(agg(d, ["target", "universe", "rep", "k", "method", "cls"]))
    print(f"[{target}] rep {rep} done in {time.time() - t0:.0f}s", flush=True)
    return pd.concat(wb_rows), pd.concat(cls_rows), pd.DataFrame(leak), pd.DataFrame(diag)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--targets", default="Chla,TSS,aCDOM440,Secchi_depth")
    a = ap.parse_args()
    tasks = [(t, r) for t in a.targets.split(",") for r in range(a.reps)]
    res = Parallel(n_jobs=a.jobs)(delayed(run_rep)(t, r) for t, r in tasks)
    tag = "" if a.reps >= 20 else f"_r{a.reps}"
    for i, name in enumerate(["wb_agg", "class_agg", "leakage_check", "diag"]):
        pd.concat([r[i] for r in res]).to_csv(OUT / f"{name}{tag}_v0.csv", index=False)
    print("done")


if __name__ == "__main__":
    main()
