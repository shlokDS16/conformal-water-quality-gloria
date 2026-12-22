"""R4 full run (PREREG_R4.md, frozen). Usage: python -m src.relaunch.r4.run [--reps 20] [--jobs 6] [--targets Chla,TSS]
Resumable per (target, repetition): finished repetitions are read from results/relaunch_r4/reps/*.pkl."""
from __future__ import annotations

import argparse, ctypes, json, pickle, time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.neighbors import BallTree

from src import config
from src.conformal.core import conformal_quantile, group_subsample
from src.models.lgbm import LGBM_PARAMS, LGBMPoint, lgbm_matrix
from src.relaunch.methods import SoftOWT, gcc_multiplier, mondrian_quantile
from src.relaunch.r4.data import B, OUT, ROOT, base_rows, build_qpairs, build_test
from src.relaunch.r4.qmodel import QModel, lowbo_lambda

ALPHA = 0.1
KS = [0, 5, 10, 20, 50]
REPS = OUT / "reps"
SENSOR = "msi_b234"


def free_gb():
    class MS(ctypes.Structure):
        _fields_ = [("l", ctypes.c_ulong), ("ml", ctypes.c_ulong), ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong), ("tpf", ctypes.c_ulonglong),
                    ("apf", ctypes.c_ulonglong), ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong), ("ae", ctypes.c_ulonglong)]
    s = MS(); s.l = ctypes.sizeof(MS); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
    return s.ap / 2 ** 30


def wait_ram(need=4.0):
    while free_gb() < need:
        print(f"RAM {free_gb():.1f} GB free < {need}: waiting 60 s", flush=True); time.sleep(60)


def fr(X):
    return pd.DataFrame(np.asarray(X, float), columns=B)


def fit_base(tr, ytr, ms, qm=None, rng=None):
    """f, sigma (LightGBM on out-of-fold |residuals|, 3-fold by water body, floored at 0.1 mean). qm: train on perturbed spectra (f_aug)."""
    trf = tr if qm is None else fr(qm.perturb(tr[B].to_numpy(), rng)).assign(wb_group=tr["wb_group"].to_numpy())
    f = LGBMPoint(SENSOR, ms, n_jobs=1).fit(trf, ytr)
    oof = np.zeros(len(trf))
    for a, b in GroupKFold(3).split(trf, groups=trf["wb_group"]):
        oof[b] = np.abs(ytr[b] - LGBMPoint(SENSOR, ms, n_jobs=1).fit(trf.iloc[a], ytr[a]).predict(trf.iloc[b]))
    sp = dict(LGBM_PARAMS); sp.update(n_estimators=300, num_leaves=15, min_child_samples=30)
    sm = lgb.LGBMRegressor(objective="regression", random_state=ms, n_jobs=1, **sp).fit(lgbm_matrix(trf, SENSOR), oof)
    floor = 0.1 * float(oof.mean())
    return f, (lambda df: np.maximum(sm.predict(lgbm_matrix(df, SENSOR)), floor)), oof


def hw_ratio(S, g):
    r = np.where(g > 0, S / np.where(g > 0, g, 1.0), np.where(S > 0, np.inf, 0.0))
    return np.where(np.isinf(g), 0.0, r)  # infinite threshold: score ratio 0


def m2_hw(qc, g, sig):
    with np.errstate(invalid="ignore"):
        h = np.where(np.isinf(qc) | np.isinf(g), np.inf, qc * np.where(np.isinf(g), 0.0, g) * sig)
    return h


def evaluate(method, k, tmask, cl, y, f_r, hw, phi, terc, rows, cls_rows, terc_rows):
    lo, hi = f_r[tmask] - hw[tmask], f_r[tmask] + hw[tmask]
    yy = y[tmask]
    inf = ~np.isfinite(hi - lo)
    cov = (yy >= lo) & (yy <= hi)
    w = np.where(inf, 0.0, hi - lo)
    isc = np.where(inf, 0.0, w + (2 / ALPHA) * (np.maximum(lo - yy, 0) + np.maximum(yy - hi, 0)))
    rows.append(pd.DataFrame({"k": k, "method": method, "cluster": cl[tmask], "cov": cov.astype(np.int8), "inf": inf.astype(np.int8),
                              "w": w.astype(np.float32), "isc": isc.astype(np.float32)}))
    P = phi[tmask]
    for c in range(P.shape[1]):
        cls_rows.append(dict(k=k, method=method, cls=c, sw=P[:, c].sum(), swc=(P[:, c] * cov).sum(), sw_fin=(P[:, c] * ~inf).sum(), swc_fin=(P[:, c] * cov * ~inf).sum()))
    for t in range(3):
        m = terc[tmask] == t
        terc_rows.append(dict(k=k, method=method, terc=t, n=int(m.sum()), n_cov=int(cov[m].sum()), n_inf=int(inf[m].sum())))


def run_rep(target, rep):
    path = REPS / f"{target}_{rep:02d}.pkl"
    if path.exists():
        return str(path)
    wait_ram(); t0 = time.time()
    T = pd.read_parquet(OUT / f"test_{target}.parquet")
    QP = pd.read_parquet(OUT / "qpairs.parquet")
    lam = json.loads((OUT / "lambda.json").read_text())
    sen = pd.read_parquet(OUT / "sen2cor_pairs.parquet")
    g = pd.read_parquet(ROOT / "data" / "processed" / "gloria.parquet")
    ycol, pc = f"log10_{target}", config.PRIMARY_POPULATION[target]
    qwb = set(QP["wb_group"])
    pool = g[g[pc].astype(bool) & g[B].notna().all(axis=1) & g[ycol].notna() & ~g["wb_group"].isin(qwb)].reset_index(drop=True)
    tr_i, ca_i = next(GroupShuffleSplit(1, test_size=0.4, random_state=rep).split(pool, groups=pool["wb_group"]))
    tr, ca = pool.iloc[tr_i], pool.iloc[ca_i]
    ms = config.model_seed(rep)
    ytr = tr[ycol].to_numpy()
    cu = ca.iloc[group_subsample(ca["wb_group"].to_numpy(), np.random.default_rng(1000 + rep))].reset_index(drop=True)
    yc, Xc = cu[ycol].to_numpy(), cu[B].to_numpy()
    # q models
    q_main = QModel(10, lam["acolite"]).fit(QP[[f"ins_{c}" for c in B]].to_numpy(), np.log(QP[[f"sat_{c}" for c in B]].to_numpy() / QP[[f"ins_{c}" for c in B]].to_numpy()))
    q_sen = QModel(10, lam["sen2cor"]).fit(sen[[f"ins_{c}" for c in B]].to_numpy(), np.log(sen[[f"sat_{c}" for c in B]].to_numpy() / sen[[f"ins_{c}" for c in B]].to_numpy()))
    f0, sg0, oof0 = fit_base(tr, ytr, ms)
    fa, sga, _ = fit_base(tr, ytr, ms, q_main, np.random.default_rng(3000 + rep))
    owt = SoftOWT(ks=(3,), seed=rep).fit(tr[B].to_numpy())
    # one random test row per cluster
    rr = np.random.default_rng(7000 + rep)
    Tr = T.iloc[rr.permutation(len(T))].drop_duplicates("cluster").reset_index(drop=True)
    cl, y = Tr["cluster"].to_numpy(), Tr["y"].to_numpy()
    Xr = Tr[B].to_numpy(); dfr = fr(Xr)
    terc_cut = np.quantile(T["y"], [1 / 3, 2 / 3]); terc = np.searchsorted(terc_cut, y)
    phi = owt.memberships(Xr)
    perm = np.random.default_rng(9000 + rep).permutation(len(Tr))
    # sets / leakage
    sets = {"train": set(tr["wb_group"]), "cal": set(cu["wb_group"]), "qpair": qwb}
    inter = {f"{a}&{b}": len(sets[a] & sets[b]) for a in sets for b in sets if a < b}
    hs = {"train": set(tr["spec_hash"].dropna()), "cal": set(cu["spec_hash"].dropna()), "qpair": set(QP["spec_hash"].dropna())}
    inter.update({f"hash_{a}&{b}": len(hs[a] & hs[b]) for a in hs for b in hs if a < b})
    inter["sen2cor_pairs_wb&train"] = len(set(sen["wb_group"]) & sets["train"]); inter["sen2cor_pairs_wb&cal"] = len(set(sen["wb_group"]) & sets["cal"])
    rows, cls_rows, terc_rows, leak = [], [], [], []
    diag = dict(target=target, rep=rep, K=owt.K, n_train_wb=len(sets["train"]), n_cal_wb=len(cu), n_qpairs=len(QP), n_q_wb=len(qwb), n_test_clusters=len(Tr),
                lam_acolite=lam["acolite"], lam_sen2cor=lam["sen2cor"], mae_f0_sat=float(np.mean(np.abs(y - f0.predict(dfr)))), mae_const=float(np.mean(np.abs(y - np.median(ytr)))),
                mae_f0_insitu_cal=float(np.mean(np.abs(yc - f0.predict(fr(Xc))))), mae_fa_sat=float(np.mean(np.abs(y - fa.predict(dfr)))))
    # B methods on f0
    f_r, s_r = f0.predict(dfr), sg0(dfr)
    S_r = np.abs(y - f_r) / s_r
    f_c, s_c = f0.predict(fr(Xc)), sg0(fr(Xc))
    S_ins = np.abs(yc - f_c) / s_c
    q_b2 = conformal_quantile(S_ins, ALPHA)[0]
    c1 = conformal_quantile(np.abs(yc - f_c), ALPHA)[0]
    q_b3, fb = mondrian_quantile(S_ins, owt.hard(Xc), phi.argmax(1), ALPHA, min_units=int(np.ceil(1 / ALPHA)))
    diag["mondrian_fallback_rows"] = int(fb); diag["q_b2"] = float(q_b2); diag["c1"] = float(c1)
    # M1 thresholds for the three variants (q applied to calibration spectra: one draw per calibration unit)
    var = {}
    for name, (f, sg, qm, seed) in {"M1": (f0, sg0, q_main, 5000), "M1_aug": (fa, sga, q_main, 5000), "M1_sen2cor": (f0, sg0, q_sen, 5000)}.items():
        Xs = qm.perturb(Xc, np.random.default_rng(seed + rep)); dfs = fr(Xs)
        S_sim = np.abs(yc - f.predict(dfs)) / sg(dfs)
        Ph = owt.memberships(Xs)
        fr_, sr_ = f.predict(dfr), sg(dfr)
        t = np.array([gcc_multiplier(Ph, S_sim, phi[i], ALPHA, nonneg=True)[0] for i in range(len(Tr))])
        var[name] = dict(t=t, f=fr_, s=sr_, S=np.abs(y - fr_) / sr_)
        diag[f"{name}_inf_share"] = float(np.mean(np.isinf(t)))
        diag[f"{name}_ks_sim_vs_real"] = float(__import__("scipy.stats", fromlist=["ks_2samp"]).ks_2samp(S_sim, var[name]["S"]).statistic)
    diag["ks_insitu_vs_real"] = float(__import__("scipy.stats", fromlist=["ks_2samp"]).ks_2samp(S_ins, S_r).statistic)
    for k in KS:
        is_anc = np.zeros(len(Tr), bool); is_anc[perm[:k]] = True
        te = ~is_anc
        anc = np.flatnonzero(is_anc)
        inter_k = {"anchor&test": len(set(cl[is_anc]) & set(cl[te]))}
        leak.append(dict(target=target, rep=rep, k=k, n_anchor_clusters=int(is_anc.sum()), n_test_clusters=int(te.sum()), **inter, **inter_k))
        assert all(v == 0 for kk, v in {**inter, **inter_k}.items() if not kk.startswith("sen2cor")), (inter, inter_k)
        q4 = conformal_quantile(S_r[anc], ALPHA)[0] if k >= 1 else np.inf
        hw = {"B1_const": np.full(len(Tr), c1), "B2_split_insitu": q_b2 * s_r, "B3_mondrian": q_b3 * s_r, "B4_sat_anchor": q4 * s_r}
        for name, v in var.items():
            hw[name] = v["t"] * v["s"]
            if name != "M1_sen2cor":
                qc = conformal_quantile(hw_ratio(v["S"][anc], v["t"][anc]), ALPHA)[0] if k >= 9 else np.inf
                hw["M2" + name[2:]] = m2_hw(qc, v["t"], v["s"]) if k >= 9 else hw[name]
        for name, h in hw.items():
            fm = var["M1_aug"]["f"] if name.endswith("_aug") else f_r
            evaluate(name, k, te, cl, y, fm, h, phi, terc, rows, cls_rows, terc_rows)
    out = dict(cl=pd.concat(rows).assign(target=target, rep=rep), cls=pd.DataFrame(cls_rows).assign(target=target, rep=rep),
               terc=pd.DataFrame(terc_rows).assign(target=target, rep=rep), leak=pd.DataFrame(leak), diag=pd.DataFrame([diag]))
    tmp = path.with_suffix(".tmp"); pickle.dump(out, open(tmp, "wb")); tmp.replace(path)
    print(f"[{target}] rep {rep} done in {time.time() - t0:.0f}s (free RAM {free_gb():.1f} GB)", flush=True)
    return str(path)


def prepare():
    OUT.mkdir(parents=True, exist_ok=True); REPS.mkdir(exist_ok=True)
    a = base_rows()
    g = pd.read_parquet(ROOT / "data" / "processed" / "gloria.parquet")
    flows = []
    for t in ("Chla", "TSS"):
        T, fl = build_test(t, a); T.to_parquet(OUT / f"test_{t}.parquet", index=False); flows.append(fl)
    pd.concat(flows).to_csv(OUT / "flow_test.csv", index=False)
    QP, qfl = build_qpairs(a, g); QP.to_parquet(OUT / "qpairs.parquet", index=False); qfl.to_csv(OUT / "flow_qpairs.csv", index=False)
    Xi = QP[[f"ins_{c}" for c in B]].to_numpy(); R = np.log(QP[[f"sat_{c}" for c in B]].to_numpy() / Xi)
    la, cov = lowbo_lambda(Xi, R, QP["wb_group"].to_numpy())
    pt = pd.read_csv(ROOT / "results" / "relaunch_pilot_v0" / "pair_table_v0.csv")
    pt = pt[pt["strict"].astype(bool) & pt["complete_msi"].astype(bool) & np.all([pt[f"sat_msi_{c[-2:]}"] > 0 for c in B], axis=0) & np.all([pt[f"ins_msi_{c[-2:]}"] > 0 for c in B], axis=0)]
    sen = pd.DataFrame({"wb_group": pt["wb_group"].to_numpy(), **{f"ins_{c}": pt[f"ins_msi_{c[-2:]}"].to_numpy() for c in B}, **{f"sat_{c}": pt[f"sat_msi_{c[-2:]}"].to_numpy() for c in B}})
    sen.to_parquet(OUT / "sen2cor_pairs.parquet", index=False)
    Xs = sen[[f"ins_{c}" for c in B]].to_numpy(); Rs = np.log(sen[[f"sat_{c}" for c in B]].to_numpy() / Xs)
    ls, covs = lowbo_lambda(Xs, Rs, sen["wb_group"].to_numpy())
    (OUT / "lambda.json").write_text(json.dumps({"acolite": la, "sen2cor": ls}))
    from src.relaunch.r4.qmodel import GRID
    pd.DataFrame({"lambda": GRID, "acolite_cov80": cov, "sen2cor_cov80": covs}).to_csv(OUT / "lambda_grid.csv", index=False)
    pd.DataFrame([dict(q="acolite", pairs=len(QP), water_bodies=QP["wb_group"].nunique(), lam=la, mean_log_ratio_B2=R[:, 0].mean(), mean_log_ratio_B3=R[:, 1].mean(), mean_log_ratio_B4=R[:, 2].mean()),
                  dict(q="sen2cor", pairs=len(sen), water_bodies=sen["wb_group"].nunique(), lam=ls, mean_log_ratio_B2=Rs[:, 0].mean(), mean_log_ratio_B3=Rs[:, 1].mean(), mean_log_ratio_B4=Rs[:, 2].mean())]).to_csv(OUT / "q_summary.csv", index=False)
    # distance diagnostic: share of test clusters with a site within 5 km of a GLORIA station used in the pool
    rows = []
    for t in ("Chla", "TSS"):
        T = pd.read_parquet(OUT / f"test_{t}.parquet"); pc = config.PRIMARY_POPULATION[t]
        pool = g[g[pc].astype(bool) & g[B].notna().all(axis=1) & g[f"log10_{t}"].notna() & ~g["wb_group"].isin(set(QP["wb_group"])) & g["Latitude"].notna()]
        d = BallTree(np.radians(pool[["Latitude", "Longitude"]].to_numpy()), metric="haversine").query(np.radians(T[["lat", "lon"]].to_numpy()), k=1)[0][:, 0] * 6371.0
        T = T.assign(d=d); cm = T.groupby("cluster")["d"].min()
        rows.append(dict(target=t, test_clusters=len(cm), clusters_within_5km_of_pool_station=int((cm < 5).sum()), share=float((cm < 5).mean()), rows_within_5km=int((d < 5).sum()), rows=len(T)))
    pd.DataFrame(rows).to_csv(OUT / "leakage_distance.csv", index=False)
    print("prepared", la, ls, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20); ap.add_argument("--jobs", type=int, default=6); ap.add_argument("--targets", default="Chla,TSS")
    a = ap.parse_args()
    if not (OUT / "lambda.json").exists():
        prepare()
    tasks = [(t, r) for t in a.targets.split(",") for r in range(a.reps)]
    Parallel(n_jobs=a.jobs)(delayed(run_rep)(t, r) for t, r in tasks)
    from src.relaunch.r4.analyze import main as an
    an()


if __name__ == "__main__":
    main()
