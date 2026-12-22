"""LightGBM TPE tuning for R4A2 (G1 W18). GLORIA in situ, grouped 5-fold CV over water bodies, ALL 109 pair water bodies excluded.
Usage: python -m src.relaunch.r4a2.tune   -> results/relaunch_r4a2/tuned_params.json (frozen before any ACOLITE run)."""
from __future__ import annotations

import json, sys, time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from sklearn.model_selection import GroupKFold

from src import config
from src.models.lgbm import lgbm_matrix

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results" / "relaunch_r4a2"
PAIRS = ROOT / "results" / "relaunch_pilot_v0" / "pair_table_v0.csv"
NJ = 12
BANDS = {"b16": ("msi", ["msi_B1", "msi_B2", "msi_B3", "msi_B4", "msi_B5", "msi_B6"]), "b234": ("msi_b234", ["msi_B2", "msi_B3", "msi_B4"])}
BASE = dict(deterministic=True, force_col_wise=True, verbose=-1)


def space(tr):
    return dict(n_estimators=tr.suggest_int("n_estimators", 100, 1200, step=50), learning_rate=tr.suggest_float("learning_rate", 0.01, 0.2, log=True),
                num_leaves=tr.suggest_int("num_leaves", 4, 64), min_child_samples=tr.suggest_int("min_child_samples", 5, 100),
                subsample=tr.suggest_float("subsample", 0.5, 1.0), subsample_freq=1, colsample_bytree=tr.suggest_float("colsample_bytree", 0.5, 1.0),
                reg_lambda=tr.suggest_float("reg_lambda", 1e-3, 30.0, log=True))


def data(target, bands):
    g = pd.read_parquet(ROOT / "data" / "processed" / "gloria.parquet")
    pw = set(pd.read_csv(PAIRS)["wb_group"])
    sensor, cols = BANDS[bands]
    ycol = f"log10_{target}"
    d = g[g[config.PRIMARY_POPULATION[target]].astype(bool) & g[cols].notna().all(axis=1) & g[ycol].notna() & ~g["wb_group"].isin(pw)].reset_index(drop=True)
    return d, lgbm_matrix(d, sensor), d[ycol].to_numpy(), d["wb_group"].to_numpy(), len(pw)


def tune(target, bands, trials, seed=0):
    d, X, y, grp, npw = data(target, bands)
    folds = list(GroupKFold(5).split(X, y, grp))
    def obj(tr):
        p = space(tr); oof = np.zeros(len(y))
        for a, b in folds:
            oof[b] = lgb.LGBMRegressor(objective="regression", random_state=seed, n_jobs=NJ, **BASE, **p).fit(X[a], y[a]).predict(X[b])
        return float(np.mean(np.abs(y - oof)))
    from src.models.lgbm import LGBM_PARAMS
    oofd = np.zeros(len(y))
    for a, b in folds:
        oofd[b] = lgb.LGBMRegressor(objective="regression", random_state=seed, n_jobs=NJ, **LGBM_PARAMS).fit(X[a], y[a]).predict(X[b])
    mae_default = float(np.mean(np.abs(y - oofd))); mae_const = float(np.mean(np.abs(y - np.median(y))))
    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    t0 = time.time(); st.optimize(obj, n_trials=trials)
    best = {k: v for k, v in st.best_params.items()}; best.update(subsample_freq=1)
    return dict(target=target, bands=bands, trials=trials, n_rows=len(y), n_wb=int(len(set(grp))), n_pair_wb_excluded=npw, cv="GroupKFold(5) over wb_group",
                cv_mae_best=float(st.best_value), cv_mae_default_params=mae_default, cv_mae_constant=mae_const, params=best, seconds=round(time.time() - t0))


if __name__ == "__main__":
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    for target, bands, n in (("Chla", "b16", 50), ("TSS", "b16", 50), ("Chla", "b234", 30), ("TSS", "b234", 30)):
        r = tune(target, bands, n); res[f"{target}_{bands}"] = r
        print(target, bands, r["cv_mae_best"], r["cv_mae_default_params"], r["cv_mae_constant"], r["seconds"], flush=True)
        (OUT / "tuned_params.json").write_text(json.dumps(res, indent=1))
