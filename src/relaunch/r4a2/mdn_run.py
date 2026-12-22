"""R4A2 MDN sub-run (G1 s.3.2: B9 native, B10 isotonic PIT recalibration, TRC-MDN, plus B2_MDN and B2_MDN_ins for the MDN Delta decomposition).
Same folds, T/C split seeds and test samples as run.py (build_task with the same seed), so rows pair with the main run by (rep, fold, i).
MDN: src/models/mdn.py fit_members (MDN-STREAM defaults, 10 bagged members, 6 bands raw Rrs). GPU only under the lock file (see --gpu); CPU otherwise.
Usage: python -c "from src.relaunch.r4a2.mdn_run import main; main()" --input sen2cor --protocol loose --reps 5 --device cuda --out dev_sen2cor_v0"""
from __future__ import annotations

import argparse, pickle, time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

from src.models.mdn import MemberTask, ensemble_summary, fit_members, member_coefs, mixture_quantiles
from src.relaunch.r4a2.qmodel import TransportQ
from src.relaunch.r4a2.run import ALPHA, K, OUT, TID, Rec, build_task, cq, get_ctx, plan_folds


def mix(members, X):
    P, MU, SD = [], [], []
    for m in members:
        p, mu, sd = member_coefs(m, X)
        P.append(p); MU.append(mu); SD.append(sd)
    return np.concatenate(P, 1) / len(members), np.concatenate(MU, 1), np.concatenate(SD, 1)


def summ(members, X):
    P, MU, SD = mix(members, X)
    mean = (P * MU).sum(1); var = (P * (SD ** 2 + MU ** 2)).sum(1) - mean ** 2
    return mean, np.sqrt(np.maximum(var, 1e-12)), (P, MU, SD)


def pit(P, MU, SD, y):
    return (P * ndtr((y[:, None] - MU) / SD)).sum(1)


def mdn_fold(task, members, seed):
    T, C, P, te = task["T"], task["C"], task["P"], task["test"]
    y, yC = te["y"], C["y"]; rec = Rec()
    fC, sC, mC = summ(members, C["X"])
    fs, ss, ms_ = summ(members, te["sat"]); fi, si, _ = summ(members, te["ins"])
    S_ins = np.abs(yC - fC) / sC; q2 = cq(S_ins)
    rec.add("mdn", "B2_MDN", fs - q2 * ss, fs + q2 * ss, y)
    rec.add("mdn", "B2_MDN_ins", fi - q2 * si, fi + q2 * si, y)
    tq = TransportQ(K).fit(P["ins"], P["sat"], P["wb"], P["scene"])
    xt = tq.perturb(C["X"], C["wb"], np.random.default_rng(seed + 11))
    ft, st, _ = summ(members, xt)
    qt = cq(np.abs(yC - ft) / st)
    rec.add("mdn", "TRC_MDN", fs - qt * ss, fs + qt * ss, y)
    P_, MU, SD = ms_
    lo9, hi9 = mixture_quantiles(P_, MU, SD, [ALPHA / 2, 1 - ALPHA / 2])
    rec.add("mdn", "B9", lo9, hi9, y)
    # B10: PIT recalibration on the in situ calibration set. The isotonic regression of the PIT empirical CDF is the CDF itself (monotone), so the recalibrated
    # levels are the empirical PIT quantiles at alpha/2 and 1 - alpha/2.
    Pc, MUc, SDc = mC
    u = pit(Pc, MUc, SDc, yC)
    pl, ph = np.quantile(u, ALPHA / 2), np.quantile(u, 1 - ALPHA / 2)
    lo10, hi10 = mixture_quantiles(P_, MU, SD, [pl, ph])
    rec.add("mdn", "B10", lo10, hi10, y)
    info = dict(kind="mdn", base="mdn", q_b2=q2, q_trc=qt, mae_sat=float(np.mean(np.abs(y - fs))), mae_ins=float(np.mean(np.abs(y - fi))), pit_lo=float(pl), pit_hi=float(ph), n_test=len(y))
    return rec, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="sen2cor"); ap.add_argument("--protocol", default="loose"); ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--rep0", type=int, default=0); ap.add_argument("--targets", default="Chla,TSS"); ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="dev_sen2cor_v0"); ap.add_argument("--acolite-file", default=None); ap.add_argument("--acolite-rhow", action="store_true")
    ap.add_argument("--n-iter", type=int, default=10000); ap.add_argument("--n-rounds", type=int, default=10)
    a = ap.parse_args()
    args = dict(input=a.input, protocol=a.protocol, acolite_file=a.acolite_file, acolite_rhow=a.acolite_rhow, outdir=str(OUT / a.out))
    ctx = get_ctx(args); tag = f"{a.protocol}_random"
    cfg = dict(n_iter=a.n_iter, n_rounds=a.n_rounds)
    for rep in range(a.rep0, a.rep0 + a.reps):
        for target in a.targets.split(","):
            t0 = time.time(); folds = plan_folds(ctx, target, "random", rep)
            todo = [(k, F) for k, F in enumerate(folds) if not (OUT / a.out / "mdn" / tag / f"{target}_r{rep:02d}_f{k}.pkl").exists()]
            if not todo:
                continue
            tasks, meta = [], []
            for k, F in todo:
                seed = 1000 * rep + 10 * k + TID[target]
                task = build_task(ctx, target, F, seed)
                if len(task["test"]["y"]) < 3:
                    continue
                meta.append((k, seed, task, len(tasks)))
                for r in range(a.n_rounds):
                    tasks.append(MemberTask(X=task["T"]["X"], y_log10=task["T"]["y"], seed=seed * 100 + r, bag=True))
            mem = fit_members(tasks, device=a.device, cfg=cfg)
            for k, seed, task, j0 in meta:
                rec, info = mdn_fold(task, mem[j0:j0 + a.n_rounds], seed)
                out = dict(rows=rec.frame().assign(rep=np.int8(rep), fold=np.int8(k)), info=pd.DataFrame([info]).assign(rep=rep, fold=k, target=target))
                p = OUT / a.out / "mdn" / tag / f"{target}_r{rep:02d}_f{k}.pkl"; p.parent.mkdir(parents=True, exist_ok=True)
                tmp = p.with_suffix(".tmp"); pickle.dump(out, open(tmp, "wb")); tmp.replace(p)
            print(f"[mdn {target}] rep {rep} done in {time.time() - t0:.0f}s ({len(tasks)} members, {a.device})", flush=True)


if __name__ == "__main__":
    main()
