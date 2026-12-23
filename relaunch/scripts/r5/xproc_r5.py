"""R5 secondary 6 (PREREG_R5 s.5.6): cross-processor augmentation. The pool P of residuals (TRC / f_aug10 perturbations) comes from one table
(ACOLITE, set P) and the test pairs, folds, T/C split and calibration come from another (C2RCC, set C). Wrapper only: it calls the frozen
build_task, core, fold_bases, plan_folds, Ctx, TransportQ through core(); no frozen file is edited. Rows are written in the run.py pickle format under
results/relaunch_r4a2/<out>/reps/xproc_loose_random/ so the frozen load / assemble / Boot read them.
Pool rule as build_task: pool pairs exclude the test water bodies and every scene that contains a pair of a test water body (WB and scene names must
match across the two tables; asserted non-empty overlap). Same seeds as run_task, so B2(f0) rows equal those of the plain run on the test table.
Bases f0, f_aug10 (group A), extras off (no oracle, no matched-budget rows, no wrong-processor row).
  py -3.14 scripts/r5/xproc_r5.py run --test-file setC_c2rcc.csv --pool-file setP_acolite.csv --out r5_xproc --reps 20 --jobs 6
  py -3.14 scripts/r5/xproc_r5.py summarize --out r5_xproc
  py -3.14 scripts/r5/xproc_r5.py identity --out dev_xproc_v0 --ref acolite     # same table as test and pool must reproduce the frozen run rows exactly"""
import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.relaunch.r4a2 import run as R4  # noqa: E402
from src.relaunch.r4a2.analyze import load, assemble, Boot, diff  # noqa: E402

OUT, TAG = R4.OUT, "xproc_loose_random"


def make_ctx(file, kind="acolite", only_ids=None):
    c = R4.Ctx(kind, "loose", str(file) if file else None)
    if only_ids is not None:   # dev stand-in only
        c.pairs = c.pairs[c.pairs["GLORIA_ID"].isin(only_ids)].reset_index(drop=True)
    return c


def xtask(ct, cp, target, F, seed):
    task = R4.build_task(ct, target, F, seed)
    Fp = ct.pairs[ct.pairs["wb"].isin(F)]
    pp = cp.pairs
    P = pp[~pp["wb"].isin(F) & ~pp["scene"].isin(set(Fp["scene"]))]
    assert not (set(P["wb"]) & set(F)) and not (set(task["test"]["scene"]) & set(P["scene"])), "leak in cross-processor pool"
    task["P"] = dict(wb=P["wb"].to_numpy(), scene=P["scene"].to_numpy(), ins=R4.arr(P, "ins", R4.BANDS6), sat=R4.arr(P, "sat", R4.BANDS6),
                     y=P[f"y_{target}"].to_numpy(float), gid=P["GLORIA_ID"].to_numpy())
    task["W"] = None
    return task


def one_task(ct, cp, target, rep, fold, F, outdir):
    path = Path(outdir) / "reps" / TAG / f"{target}_r{rep:02d}_f{fold}.pkl"
    if path.exists():
        return str(path)
    seed = 1000 * rep + 10 * fold + R4.TID[target]
    task = xtask(ct, cp, target, F, seed)
    task["cuts_true"] = np.quantile(ct.pairs[f"y_{target}"].dropna().to_numpy(), [1 / 3, 2 / 3])
    if len(task["test"]["y"]) < 3:
        return "skip"
    rec, tt, info, ksd, sel = R4.core(task, seed, R4.fold_bases(with_f3=False), False)
    out = dict(rows=rec.frame().assign(rep=np.int8(rep), fold=np.int8(fold)), tt=tt.assign(rep=np.int8(rep), fold=np.int8(fold)),
               info=pd.DataFrame(info).assign(rep=rep, fold=fold, target=target), ks=ksd,
               leak=dict(n_P=len(task["P"]["wb"]), n_test=len(task["test"]["y"]), asserts="ok"), sel={str(k): v for k, v in sel.items()})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp"); pickle.dump(out, open(tmp, "wb")); tmp.replace(path)
    return str(path)


def _job(tf, pf, tkind, only, target, rep, fold, F, outdir):
    ct = make_ctx(tf, tkind, only); cp = make_ctx(pf)
    return one_task(ct, cp, target, rep, fold, F, outdir)


def summarize(out):
    rows = []
    for t in ("Chla", "TSS"):
        D = load(out, TAG, t)
        if D is None:
            continue
        bt = Boot(assemble(D))
        for a, b in ((("f_aug10", "B2"), ("f0", "B2")), (("fstar", "B2"), ("f0", "B2")), (("fstar", "TRC"), ("f0", "B2")), (("fstar", "TRC"), ("fstar", "B2"))):
            for kind in ("iscore", "cov_wb", "width"):
                r = diff(bt, a, b, kind)
                rows.append(dict(target=t, a=".".join(a), b=".".join(b), metric=kind, est=r["est"], lo=r["lo"], hi=r["hi"], p_le0=r["p_le0"], n_reps=r["n_reps"]))
    d = pd.DataFrame(rows); f = OUT / out / "xproc_contrasts.csv"; d.to_csv(f, index=False); print(d.to_string()); return d


def identity(out, ref):
    """Rows of the wrapper (test = pool = the table of `ref`) against the frozen run rows of the same (rep, fold): f0 / f_aug10 x B2, TRC, B1, B2_ins."""
    bad, n = 0, 0
    for f in sorted((OUT / out / "reps" / TAG).glob("*.pkl")):
        g = OUT / ref / "reps" / "loose_random" / f.name
        a, b = pickle.load(open(f, "rb")), pickle.load(open(g, "rb"))
        keep = ["B2", "TRC", "B1", "B2_ins"]
        ra = a["rows"][a["rows"]["base"].isin(["f0", "f_aug10"]) & a["rows"]["method"].isin(keep)].astype({"base": str, "method": str})
        rb = b["rows"][b["rows"]["base"].isin(["f0", "f_aug10"]) & b["rows"]["method"].isin(keep)].astype({"base": str, "method": str})
        m = ra.merge(rb, on=["i", "base", "method"], suffixes=("", "_ref"))
        assert len(m) == len(ra) == len(rb), (f.name, len(m), len(ra), len(rb))
        d = max(float(np.abs(m[c] - m[c + "_ref"]).max()) for c in ("cov", "inf", "w", "isc"))
        n += len(m); bad += int(d > 0)
        print(f.name, "rows", len(m), "max abs diff", d)
    print("IDENTITY", "PASS" if bad == 0 and n else "FAIL", n, "rows")
    return bad == 0 and n > 0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["run", "summarize", "identity"])
    ap.add_argument("--test-file"); ap.add_argument("--pool-file"); ap.add_argument("--out", required=True); ap.add_argument("--ref", default="acolite")
    ap.add_argument("--reps", type=int, default=20); ap.add_argument("--jobs", type=int, default=6); ap.add_argument("--targets", default="Chla,TSS")
    ap.add_argument("--test-kind", default="acolite", choices=["acolite", "sen2cor"], help="dev stand-in: sen2cor test pairs")
    ap.add_argument("--only-ids-file", default=None, help="dev stand-in: restrict test pairs to the GLORIA_IDs of this table")
    a = ap.parse_args()
    if a.cmd == "summarize":
        return summarize(a.out)
    if a.cmd == "identity":
        sys.exit(0 if identity(a.out, a.ref) else 2)
    only = set(pd.read_csv(a.only_ids_file)["GLORIA_ID"]) if a.only_ids_file else None
    ct = make_ctx(a.test_file, a.test_kind, only); cp = make_ctx(a.pool_file)
    ov = len(set(ct.pairs["scene"]) & set(cp.pairs["scene"])); assert ov > 0, "no scene names in common between test and pool tables"
    print(f"test pairs {len(ct.pairs)}, pool pairs {len(cp.pairs)}, common scenes {ov}", flush=True)
    outdir = OUT / a.out; outdir.mkdir(parents=True, exist_ok=True)
    tasks = [(t, r, k, F) for r in range(a.reps) for t in a.targets.split(",") for k, F in enumerate(R4.plan_folds(ct, t, "random", r))]
    Parallel(n_jobs=a.jobs)(delayed(_job)(a.test_file, a.pool_file, a.test_kind, only, t, r, k, F, str(outdir)) for t, r, k, F in tasks)
    print("done", len(tasks), "tasks")


if __name__ == "__main__":
    main()
