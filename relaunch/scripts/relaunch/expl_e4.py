"""E4 (input-side correction E4a, centred-residual augmentation E4b, SATREF, INDEX) and OVERLAP. EXPLORATORY, post hoc (EXPL_E4_ADDENDUM.md).
Imports the frozen r4a2 code, never edits it. Reuses the E2 wrapper protocol (loose, ACOLITE, same folds and seeds).
  py -3.14 scripts/relaunch/expl_e4.py check                 (one task per target: wrapper f0 and trc B2 rows == E2 pickles and confirmatory f0, f_aug10)
  py -3.14 scripts/relaunch/expl_e4.py run --reps 10 --jobs 6
  py -3.14 scripts/relaunch/expl_e4.py aggregate
  py -3.14 scripts/relaunch/expl_e4.py overlap [--rerun --reps 20 --jobs 5]
Per-task pickles: results/relaunch_r4a2/exploratory/E4/reps/loose_random/<target>_r<rep>_f<fold>.pkl (resumable)."""
import sys, time, pickle, argparse, copy
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts" / "relaunch"))
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import GroupKFold
import lightgbm as lgb
import expl_e23 as E2
from src.relaunch.r4a2 import run as RUN
from src.relaunch.r4a2.run import (build_task, Base, tuned, cq, Rec, TID, NAUG, K, BANDS6, wait_ok, OUT, SIGMA_PARAMS, BASE_FIXED, NJ_LGB)
from src.relaunch.r4a2.qmodel import TransportQ
from src.conformal.core import group_subsample

XD = OUT / "exploratory"; E4D = XD / "E4"
RD = E4D / "reps" / "loose_random"
CONF = OUT / "acolite" / "reps" / "loose_random"
MIN_PAIRS, MIN_WB = 20, 5


class IdxBase:
    """OLS on one index feature + LightGBM sigma on out-of-fold |residuals| (same machinery as Base)."""
    def __init__(self, kind, params, seed):
        self.kind, self.p, self.seed = kind, params, seed

    def F(self, X):
        X = np.asarray(X, float)
        if self.kind == "ndci":
            return ((X[:, 4] - X[:, 3]) / (X[:, 4] + X[:, 3]))[:, None]
        return np.log10(X[:, 3])[:, None]

    @staticmethod
    def _ols(F, y):
        A = np.c_[np.ones(len(F)), F]
        return np.linalg.lstsq(A, y, rcond=None)[0]

    def fit(self, X, y, g):
        F = self.F(X); self.c_ = self._ols(F, y)
        oof = np.zeros(len(y))
        for a, b in GroupKFold(3).split(F, groups=g):
            c = self._ols(F[a], y[a]); oof[b] = np.abs(y[b] - (c[0] + F[b, 0] * c[1]))
        self.s_ = lgb.LGBMRegressor(random_state=self.seed, n_jobs=NJ_LGB, **dict(SIGMA_PARAMS, **BASE_FIXED), objective="regression").fit(F, oof)
        self.floor_ = 0.1 * float(oof.mean())
        return self

    def f(self, X):
        return self.c_[0] + self.F(X)[:, 0] * self.c_[1]

    def sigma(self, X):
        return np.maximum(self.s_.predict(self.F(X)), self.floor_)


def conf_fstar(target, rep, k):
    p = pickle.load(open(CONF / f"{target}_r{rep:02d}_f{k}.pkl", "rb"))
    return str(p["tt"]["fstar"].iloc[0])


def run_task(target, rep, k, F):
    path = RD / f"{target}_r{rep:02d}_f{k}.pkl"
    if path.exists():
        return str(path)
    t0 = time.time(); wait_ok()
    ctx, seed, task = E2.prep(target, rep, k, F)
    T, C, P, te = task["T"], task["C"], task["P"], task["test"]
    y = te["y"]
    if len(y) < 3:
        return "skip"
    XT, yT, wbT, XC, yC, wbC = T["X"], T["y"], T["wb"], C["X"], C["y"], C["wb"]
    Xs, Xi = te["sat"], te["ins"]
    prm = tuned(target, 6)
    tq = TransportQ(K).fit(P["ins"], P["sat"], P["wb"], P["scene"])
    r_bar = np.median(np.log(P["sat"]) - np.log(P["ins"]), axis=0)               # band-wise median ln(sat/ins) over this fold's pool pairs
    Xs_c = Xs * np.exp(-r_bar)
    tqc = copy.deepcopy(tq); tqc.R_ = tq.R_ - r_bar                                # centred residual table (E4b)
    XtC = tq.perturb(XC, wbC, np.random.default_rng(seed + 11), nb=tq.neighbours(XC, wbC))
    rec = Rec(); info = []

    def train(Xa):
        n = len(Xa) // len(XT)
        return Base(BANDS6, prm, seed).fit(Xa, np.tile(yT, n), np.tile(wbT, n))

    def aug_with(q, rA):
        nb = q.neighbours(XT, wbT)
        return np.vstack([XT] + [q.perturb(XT, wbT, rA, nb=nb) for _ in range(NAUG)])

    def ivs(m, XCm, Xsat, Xins, name, extra=None, rows=("B2", "B1")):
        fC, sC = m.f(XCm), m.sigma(XCm)
        q2 = cq(np.abs(yC - fC) / sC); c1 = cq(np.abs(yC - fC))
        fs, ss = m.f(Xsat), m.sigma(Xsat); fi = m.f(Xins)
        if "B2" in rows: rec.add(name, "B2", fs - q2 * ss, fs + q2 * ss, y)
        if "B1" in rows: rec.add(name, "B1", fs - c1, fs + c1, y)
        d = dict(variant=name, q2=q2, mae_sat=float(np.mean(np.abs(y - fs))), mae_ins=float(np.mean(np.abs(y - fi))),
                 shift=float(np.median(np.abs(fs - fi))), mae_cal=float(np.mean(np.abs(yC - fC))))
        if extra: d.update(extra)
        info.append(d)

    m0 = train(XT)
    mt = train(aug_with(tq, np.random.default_rng(seed + 13)))
    ivs(m0, XC, Xs, Xi, "f0"); ivs(mt, XC, Xs, Xi, "trc")
    ex = dict(rbar_mean=float(r_bar.mean()), rbar_abs_max=float(np.abs(r_bar).max()), **{f"rbar_B{j+1}": float(r_bar[j]) for j in range(6)})
    ivs(m0, XC, Xs_c, Xi, "e4a_f0", ex); ivs(mt, XC, Xs_c, Xi, "e4a_trc", ex)
    mb = train(aug_with(tqc, np.random.default_rng(seed + 13)))
    ivs(mb, XC, Xs, Xi, "e4b", ex)
    # SATREF: satellite spectra and labels of pool pairs of the training / calibration water bodies only
    sat_ok = False
    pl = np.asarray(P["y"], float); pw = np.asarray(P["wb"])
    mtr = np.isin(pw, np.unique(wbT)) & np.isfinite(pl); mca = np.isin(pw, np.unique(wbC)) & np.isfinite(pl)
    if mtr.sum() >= MIN_PAIRS and len(set(pw[mtr])) >= MIN_WB and len(set(pw[mca])) >= MIN_WB:
        ci = np.flatnonzero(mca); sub = group_subsample(pw[ci], np.random.default_rng(seed + 7)); ci = ci[sub]
        ms = Base(BANDS6, prm, seed).fit(P["sat"][mtr], pl[mtr], pw[mtr])
        fC, sC = ms.f(P["sat"][ci]), ms.sigma(P["sat"][ci]); yCs = pl[ci]
        q2 = cq(np.abs(yCs - fC) / sC); c1 = cq(np.abs(yCs - fC))
        fs, ss = ms.f(Xs), ms.sigma(Xs)
        rec.add("satref", "B2", fs - q2 * ss, fs + q2 * ss, y); rec.add("satref", "B1", fs - c1, fs + c1, y)
        info.append(dict(variant="satref", q2=q2, mae_sat=float(np.mean(np.abs(y - fs))), n_train=int(mtr.sum()), n_train_wb=len(set(pw[mtr])), n_cal=len(ci), n_cal_wb=len(set(pw[ci])), mae_cal=float(np.mean(np.abs(yCs - fC)))))
        sat_ok = True
    # INDEX
    kind = "ndci" if target == "Chla" else "tss_red"
    mi = IdxBase(kind, prm, seed).fit(XT, yT, wbT)
    ivs(mi, XC, Xs, Xi, "idx")
    fstar = conf_fstar(target, rep, k)
    tt = pd.DataFrame({"i": np.arange(len(y), dtype=np.int16), "wb": te["wb"], "scene": te["scene"]})
    out = dict(rows=rec.frame().assign(rep=np.int8(rep), fold=np.int8(k)), tt=tt.assign(rep=np.int8(rep), fold=np.int8(k), fstar=fstar),
               info=pd.DataFrame(info).assign(rep=rep, fold=k, target=target, fstar=fstar), leak=dict(n_P_wb=len(set(P["wb"])), n_test=len(y), satref=sat_ok, asserts="ok"))
    RD.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp"); pickle.dump(out, open(tmp, "wb")); tmp.replace(path)
    print(f"[E4 {target}] rep {rep} fold {k} done in {time.time() - t0:.0f}s satref={sat_ok}", flush=True)
    return str(path)


def load_rows(target):
    P = [pickle.load(open(f, "rb")) for f in sorted(RD.glob(f"{target}_r*_f*.pkl"))]
    rows = pd.concat([p["rows"] for p in P], ignore_index=True); tt = pd.concat([p["tt"] for p in P], ignore_index=True)
    info = pd.concat([p["info"] for p in P], ignore_index=True)
    for c in ("base", "method"):
        rows[c] = rows[c].astype(str)
    R = rows.merge(tt[["rep", "fold", "i", "wb", "fstar"]], on=["rep", "fold", "i"], how="left")
    # f*: the frozen label-free selected base of the confirmatory run (f0 or f_aug10 == trc)
    fs = R[R.base.eq("f0") & R.fstar.eq("f0") | R.base.eq("trc") & R.fstar.eq("f_aug10")].assign(base="fstar")
    e4 = R[R.base.eq("e4a_f0") & R.fstar.eq("f0") | R.base.eq("e4a_trc") & R.fstar.eq("f_aug10")].assign(base="e4a_fstar")
    return pd.concat([R, fs, e4], ignore_index=True), info


def check(target):
    """wrapper f0 and trc B2 rows vs the E2 pickles (E2's own f0 and trc) and the confirmatory f0, f_aug10 B2 rows."""
    R, _ = load_rows(target)
    res = []
    reps = set(R["rep"].unique().tolist())
    E2R, _ = E2.load_rows("noise", target)
    c = E2.conf_rows(target, reps)
    for v, cb in (("f0", "f0"), ("trc", "f_aug10")):
        a = R[(R.base == v) & (R.method == "B2")].set_index(["rep", "fold", "i"]).sort_index()
        b = E2R[(E2R.base == v) & (E2R.method == "B2")].set_index(["rep", "fold", "i"]).sort_index().loc[a.index]
        d = c[(c.base == cb) & (c.method == "B2")].set_index(["rep", "fold", "i"]).sort_index().loc[a.index]
        for nm, o in (("E2", b), ("confirmatory", d)):
            dif = max(float(np.abs(a[k].astype(float) - o[k].astype(float)).max()) for k in ("cov", "w", "isc"))
            res.append(dict(target=target, variant=v, vs=nm, rows=len(a), max_abs_diff=dif, match=dif == 0.0))
    return pd.DataFrame(res)


def aggregate():
    from src.relaunch.r4a2.analyze import Boot, one, diff
    order = ["f0", "trc", "fstar", "e4a_f0", "e4a_fstar", "e4b", "satref", "idx"]
    contr = [("e4a_f0", "fstar"), ("e4a_f0", "trc"), ("e4a_f0", "f0"), ("e4a_fstar", "fstar"), ("e4b", "trc"), ("e4b", "fstar"), ("e4b", "f0"),
             ("satref", "trc"), ("satref", "f0"), ("satref", "fstar"), ("idx", "f0"), ("idx", "fstar"), ("trc", "f0"), ("fstar", "f0")]
    ck = []
    for t in ("Chla", "TSS"):
        R, info = load_rows(t); bt = Boot(R); out = []
        ck.append(check(t))
        for v in order:
            if not ((R.base == v) & (R.method == "B2")).any():
                continue
            row = dict(target=t, variant=v)
            for meth in ("B2", "B1"):
                for kind in ("cov_wb", "iscore", "width"):
                    r = one(bt, (v, meth), kind); pre = "" if meth == "B2" else "b1_"
                    row[pre + kind] = r["est"]; row[pre + kind + "_lo"] = r["lo"]; row[pre + kind + "_hi"] = r["hi"]
            row["n_reps"] = one(bt, (v, "B2"), "iscore")["n_reps"]
            vi = v if v not in ("fstar", "e4a_fstar") else None
            if vi is None:
                sel = info[info.variant.isin(["f0", "trc"] if v == "fstar" else ["e4a_f0", "e4a_trc"])]
                sel = sel[(sel.variant.eq("f0") & sel.fstar.eq("f0")) | (sel.variant.eq("trc") & sel.fstar.eq("f_aug10")) | (sel.variant.eq("e4a_f0") & sel.fstar.eq("f0")) | (sel.variant.eq("e4a_trc") & sel.fstar.eq("f_aug10"))]
                iv = sel
            else:
                iv = info[info.variant == v]
            for c in ("mae_sat", "mae_ins", "shift", "n_train", "n_train_wb", "n_cal", "n_cal_wb"):
                if c in iv.columns and iv[c].notna().any():
                    row[c] = float(iv[c].mean())
            out.append(row)
        df = pd.DataFrame(out); fn = E4D / f"E4_variants_expl_{t}.csv"; df.to_csv(fn, index=False)
        cr = []
        for a_, b_ in contr:
            if not (((R.base == a_) & (R.method == "B2")).any() and ((R.base == b_) & (R.method == "B2")).any()):
                continue
            for meth in ("B2", "B1"):
                for kind in ("iscore", "cov_wb", "width"):
                    d = diff(bt, (a_, meth), (b_, meth), kind)
                    cr.append(dict(target=t, a=a_, b=b_, method=meth, metric=kind, est=d["est"], lo=d["lo"], hi=d["hi"], n_reps=d["n_reps"]))
        pd.DataFrame(cr).to_csv(E4D / f"E4_contrasts_expl_{t}.csv", index=False)
        # r_bar summary
        rb = info[info.variant == "e4a_f0"][[c for c in info.columns if c.startswith("rbar_")]].mean()
        rb.to_frame("mean_over_folds").assign(target=t).reset_index(names="band").to_csv(E4D / f"E4_rbar_expl_{t}.csv", index=False)
        pd.set_option("display.width", 250)
        print(df.round(3).to_string()); print(pd.DataFrame(cr).query("method=='B2' and metric=='iscore'").round(3).to_string(), flush=True)
    ck = pd.concat(ck); ck.to_csv(E4D / "E4_check_expl.csv", index=False); print(ck.to_string())


def tasks(reps):
    return E2.tasks(reps)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "check", "aggregate"]); ap.add_argument("--reps", type=int, default=10); ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    if a.cmd == "check":
        for t in ("Chla", "TSS"):
            for x in tasks(1)[:0] or [x for x in tasks(1) if x[0] == t][:1]:
                run_task(*x)
    elif a.cmd == "aggregate":
        aggregate()
    else:
        TK = tasks(a.reps); print(len(TK), "tasks", flush=True)
        Parallel(n_jobs=min(a.jobs, 6))(delayed(run_task)(*x) for x in TK)
