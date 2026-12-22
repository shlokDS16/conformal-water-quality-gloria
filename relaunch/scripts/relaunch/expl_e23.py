"""E2 (noise-law sensitivity) and E3 (pool size) of the training-side fix. EXPLORATORY (G2_DECISION s.5). Imports the frozen r4a2 code, never edits it.
  py -3.14 scripts/relaunch/expl_e23.py run --mode noise|poolsize --reps N --jobs J
  py -3.14 scripts/relaunch/expl_e23.py check            (one task per target: trc variant must equal confirmatory f_aug10 B2 rows)
  py -3.14 scripts/relaunch/expl_e23.py aggregate --mode noise|poolsize
Per-task pickles: results/relaunch_r4a2/exploratory/E2|E3/reps/loose_random/<target>_r<rep>_f<fold>.pkl (resumable)."""
import sys, time, pickle, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from src.relaunch.r4a2.run import get_ctx, plan_folds, build_task, Base, tuned, cq, Rec, TID, NAUG, K, BANDS6, wait_ok, OUT
from src.relaunch.r4a2.qmodel import TransportQ

AF = str(ROOT / "results" / "fullband" / "acolite_input.csv")
XD = OUT / "exploratory"
ARGS = dict(input="acolite", protocol="loose", acolite_file=AF, acolite_rhow=False)
S_LEVELS = [0.05, 0.1, 0.2, 0.4]
MAUG = [5, 10, 20, 40]
NDRAWS = 3


def d_(mode): return XD / ("E2" if mode == "noise" else "E3") / "reps" / "loose_random"


def prep(target, rep, k, F):
    ctx = get_ctx(ARGS)
    seed = 1000 * rep + 10 * k + TID[target]
    task = build_task(ctx, target, F, seed)          # leakage asserts run here
    return ctx, seed, task


def run_task(mode, target, rep, k, F):
    path = d_(mode) / f"{target}_r{rep:02d}_f{k}.pkl"
    if path.exists():
        return str(path)
    t0 = time.time(); wait_ok()
    ctx, seed, task = prep(target, rep, k, F)
    T, C, P, te, W = task["T"], task["C"], task["P"], task["test"], task["W"]
    y = te["y"]
    if len(y) < 3:
        return "skip"
    XT, yT, wbT, XC, yC, wbC = T["X"], T["y"], T["wb"], C["X"], C["y"], C["wb"]
    Xs, Xi = te["sat"], te["ins"]
    prm = tuned(target, 6)
    tq = TransportQ(K).fit(P["ins"], P["sat"], P["wb"], P["scene"])
    XtC = tq.perturb(XC, wbC, np.random.default_rng(seed + 11), nb=tq.neighbours(XC, wbC))   # shared TRC draw, as in run.core
    rec = Rec(); info = []

    def train(Xa):
        n = len(Xa) // len(XT)
        return Base(BANDS6, prm, seed).fit(Xa, np.tile(yT, n), np.tile(wbT, n))

    def intervals(m):
        fC, sC = m.f(XC), m.sigma(XC)
        q2 = cq(np.abs(yC - fC) / sC); c1 = cq(np.abs(yC - fC))
        fs, ss = m.f(Xs), m.sigma(Xs); fi, si = m.f(Xi), m.sigma(Xi)
        return dict(B2=(fs - q2 * ss, fs + q2 * ss), B2_ins=(fi - q2 * si, fi + q2 * si), B1=(fs - c1, fs + c1)), \
            dict(q2=q2, mae_sat=float(np.mean(np.abs(y - fs))), mae_ins=float(np.mean(np.abs(y - fi))),
                 shift=float(np.median(np.abs(fs - fi))), medae_pert_cal=float(np.median(np.abs(yC - m.f(XtC)))))

    def aug_with(q, rA):
        nb = q.neighbours(XT, wbT)
        return np.vstack([XT] + [q.perturb(XT, wbT, rA, nb=nb) for _ in range(NAUG)])

    if mode == "noise":
        V = {"f0": None}
        gen = lambda s: (lambda rA: np.vstack([XT] + [XT * np.exp(rA.normal(0, s, XT.shape)) for _ in range(NAUG)]))
        spec = [("f0", np.nan), ("trc", np.nan), ("iid", np.nan), ("gauss", np.nan), ("wrongproc", np.nan), ("xfree", np.nan)] + [(f"gen{s}", s) for s in S_LEVELS]
        for v, s in spec:
            tv = time.time(); rA = np.random.default_rng(seed + 13)
            if v == "f0": m = train(XT)
            elif v == "trc": m = train(aug_with(tq, rA))
            elif v in ("iid", "gauss"): m = train(aug_with(TransportQ(K, v).fit(P["ins"], P["sat"], P["wb"], P["scene"]), rA))
            elif v == "wrongproc": m = train(aug_with(TransportQ(K).fit(W["ins"], W["sat"], W["wb"], W["scene"]), rA))
            elif v == "xfree": m = train(aug_with(TransportQ(10 ** 6).fit(P["ins"], P["sat"], P["wb"], P["scene"]), rA))
            else: m = train(gen(s)(rA))
            iv, inf = intervals(m)
            for meth, (lo, hi) in iv.items():
                rec.add(v, meth, lo, hi, y)
            info.append(dict(variant=v, s=s, fit_s=round(time.time() - tv, 1), **inf))
    else:
        pw = np.unique(P["wb"])
        # references: f0 and the full pool (TransportQ fitted on all of P) = trc
        for v in ("f0", "full"):
            rA = np.random.default_rng(seed + 13)
            m = train(XT if v == "f0" else aug_with(tq, rA)); iv, inf = intervals(m)
            for meth, (lo, hi) in iv.items():
                rec.add(v, meth, lo, hi, y)
            info.append(dict(variant=v, m_aug=np.nan, **inf, n_pairs=len(P["wb"]), small=float(tq.small_), n_wb=len(pw)))
        for ma in MAUG:
            if len(pw) < ma:
                continue
            L = {k_: ([], []) for k_ in ("B2", "B2_ins", "B1")}; ii = []
            for d in range(NDRAWS):
                rs = np.random.default_rng(seed * 1000 + d * 7 + ma)
                ch = rs.choice(pw, ma, replace=False); msk = np.isin(P["wb"], ch)
                tm = TransportQ(K).fit(P["ins"][msk], P["sat"][msk], P["wb"][msk], P["scene"][msk])
                m = train(aug_with(tm, np.random.default_rng(seed + 13))); iv, inf = intervals(m)
                for meth, (lo, hi) in iv.items():
                    L[meth][0].append(lo); L[meth][1].append(hi)
                ii.append(dict(inf, n_pairs=int(msk.sum()), small=float(tm.small_)))
            for meth, (lo, hi) in L.items():
                rec.add_draws(f"m{ma}", meth, np.array(lo), np.array(hi), y)
            info.append(dict(variant=f"m{ma}", m_aug=ma, n_wb=len(pw), **{k_: float(np.mean([x[k_] for x in ii])) for k_ in ii[0]}))
    tt = pd.DataFrame({"i": np.arange(len(y), dtype=np.int16), "wb": te["wb"], "scene": te["scene"]})
    out = dict(rows=rec.frame().assign(rep=np.int8(rep), fold=np.int8(k)), tt=tt.assign(rep=np.int8(rep), fold=np.int8(k)),
               info=pd.DataFrame(info).assign(rep=rep, fold=k, target=target), leak=dict(n_P_wb=len(set(P["wb"])), n_test=len(y), asserts="ok"))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp"); pickle.dump(out, open(tmp, "wb")); tmp.replace(path)
    print(f"[{mode} {target}] rep {rep} fold {k} done in {time.time() - t0:.0f}s", flush=True)
    return str(path)


def tasks(reps, targets=("Chla", "TSS")):
    ctx = get_ctx(ARGS); out = []
    for r in range(reps):
        for t in targets:
            for k, F in enumerate(plan_folds(ctx, t, "random", r)):
                out.append((t, r, k, F))
    return out


def load_rows(mode, target):
    P = [pickle.load(open(f, "rb")) for f in sorted(d_(mode).glob(f"{target}_r*_f*.pkl"))]
    rows = pd.concat([p["rows"] for p in P], ignore_index=True)
    tt = pd.concat([p["tt"] for p in P], ignore_index=True)
    info = pd.concat([p["info"] for p in P], ignore_index=True)
    for c in ("base", "method"):
        rows[c] = rows[c].astype(str)
    R = rows.merge(tt[["rep", "fold", "i", "wb"]], on=["rep", "fold", "i"], how="left")
    return R, info


def conf_rows(target, reps):
    P = []
    for f in sorted((OUT / "acolite" / "reps" / "loose_random").glob(f"{target}_r*_f*.pkl")):
        p = pickle.load(open(f, "rb"))
        if int(p["rows"]["rep"].iloc[0]) in reps:
            P.append(p["rows"])
    r = pd.concat(P, ignore_index=True)
    for c in ("base", "method"):
        r[c] = r[c].astype(str)
    return r


def check_trc(mode_rows, target):
    reps = set(mode_rows["rep"].unique().tolist())
    a = mode_rows[(mode_rows.base == "trc") & (mode_rows.method == "B2")].set_index(["rep", "fold", "i"]).sort_index()
    c = conf_rows(target, reps); c = c[(c.base == "f_aug10") & (c.method == "B2")].set_index(["rep", "fold", "i"]).sort_index()
    c = c.loc[a.index]
    dif = max(float(np.abs(a[k].astype(float) - c[k].astype(float)).max()) for k in ("cov", "w", "isc"))
    return len(a), dif


def aggregate(mode):
    from src.relaunch.r4a2.analyze import Boot, one, diff
    for t in ("Chla", "TSS"):
        R, info = load_rows(mode, t)
        if mode == "noise":
            gens = [f"gen{s}" for s in S_LEVELS]
            ii = info[info.variant.isin(gens)]
            pick = ii.loc[ii.groupby(["rep", "fold"])["medae_pert_cal"].idxmin()][["rep", "fold", "variant"]].rename(columns={"variant": "pv"})
            sel = R.merge(pick, on=["rep", "fold"]); sel = sel[sel.base == sel.pv].drop(columns="pv").assign(base="gen_sel")
            R = pd.concat([R, sel], ignore_index=True)
            pi = info.merge(pick, on=["rep", "fold"]); pi = pi[pi.variant == pi.pv].assign(variant="gen_sel", s=np.nan).drop(columns="pv")
            info = pd.concat([info, pi], ignore_index=True)
            ref = "trc"; order = ["f0", "trc", "iid", "gauss", "wrongproc", "xfree"] + gens + ["gen_sel"]
        else:
            ref = "full"; order = ["f0", "full"] + [f"m{m}" for m in MAUG]
        bt = Boot(R); out = []
        for v in order:
            if not ((R.base == v) & (R.method == "B2")).any():
                continue
            row = dict(target=t, variant=v, mode="E2" if mode == "noise" else "E3")
            for kind in ("cov_wb", "iscore", "width"):
                r = one(bt, (v, "B2"), kind); row[kind] = r["est"]; row[kind + "_lo"] = r["lo"]; row[kind + "_hi"] = r["hi"]
            row["b1_iscore"] = one(bt, (v, "B1"), "iscore")["est"]
            row["delta_AC"] = diff(bt, (v, "B2_ins"), (v, "B2"), "cov_wb")["est"]
            for nm, o in (("f0", "f0"), (ref, ref)):
                d = diff(bt, (v, "B2"), (o, "B2"), "iscore")
                row[f"d_iscore_vs_{'trc' if nm == 'trc' else ('fullpool' if nm == 'full' else 'f0')}"] = d["est"]
                row[f"d_iscore_vs_{'trc' if nm == 'trc' else ('fullpool' if nm == 'full' else 'f0')}_lo"] = d["lo"]
                row[f"d_iscore_vs_{'trc' if nm == 'trc' else ('fullpool' if nm == 'full' else 'f0')}_hi"] = d["hi"]
            iv = info[info.variant == v]
            for c in ("s", "m_aug", "mae_sat", "mae_ins", "shift", "medae_pert_cal", "n_pairs", "small", "n_wb"):
                if c in iv.columns and iv[c].notna().any():
                    row[c] = float(iv[c].mean())
            row["n_reps"] = one(bt, (v, "B2"), "iscore")["n_reps"]
            out.append(row)
        df = pd.DataFrame(out)
        fn = XD / (f"E2_noise_law_expl_{t}.csv" if mode == "noise" else f"E3_pool_size_expl_{t}.csv")
        df.to_csv(fn, index=False); print(fn.name, len(df), flush=True)
        pd.set_option("display.width", 250); print(df.round(3).to_string(), flush=True)
        if mode == "noise":
            n, dif = check_trc(R[R.base != "gen_sel"], t)
            print("CHECK trc vs confirmatory f_aug10 B2 (all reps)", t, n, dif, flush=True)
            pd.DataFrame([dict(target=t, rows=n, max_abs_diff=dif, match=dif < 1e-6)]).to_csv(XD / f"E2_check_expl_{t}.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "check", "aggregate"]); ap.add_argument("--mode", default="noise", choices=["noise", "poolsize"])
    ap.add_argument("--reps", type=int, default=10); ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    if a.cmd == "check":
        for t in ("Chla", "TSS"):
            tk = [x for x in tasks(1, (t,))][:1]
            for x in tk:
                run_task("noise", t, x[1], x[2], x[3])
            R, _ = load_rows("noise", t)
            print("CHECK trc vs confirmatory f_aug10 B2", t, "rows/maxabsdiff:", check_trc(R, t), flush=True)
    elif a.cmd == "aggregate":
        aggregate(a.mode)
    elif a.cmd == "run":
        TK = tasks(a.reps)
        print(len(TK), "tasks", flush=True)
        Parallel(n_jobs=min(a.jobs, 6))(delayed(run_task)(a.mode, t, r, k, F) for t, r, k, F in TK)
