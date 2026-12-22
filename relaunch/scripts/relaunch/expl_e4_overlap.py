"""OVERLAP (G3 S10): AquaCorr clusters within 5 km of any pool pair site; optional rerun of the AquaCorr replicate without those water bodies in the pool. EXPLORATORY.
  py -3.14 scripts/relaunch/expl_e4_overlap.py count
  py -3.14 scripts/relaunch/expl_e4_overlap.py rerun --reps 20 --jobs 5
  py -3.14 scripts/relaunch/expl_e4_overlap.py analyze"""
import sys, argparse, pickle, types
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
from sklearn.neighbors import BallTree
from joblib import Parallel, delayed
from src.relaunch.r4a2 import run as RUN
from src.relaunch.r4a2.run import get_ctx, OUT, GLORIA
from src.relaunch.r4 import data as D4

XD = OUT / "exploratory" / "E4"
AF = str(ROOT / "results" / "fullband" / "acolite_input.csv")
ARGS = dict(input="acolite", protocol="loose", acolite_file=AF, acolite_rhow=False)
EARTH_KM = 6371.0
KM = 5.0


def pool_sites():
    ctx = get_ctx(ARGS); p = ctx.pairs
    g = pd.read_parquet(GLORIA, columns=["GLORIA_ID", "Latitude", "Longitude"]).drop_duplicates("GLORIA_ID")
    return p[["GLORIA_ID", "wb"]].merge(g, on="GLORIA_ID", how="left")


def aq_sites(target):
    t, _ = D4.build_test(target, D4.base_rows())
    return t.groupby("cluster", as_index=False)[["lat", "lon"]].first(), t


def count():
    ps = pool_sites(); assert ps[["Latitude", "Longitude"]].notna().all().all()
    tree = BallTree(np.radians(ps[["Latitude", "Longitude"]].to_numpy()), metric="haversine")
    res, bad_wb, rm = [], set(), []
    for t in ("Chla", "TSS"):
        cl, tt = aq_sites(t)
        # all test sites (not only the first of a cluster)
        s = tt.groupby("site_id", as_index=False)[["lat", "lon", "cluster"]].first()
        ix = tree.query_radius(np.radians(s[["lat", "lon"]].to_numpy()), r=KM / EARTH_KM)
        hit = np.array([len(i) > 0 for i in ix])
        cl_hit = sorted(set(s.loc[hit, "cluster"]))
        wbs = set(ps["wb"].iloc[np.concatenate([i for i in ix if len(i)])]) if hit.any() else set()
        bad_wb |= wbs; rm += [dict(target=t, wb=w) for w in sorted(wbs)]
        res.append(dict(target=t, n_clusters=int(s["cluster"].nunique()), n_sites=len(s), n_clusters_within_5km=len(cl_hit), n_sites_within_5km=int(hit.sum()), n_pool_wb_affected=len(wbs),
                        n_pool_pairs_affected=int(ps["wb"].isin(wbs).sum())))
    r = pd.DataFrame(res); r["n_pool_pairs"] = len(ps); r["n_pool_wb"] = ps["wb"].nunique()
    r.to_csv(XD / "OVERLAP_count_expl.csv", index=False)
    pd.DataFrame(rm, columns=["target", "wb"]).to_csv(XD / "OVERLAP_pool_wb_removed_expl.csv", index=False)
    # cross-check with site_coords.csv centroids (water-body level)
    sc = pd.read_csv(OUT / "figdata" / "site_coords.csv"); scp = sc[sc.role.str.contains("pair")]
    print(r.to_string()); print("site_coords pair rows", len(scp), "pool wb in site_coords:", int(ps["wb"].drop_duplicates().isin(scp["water_body"]).sum()), "of", ps["wb"].nunique())
    ac = sc[sc.role.str.contains("AquaCorr")]
    if len(ac):
        tr = BallTree(np.radians(scp[["lat", "lon"]].to_numpy()), metric="haversine")
        h = tr.query_radius(np.radians(ac[["lat", "lon"]].to_numpy()), r=KM / EARTH_KM)
        print("site_coords check: AquaCorr cluster centroids within 5 km of a pair-wb centroid:", int(sum(len(i) > 0 for i in h)), "of", len(ac))
    return r, rm


def rerun(reps, jobs):
    r, rm = count()
    ctx = get_ctx(ARGS); CT = {}
    for t in ("Chla", "TSS"):
        bad = {x["wb"] for x in rm if x["target"] == t}
        c2 = types.SimpleNamespace(**dict(vars(ctx))); c2.pairs = ctx.pairs[~ctx.pairs["wb"].isin(bad)].reset_index(drop=True); CT[t] = c2
        print(t, "pool pairs", len(ctx.pairs), "->", len(c2.pairs), flush=True)
    # run_aquacorr_rep calls get_ctx(args) with no target: route through a per-call target flag
    def job(t, rp):
        RUN.get_ctx = lambda args: CT[t]
        return RUN.run_aquacorr_rep(dict(ARGS, outdir=str(XD / "aq_nooverlap")), t, rp, "aquacorr")
    # sequential per target (the patched context is a module global), parallel over reps inside a target
    for t in ("Chla",):   # TSS has 0 overlapping clusters: its result is unchanged by construction
        RUN.get_ctx = lambda args, c=CT[t]: c
        Parallel(n_jobs=min(jobs, 5), backend="threading")(delayed(RUN.run_aquacorr_rep)(dict(ARGS, outdir=str(XD / "aq_nooverlap")), t, rp, "aquacorr") for rp in range(reps))


def analyze():
    from src.relaunch.r4a2.analyze import Boot, one, diff, assemble
    out = []
    for lab, root in (("frozen", OUT / "aquacorr_acolite"), ("nooverlap", XD / "aq_nooverlap")):
        for t in ("Chla", "TSS"):
            fs = sorted((root / "reps" / "aquacorr").glob(f"{t}_r*_f*.pkl"))
            if not fs: continue
            P = [pickle.load(open(f, "rb")) for f in fs]
            Dd = dict(rows=pd.concat([p["rows"] for p in P], ignore_index=True), tt=pd.concat([p["tt"] for p in P], ignore_index=True), mrows=None)
            R = assemble(Dd); bt = Boot(R)
            d = diff(bt, ("fstar", "TRC"), ("fstar", "B2"), "iscore")
            row = dict(set=lab, target=t, n_reps=len(fs), h14_est=d["est"], h14_lo=d["lo"], h14_hi=d["hi"])
            for k in ("B2", "TRC"):
                for kind in ("cov_wb", "iscore", "width"):
                    r = one(bt, ("fstar", k), kind); row[f"{k}_{kind}"] = r["est"]
            out.append(row)
    df = pd.DataFrame(out); df.to_csv(XD / "OVERLAP_H14_expl.csv", index=False); print(df.round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["count", "rerun", "analyze"]); ap.add_argument("--reps", type=int, default=20); ap.add_argument("--jobs", type=int, default=5)
    a = ap.parse_args()
    {"count": count, "analyze": analyze}.get(a.cmd, lambda: rerun(a.reps, a.jobs))()
