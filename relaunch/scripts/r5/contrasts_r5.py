"""R5 contrasts and the 8 primary tests (PREREG_R5 s.2). Reads the frozen per-sample pickles of results/relaunch_r4a2/r5_{N,C,P}/ through the frozen
load / assemble / Boot / diff / one (same code path and same Boot seed as scripts/relaunch/expl_e1_attribution.py); no refit, no edit of frozen files.
Writes results/relaunch_r4a2/r5_analysis/{primary.csv, contrasts.csv, holm.csv, setC_on_N.csv, repro_check.csv}.
  py -3.14 scripts/r5/contrasts_r5.py                       # all sets whose outputs exist (missing sets skipped)
  py -3.14 scripts/r5/contrasts_r5.py --validate-r4a2       # reproduction check on the R4A2 ACOLITE outputs; writes validate_r4a2.csv only
p-value: the frozen diff() p_le0 = (1 + #{boot diff >= 0}) / (B + 1), the one-sided bootstrap p used for H15 (alternative: diff < 0).
Primary verdict = the frozen H14b rule: CI upper < 0 and infinite share of the first method <= 0.5. Holm-adjusted p over the fixed family of 8
(a test that cannot be run enters with p = 1)."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.relaunch.r4a2.analyze import load, assemble, Boot, diff, one  # noqa: E402

RES = ROOT / "results" / "relaunch_r4a2"
AD = RES / "r5_analysis"
LT = ("terc_true", 0)
C = [(("fstar", "B2"), ("f0", "B2")), (("fstar", "B1"), ("f0", "B1")), (("fstar", "B1"), ("fstar", "B2")),
     (("fstar", "TRC"), ("fstar", "B2")), (("fstar", "TRC"), ("f0", "B2")),
     (("fstar", "B2"), ("fstar", "B4_m10")), (("fstar", "B2"), ("fstar", "B4_m20")),
     (("fstar", "B2"), ("fstar", "TRC_m10")), (("fstar", "B2"), ("fstar", "B4all_m10")),
     (("fstar", "B2", LT), ("f0", "B2", LT))]          # identical to expl_e1_attribution.py
H14, H14B, P3 = C[3], C[4], C[0]
KINDS = ("iscore", "cov_wb", "width")
TARGETS = ("Chla", "TSS")
lab = lambda k: ".".join(str(x) if not isinstance(x, tuple) else f"{x[0]}={x[1]}" for x in k)


def contrast_rows(bt, set_, tag, t):
    rows = []
    for a, b in C:
        for kind in KINDS:
            r = diff(bt, a, b, kind)
            rows.append(dict(set=set_, tag=tag, target=t, a=lab(a), b=lab(b), metric=kind, est=r["est"], lo=r["lo"], hi=r["hi"], p_le0=r["p_le0"], n_reps=r["n_reps"]))
    return rows


def primary_row(bt, test, set_, t, a, b, nwb_counts):
    r = diff(bt, a, b, "iscore")
    inf = one(bt, a, "inf")["est"]
    ok = bool(r["hi"] < 0 and not inf > 0.5)
    R = bt.R
    nwb = int(R.loc[(R["base"] == "fstar") & (R["method"] == "B2"), "wb"].nunique())
    n_cnt = nwb_counts.get((set_, t))
    min20 = (n_cnt if n_cnt is not None else nwb) >= 20
    return dict(test=test, set=set_, target=t, contrast=f"{lab(a)} - {lab(b)}", metric="iscore", est=r["est"], lo=r["lo"], hi=r["hi"], p_one_sided=r["p_le0"],
                inf_share_first=inf, verdict=("supported" if ok else "not supported") if min20 else "descriptive only (< 20 WB)", n_wb_test_data=nwb,
                n_wb_labelled_counts=n_cnt, min20_pass=bool(min20), n_reps=r["n_reps"])


def holm_adjust(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p); adj = np.empty(m); run = 0.0
    for rank, j in enumerate(o):
        run = max(run, (m - rank) * p[j]); adj[j] = min(1.0, run)
    return adj


def counts_map():
    f = RES / "r5_inputs" / "counts.csv"
    if not f.exists():
        return {}
    c = pd.read_csv(f); c = c[c["protocol"] == "loose"]
    return {(r["set"], r["target"]): int(r["n_wb_labelled"]) for _, r in c.iterrows()}


def repro_check(bt, hy_file, set_, t):
    """H14 and H14b reproduction against the frozen hypotheses CSV of the same analysis directory (est, lo, hi to 1e-9)."""
    if not hy_file.exists():
        return []
    h = pd.read_csv(hy_file).set_index("hyp"); out = []
    for nm, (a, b) in (("H14", H14), ("H14b", H14B)):
        r = diff(bt, a, b, "iscore")
        good = all(np.isclose(r[k], h.loc[nm, k], rtol=0, atol=1e-9) for k in ("est", "lo", "hi"))
        out.append(dict(set=set_, target=t, hyp=nm, est=r["est"], frozen_est=h.loc[nm, "est"], lo=r["lo"], frozen_lo=h.loc[nm, "lo"], hi=r["hi"], frozen_hi=h.loc[nm, "hi"], match=bool(good)))
    return out


def validate():
    AD.mkdir(parents=True, exist_ok=True)
    led = pd.read_csv(RES / "ledger_core.csv").set_index("key")
    e1 = pd.read_csv(RES / "exploratory" / "E1_attribution_expl.csv")
    rows, chk, ok = [], [], True
    for t in TARGETS:
        D = load("acolite", "loose_random", t); bt = Boot(assemble(D))
        mine = pd.DataFrame(contrast_rows(bt, "acolite", "loose_random", t))
        ref = e1[(e1["tag"] == "loose_random") & (e1["target"] == t)]
        m = mine.merge(ref, on=["a", "b", "metric"], suffixes=("", "_e1"))
        assert len(m) == len(mine) == len(ref), (len(m), len(mine), len(ref))
        for c in ("est", "lo", "hi", "p_le0"):
            both_nan = m[c].isna() & m[f"{c}_e1"].isna()
            good = both_nan | np.isclose(m[c], m[f"{c}_e1"], rtol=0, atol=1e-9)
            ok &= bool(good.all()); rows.append(dict(target=t, column=c, rows=len(m), all_match=bool(good.all()), max_abs_diff=float(np.nanmax(np.abs(m[c] - m[f"{c}_e1"])))))
        for nm, (a, b) in (("H14", H14), ("H14b", H14B)):
            r = diff(bt, a, b, "iscore"); L = led.loc[f"acolite_loose.{t}.hyp.{nm}"]
            g = all(np.isclose(r[k], L[k], rtol=0, atol=1e-9) for k in ("est", "lo", "hi")); ok &= bool(g)
            chk.append(dict(target=t, hyp=nm, est=r["est"], ledger_est=L["est"], lo=r["lo"], ledger_lo=L["lo"], hi=r["hi"], ledger_hi=L["hi"], match=bool(g)))
        chk += [dict(target=t, hyp="hyp_csv_" + x["hyp"], match=x["match"]) for x in repro_check(bt, RES / "acolite" / "analysis" / "loose_random" / f"hypotheses_{t}.csv", "acolite", t)]
        ok &= all(x["match"] for x in chk if x["hyp"].startswith("hyp_csv_") and x["target"] == t)
    pd.DataFrame(rows).to_csv(AD / "validate_r4a2_vs_E1.csv", index=False); pd.DataFrame(chk).to_csv(AD / "validate_r4a2_vs_ledger.csv", index=False)
    print(pd.DataFrame(rows).to_string()); print(pd.DataFrame(chk).to_string()); print("VALIDATION", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 2)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--validate-r4a2", action="store_true"); ap.add_argument("--tag", default="loose_random")
    ap.add_argument("--test-map", default=None, help="TEST ONLY, e.g. N:acolite,C:acolite: read these out dirs for the sets and write to --analysis-dir")
    ap.add_argument("--analysis-dir", default=None); ap.add_argument("--scenes-n-file", default=None)
    a = ap.parse_args()
    global AD
    if a.analysis_dir:
        AD = RES / a.analysis_dir
    outmap = {S: f"r5_{S}" for S in "NCP"}
    if a.test_map:
        outmap.update(dict(x.split(":") for x in a.test_map.split(",")))
    if a.validate_r4a2:
        return validate()
    AD.mkdir(parents=True, exist_ok=True)
    nwb_counts = counts_map(); contr, prim, chk, con_n = [], {}, [], []
    scenesN = None
    f = Path(a.scenes_n_file) if a.scenes_n_file else RES / "r5_inputs" / "setN_acolite.csv"
    if f.exists():
        scenesN = set(pd.read_csv(f)["scene_id"])
    for S in ("N", "C", "P"):
        for t in TARGETS:
            D = load(outmap[S], a.tag, t)
            if D is None:
                print(f"skip set {S} {t}: no pickles"); continue
            R = assemble(D); bt = Boot(R)
            contr += contrast_rows(bt, S, a.tag, t)
            chk += repro_check(bt, RES / outmap[S] / "analysis" / a.tag / f"hypotheses_{t}.csv", S, t)
            if S == "N":
                prim[("P1", t)] = primary_row(bt, "P1", "N", t, *H14B, nwb_counts); prim[("P3N", t)] = primary_row(bt, "P3N", "N", t, *P3, nwb_counts)
            if S == "C":
                prim[("P2", t)] = primary_row(bt, "P2", "C", t, *H14B, nwb_counts); prim[("P3C", t)] = primary_row(bt, "P3C", "C", t, *P3, nwb_counts)
                if scenesN is not None:   # secondary 7: set C restricted to set N scenes (filter of the assembled per-sample rows, then a fresh Boot)
                    Rf = R[R["scene"].isin(scenesN)].reset_index(drop=True)
                    if len(Rf):
                        bf = Boot(Rf)
                        for nm, (x, y) in (("H14", H14), ("H14b/P2", H14B), ("P3", P3)):
                            r = diff(bf, x, y, "iscore")
                            con_n.append(dict(contrast=nm, target=t, est=r["est"], lo=r["lo"], hi=r["hi"], p_one_sided=r["p_le0"], n_reps=r["n_reps"],
                                              n_scenes=int(Rf["scene"].nunique()), n_wb=int(Rf.loc[(Rf["base"] == "fstar") & (Rf["method"] == "B2"), "wb"].nunique()),
                                              inf_share_first=one(bf, x, "inf")["est"]))
    order = [(k, t) for k in ("P1", "P2", "P3N", "P3C") for t in TARGETS]
    ps = np.array([prim[k]["p_one_sided"] if k in prim and np.isfinite(prim[k]["p_one_sided"]) else 1.0 for k in order])
    hp = holm_adjust(ps)
    P = []
    for k, p, h in zip(order, ps, hp):
        row = dict(prim.get(k, dict(test=k[0], target=k[1], verdict="not run")))
        row["holm_p_sensitivity"] = h; row["holm_reject_0.05"] = bool(h <= 0.05) if k in prim else False; P.append(row)
    pd.DataFrame(P).to_csv(AD / "primary.csv", index=False)
    pd.DataFrame([dict(test=k[0], target=k[1], family_size=8, p_one_sided=p, holm_p=h, ran=k in prim) for k, p, h in zip(order, ps, hp)]).to_csv(AD / "holm.csv", index=False)
    pd.DataFrame(contr).to_csv(AD / "contrasts.csv", index=False)
    pd.DataFrame(con_n).to_csv(AD / "setC_on_N.csv", index=False)
    pd.DataFrame(chk).to_csv(AD / "repro_check.csv", index=False)
    print(pd.DataFrame(P)[[c for c in ("test", "target", "est", "lo", "hi", "p_one_sided", "holm_p_sensitivity", "verdict") if c in pd.DataFrame(P).columns]].to_string())
    bad = [x for x in chk if not x["match"]]
    print("REPRO", "PASS" if chk and not bad else ("FAIL" if bad else "no sets"))
    sys.exit(2 if bad else 0)


if __name__ == "__main__":
    main()
