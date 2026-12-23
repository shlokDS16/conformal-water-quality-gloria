"""R5 ledger keys, appended to results/relaunch_r4a2/ledger_core.csv (one key per number). Existing rows are kept byte for byte; earlier r5* rows are
replaced, so the script is idempotent. Writes results/relaunch_r4a2/ledger_r5.csv (only the r5 rows) as well. Missing sets / files are skipped.
Keys (est, lo, hi, n_reps, verdict, p as in ledger_core.py):
  r5_<N|C|P>.<T>.<base>.<method>.<metric>, .hyp.<H>, .dec., .base., .sel., .dks. ...     loose protocol (tag loose_random), same logic as ledger_core.py
  r5_<N|C|P>_strict.<T>....                                                               strict protocol (secondary)
  r5.primary.<P1|P2|P3N|P3C>.<T>.iscore (est, lo, hi, p = one-sided bootstrap p, verdict), r5.primary.<test>.<T>.holm_p
  r5.holm.<test>.<T>.p / .holm_p ; r5.contrast.<S>.<T>.<a>__minus__<b>.<metric> ; r5.setC_on_N.<contrast>.<T>.* ; r5.counts.<set>.<protocol>.<T>.<col>
  r5.xproc.<T>.<a>__minus__<b>.<metric> ; r5.repro.<S>.<T>.<H14|H14b>.match
  py -3.14 scripts/r5/ledger_r5.py [--dry-run]"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[2] / "results" / "relaunch_r4a2"
METHODS = ["B1", "B2", "B2_ins", "B3", "B8", "B7", "B9", "B10", "TRC", "TRC_o", "TRC_iid",
           "TRC_gauss", "TRC_lam", "TRC_wrongproc", "B4_m10", "TRC_m10", "B11_m10", "B4_m20", "TRC_m20"]
COLS = ["key", "est", "lo", "hi", "n_reps", "verdict", "p"]


def ok(f):
    return f.exists() and f.stat().st_size > 10


def arm_rows(arm, d):
    rows = []
    for t in ("Chla", "TSS"):
        if not ok(d / f"summary_{t}.csv"):
            continue
        s = pd.read_csv(d / f"summary_{t}.csv"); s = s[s.method.isin(METHODS)]
        for _, r in s.iterrows():
            for m in ("cov_wb", "iscore", "width", "inf", "cov_fin"):
                rows.append(dict(key=f"{arm}.{t}.{r.base}.{r.method}.{m}", est=r[m], lo=r.get(f"{m}_lo"), hi=r.get(f"{m}_hi"), n_reps=r.n_reps))
            rows.append(dict(key=f"{arm}.{t}.{r.base}.{r.method}.width_factor", est=r["width_factor"], lo=10 ** r["width_lo"], hi=10 ** r["width_hi"], n_reps=r.n_reps))
        for _, r in pd.read_csv(d / f"hypotheses_{t}.csv").iterrows():
            rows.append(dict(key=f"{arm}.{t}.hyp.{r.hyp}", est=r.est, lo=r.lo, hi=r.hi, verdict=r.verdict, p=r.get("p_one_sided")))
        if ok(d / f"decomposition_{t}.csv"):
            for _, r in pd.read_csv(d / f"decomposition_{t}.csv").iterrows():
                for m in ("cov_ins", "cov_sat"):
                    rows.append(dict(key=f"{arm}.{t}.dec.{r.base}.{m}", est=r[m], n_reps=r.n_reps))
                for m in ("delta_pop", "delta_AC"):
                    rows.append(dict(key=f"{arm}.{t}.dec.{r.base}.{m}", est=r[m], lo=r[f"{m}_lo"], hi=r[f"{m}_hi"], n_reps=r.n_reps))
        be = pd.read_csv(d / f"base_errors_{t}.csv")
        for _, r in be.iterrows():
            for m in [c for c in be.columns if c not in ("base", "target")]:
                rows.append(dict(key=f"{arm}.{t}.base.{r.base}.{m}", est=r[m]))
        for fn, kf in (("dks", lambda r: dict(key=f"{arm}.{t}.dks.{r.base}.d_ks", est=r.d_ks_mean, lo=r.d_ks_lo, hi=r.d_ks_hi, n_reps=r.n_reps)),
                       ("dks_vs_gap", lambda r: dict(key=f"{arm}.{t}.dksgap.spearman", est=r.spearman_dks_vs_gap, p=r.p, n_reps=r.n_units))):
            if ok(d / f"{fn}_{t}.csv"):
                rows += [kf(r) for _, r in pd.read_csv(d / f"{fn}_{t}.csv").iterrows()]
        if ok(d / f"dist_wb_scene_{t}.csv"):
            for _, r in pd.read_csv(d / f"dist_wb_scene_{t}.csv").iterrows():
                for m in ("n", "median", "q10", "share_below_070"):
                    rows.append(dict(key=f"{arm}.{t}.dist.{r.unit}.{r.method}.{m}", est=r[m]))
        if ok(d / f"selection_{t}.csv"):
            for _, r in pd.read_csv(d / f"selection_{t}.csv").iterrows():
                for m in ("selected_share", "medae_pert"):
                    rows.append(dict(key=f"{arm}.{t}.sel.{r.base}.{m}", est=r[m]))
    return rows


def analysis_rows():
    rows, AD = [], R / "r5_analysis"
    f = AD / "primary.csv"
    if ok(f):
        for _, r in pd.read_csv(f).iterrows():
            if r.get("verdict") == "not run":
                rows.append(dict(key=f"r5.primary.{r.test}.{r.target}.iscore", verdict="not run")); continue
            rows.append(dict(key=f"r5.primary.{r.test}.{r.target}.iscore", est=r.est, lo=r.lo, hi=r.hi, p=r.p_one_sided, verdict=r.verdict, n_reps=r.n_reps))
            rows.append(dict(key=f"r5.primary.{r.test}.{r.target}.holm_p", est=r.holm_p_sensitivity))
            rows.append(dict(key=f"r5.primary.{r.test}.{r.target}.n_wb_test", est=float(r.n_wb_test_data)))
            rows.append(dict(key=f"r5.primary.{r.test}.{r.target}.inf_share_first", est=r.inf_share_first))
    f = AD / "holm.csv"
    if ok(f):
        for _, r in pd.read_csv(f).iterrows():
            rows.append(dict(key=f"r5.holm.{r.test}.{r.target}.p", est=r.p_one_sided)); rows.append(dict(key=f"r5.holm.{r.test}.{r.target}.holm_p", est=r.holm_p))
    f = AD / "contrasts.csv"
    if ok(f):
        for _, r in pd.read_csv(f).iterrows():
            rows.append(dict(key=f"r5.contrast.{r.set}.{r.target}.{r.a}__minus__{r.b}.{r.metric}", est=r.est, lo=r.lo, hi=r.hi, p=r.p_le0, n_reps=r.n_reps))
    f = AD / "setC_on_N.csv"
    if ok(f):
        for _, r in pd.read_csv(f).iterrows():
            c = r.contrast.replace("/", "_")
            rows.append(dict(key=f"r5.setC_on_N.{c}.{r.target}.iscore", est=r.est, lo=r.lo, hi=r.hi, p=r.p_one_sided, n_reps=r.n_reps))
            rows.append(dict(key=f"r5.setC_on_N.{c}.{r.target}.n_scenes", est=float(r.n_scenes))); rows.append(dict(key=f"r5.setC_on_N.{c}.{r.target}.n_wb", est=float(r.n_wb)))
    f = AD / "repro_check.csv"
    if ok(f):
        for _, r in pd.read_csv(f).iterrows():
            rows.append(dict(key=f"r5.repro.{r.set}.{r.target}.{r.hyp}.match", est=float(r.match), verdict="match" if r.match else "MISMATCH"))
    f = R / "r5_inputs" / "counts.csv"
    if ok(f):
        for _, r in pd.read_csv(f).iterrows():
            for c in ("n_scenes", "n_rows_after_positivity", "n_pairs_valid", "n_pairs_labelled", "n_wb_labelled", "n_dropped_nonpositive"):
                rows.append(dict(key=f"r5.counts.{r.set}.{r.protocol}.{r.target}.{c}", est=float(r[c])))
            rows.append(dict(key=f"r5.counts.{r.set}.{r.protocol}.{r.target}.min20_pass", est=float(r.min20_pass), verdict="pass" if r.min20_pass else "below 20 WB"))
    f = R / "r5_xproc" / "xproc_contrasts.csv"
    if ok(f):
        for _, r in pd.read_csv(f).iterrows():
            rows.append(dict(key=f"r5.xproc.{r.target}.{r.a}__minus__{r.b}.{r.metric}", est=r.est, lo=r.lo, hi=r.hi, p=r.p_le0, n_reps=r.n_reps))
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry-run", action="store_true"); a = ap.parse_args()
    new = []
    for S in "NCP":
        for tag, suffix in (("loose_random", ""), ("strict_random", "_strict")):
            d = R / f"r5_{S}" / "analysis" / tag
            if d.exists():
                new += arm_rows(f"r5_{S}{suffix}", d)
    new += analysis_rows()
    df = pd.DataFrame(new, columns=COLS) if new else pd.DataFrame(columns=COLS)
    assert df["key"].is_unique, "duplicate r5 keys"
    f = R / "ledger_core.csv"
    raw = f.read_bytes(); lines = raw.split(b"\r\n")
    assert lines[-1] == b"", "unexpected ledger line ending"
    head, body = lines[0], [x for x in lines[1:-1] if not x.startswith(b"r5")]
    assert head.decode().split(",") == COLS
    old_n = len([x for x in lines[1:-1]]) - len([x for x in lines[1:-1] if x.startswith(b"r5")])
    add = df.to_csv(header=False, index=False, lineterminator="\r\n").encode() if len(df) else b""
    out = head + b"\r\n" + b"\r\n".join(body) + b"\r\n" + add
    print(f"existing non-r5 keys kept: {len(body)}; r5 keys: {len(df)}")
    if a.dry_run or out == raw:
        print("no change" if out == raw else "dry run"); return
    f.write_bytes(out); df.to_csv(R / "ledger_r5.csv", index=False); print("wrote", f)


if __name__ == "__main__":
    main()
