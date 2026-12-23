"""R5 input tables (PREREG_R5 s.1, s.3). Same rules as scripts/fullband/orchestrate_a2.py build_input: one row per GLORIA_ID (keep last),
scene status done, lag_h = |scene time - GLORIA Date_Time_UTC| in hours, cv_B3 = 0.0 (D-A1). No label value and no in situ value is read here;
counts use label availability (notna) only, through the frozen loader and protocol mask (read-only import).

  py -3.14 scripts/r5/build_tables.py --test-p12      # test on passes 1-2 only; asserts equality with results/fullband/acolite_input.csv
  py -3.14 scripts/r5/build_tables.py --sets N,P      # set N / P from fullband_pixels.csv (pass 3 rows!), run by the lead after extraction
  py -3.14 scripts/r5/build_tables.py --sets C        # set C from results/fullband/c2rcc_pixels.csv
Outputs: results/relaunch_r4a2/r5_inputs/{setN_acolite,setP_acolite,setC_c2rcc}.csv and counts.csv (test mode writes *_test only)."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
FB = ROOT / "results" / "fullband"
OUTD = ROOT / "results" / "relaunch_r4a2" / "r5_inputs"
PAIRS = ROOT / "results" / "relaunch_pilot_v0" / "pair_table_v0.csv"
MIN_WB = 20
COLS = ["GLORIA_ID", "scene_id"] + [f"acolite_B{k}" for k in range(1, 7)] + ["n_valid", "lag_h", "cv_B3"]


def pair_times():
    pt = pd.read_csv(PAIRS, usecols=["GLORIA_ID", "Date_Time_UTC"])
    return pd.to_datetime(pt.set_index("GLORIA_ID")["Date_Time_UTC"], utc=True, errors="coerce")


def scene_time(scene_id):
    """Scene id '15TVK_2018-08-30T16:58:51' -> UTC timestamp (fallback when the table has no isodate)."""
    return pd.to_datetime(pd.Series(scene_id).str.split("_").str[-1], utc=True, errors="coerce")


def finish(df, t_sat, bandcols):
    t_ins = pair_times()
    out = pd.DataFrame({"GLORIA_ID": df["GLORIA_ID"].values, "scene_id": df["scene_id"].values})
    for k, c in enumerate(bandcols, 1):
        out[f"acolite_B{k}"] = df[c].values
    out["n_valid"] = df["n_valid"].values
    out["lag_h"] = ((pd.Series(t_sat).values - t_ins.reindex(df["GLORIA_ID"]).values) / pd.Timedelta(hours=1))
    out["lag_h"] = np.abs(out["lag_h"].astype(float))
    out["cv_B3"] = 0.0
    return out[COLS]


def acolite_table(scenes, queue_done):
    px = pd.read_csv(FB / "fullband_pixels.csv")
    px = px[px["scene_id"].isin(set(scenes) & queue_done)].copy()
    px = px.drop_duplicates("GLORIA_ID", keep="last")
    t_sat = pd.to_datetime(px["isodate"], utc=True, errors="coerce")
    return finish(px, t_sat.values, [f"Rrs_B{k}_m3w" for k in range(1, 7)])


def c2rcc_table():
    f = FB / "c2rcc_pixels.csv"
    px = pd.read_csv(f)
    px = px.drop_duplicates("GLORIA_ID", keep="last").copy()
    need = ["GLORIA_ID", "scene_id", "n_valid"] + [f"c2rcc_B{k}" for k in range(1, 7)]
    miss = [c for c in need if c not in px.columns]
    assert not miss, f"c2rcc_pixels.csv lacks columns {miss}"
    # sensing time: the table's own isodate; else the ACOLITE isodate of the same scene (same time basis as set N; the scene-id timestamp differs by up to 0.52 h); else the scene-id timestamp
    t_sat = pd.to_datetime(px["isodate"], utc=True, errors="coerce") if "isodate" in px.columns else pd.Series(pd.NaT, index=px.index, dtype="datetime64[ns, UTC]")
    if t_sat.isna().any():
        ac = pd.read_csv(FB / "fullband_pixels.csv", usecols=["scene_id", "isodate"]).drop_duplicates("scene_id").set_index("scene_id")["isodate"]
        t_sat = t_sat.fillna(pd.to_datetime(px["scene_id"].map(ac), utc=True, errors="coerce"))
    t_sat = t_sat.fillna(scene_time(px["scene_id"]))
    return finish(px, t_sat.values, [f"c2rcc_B{k}" for k in range(1, 7)])


def counts(table, name):
    """Scenes, rows, loose/strict-valid pairs, labelled WB per target; label availability only (frozen loader and mask)."""
    from src.relaunch.r4a2.run import load_pairs, protocol_mask
    d = load_pairs("acolite", str(table))
    rows = []
    for proto in ("loose", "strict"):
        m = protocol_mask(d, proto, "acolite")
        v = d[m]
        for t in ("Chla", "TSS"):
            lab = v[v[f"y_{t}"].notna()]
            n_wb = int(lab["wb"].nunique())
            rows.append(dict(set=name, protocol=proto, target=t, n_scenes=int(d["scene"].nunique()), n_rows_after_positivity=len(d),
                             n_pairs_valid=len(v), n_pairs_labelled=len(lab), n_wb_labelled=n_wb, min20_pass=bool(n_wb >= MIN_WB),
                             n_dropped_nonpositive=int(d.attrs.get("n_dropped_nonpositive", 0))))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="N,P,C")
    ap.add_argument("--test-p12", action="store_true", help="passes 1-2 only: build the P-style table and assert equality with acolite_input.csv")
    a = ap.parse_args()
    OUTD.mkdir(parents=True, exist_ok=True)
    q = pd.read_csv(FB / "scene_queue.csv")
    done = set(q.loc[q["status"] == "done", "scene"])
    if a.test_p12:
        s12 = q.loc[q["pass"].isin([1, 2]), "scene"]
        T = acolite_table(s12, done)
        ref = pd.read_csv(FB / "acolite_input.csv")
        assert list(T.columns) == list(ref.columns), "column mismatch"
        assert len(T) == len(ref), f"rows {len(T)} vs {len(ref)}"
        assert (T["GLORIA_ID"].to_numpy() == ref["GLORIA_ID"].to_numpy()).all() and (T["scene_id"].to_numpy() == ref["scene_id"].to_numpy()).all()
        num = [c for c in T.columns if c not in ("GLORIA_ID", "scene_id")]
        assert np.allclose(T[num].to_numpy(float), ref[num].to_numpy(float), rtol=0, atol=1e-12, equal_nan=True), "values differ"
        f = OUTD / "setP12_test_acolite.csv"; T.to_csv(f, index=False)
        # byte equality of the written csv vs the frozen file
        same_bytes = f.read_bytes() == (FB / "acolite_input.csv").read_bytes()
        pd.DataFrame(counts(f, "P12_test")).to_csv(OUTD / "counts_test.csv", index=False)
        # lag from the scene-id timestamp must match the isodate lag (used as C2RCC fallback)
        ts = scene_time(T["scene_id"])
        lag2 = ((ts.values - pair_times().reindex(T["GLORIA_ID"]).values) / pd.Timedelta(hours=1)).astype(float)
        print("TEST PASS: rows", len(T), "equal to acolite_input.csv (atol 1e-12); identical bytes:", same_bytes,
              "; max |lag(scene id) - lag(isodate)| h:", float(np.nanmax(np.abs(np.abs(lag2) - T["lag_h"].to_numpy()))))
        return
    sets = a.sets.split(",")
    allc = []
    if "N" in sets or "P" in sets:
        s3 = q.loc[q["pass"] == 3, "scene"]
        att = q.loc[(q["pass"] == 3) & (q["status"] != "not_found"), "scene"]
        print(f"pass-3 scenes attempted {len(att)}; done {len(set(s3) & done)}; not done: {q.loc[(q['pass'] == 3) & (q['status'] != 'done'), 'status'].value_counts().to_dict()}")
    if "N" in sets:
        T = acolite_table(q.loc[q["pass"] == 3, "scene"], done); f = OUTD / "setN_acolite.csv"; T.to_csv(f, index=False)
        allc += counts(f, "N"); print("set N rows", len(T))
    if "P" in sets:
        T = acolite_table(q.loc[q["pass"].isin([1, 2, 3]), "scene"], done); f = OUTD / "setP_acolite.csv"; T.to_csv(f, index=False)
        ref = pd.read_csv(FB / "acolite_input.csv")
        p12 = T[T["scene_id"].isin(set(q.loc[q["pass"].isin([1, 2]), "scene"]))].reset_index(drop=True)
        num = [c for c in ref.columns if c not in ("GLORIA_ID", "scene_id")]
        assert len(p12) == len(ref) and (p12["GLORIA_ID"].to_numpy() == ref["GLORIA_ID"].to_numpy()).all()
        assert np.allclose(p12[num].to_numpy(float), ref[num].to_numpy(float), rtol=0, atol=1e-12, equal_nan=True), "set P pass 1-2 rows differ from acolite_input.csv"
        allc += counts(f, "P"); print("set P rows", len(T), "(pass 1-2 rows equal acolite_input.csv)")
    if "C" in sets:
        T = c2rcc_table(); f = OUTD / "setC_c2rcc.csv"; T.to_csv(f, index=False)
        allc += counts(f, "C"); print("set C rows", len(T), "scenes", T["scene_id"].nunique())
    if allc:
        old = OUTD / "counts.csv"
        new = pd.DataFrame(allc)
        if old.exists():
            o = pd.read_csv(old); new = pd.concat([o[~o["set"].isin(new["set"].unique())], new], ignore_index=True)
        new.to_csv(old, index=False); print(new.to_string())


if __name__ == "__main__":
    main()
