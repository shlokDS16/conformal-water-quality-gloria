"""Wait for queue passes 1+2, build the ACOLITE input table (no labels, no in situ values), run the frozen
PREREG_R4_A2 commands (R4A2_BUILD.md s.7), then stop the extraction job. Token-free; log to
results/relaunch_r4a2/acolite_orchestrator.log. Decisions fixed by the lead before any ACOLITE analysis:
- input bands = Rrs_B<k>_m3w (median of ACOLITE water pixels in the 3x3 window, rhos/pi), B1-B6;
- n_valid = water pixels of 9; lag_h = |scene time - GLORIA Date_Time_UTC| in hours; cv_B3 not available
  (medians only stored), so the strict protocol uses lag <= 3 h and n_valid = 9 only (deviation D-A1);
- only scenes of passes 1+2 enter (A2-0 item 5); a scene's rows enter only if status == done.
"""
import hashlib
import glob
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FB = ROOT / "results" / "fullband"
OUTD = ROOT / "results" / "relaunch_r4a2"
LOG = OUTD / "acolite_orchestrator.log"
GPU_LOCK = Path(r"C:\Users\Shlok\Downloads\DR Frontiers papers\shared\GPU_LOCK.md")
CODE_HASH = "254314141a9c75c5e414dc86d84229e3179404ae896b2d75f4f7813184643c53"
PREREG_SHA = "589b4714c06ad64e72f59c3d278718a163bb0f295194fc20362e020f0651f7fe"
PENDING = {"queued", "downloading", "processing"}


def log(msg):
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def code_hash():
    fs = sorted(glob.glob(str(ROOT / "src" / "relaunch" / "r4a2" / "*.py")))
    return hashlib.sha256(b"".join(Path(f).read_bytes() for f in fs)).hexdigest()


def wait_passes():
    while True:
        q = pd.read_csv(FB / "scene_queue.csv")
        q12 = q[q["pass"].isin([1, 2])]
        pend = int(q12["status"].isin(PENDING).sum())
        if pend == 0:
            log(f"passes 1+2 attempted: {q12['status'].value_counts().to_dict()}")
            return q12
        if (FB / "STOP").exists():
            log("STOP file present while passes pending; waiting (QA restart?)")
        time.sleep(600)


def qa_ok():
    p = ROOT / "research" / "relaunch" / "FULLBAND_QA.md"
    if not p.exists():
        return None
    first = p.read_text(encoding="utf-8").splitlines()[0]
    return "UNRESOLVED" not in first, first


def build_input(q12):
    px = pd.read_csv(FB / "fullband_pixels.csv")
    done = set(q12.loc[q12["status"] == "done", "scene"])
    px = px[px["scene_id"].isin(done)].copy()
    px = px.drop_duplicates("GLORIA_ID", keep="last")
    pt = pd.read_csv(ROOT / "results" / "relaunch_pilot_v0" / "pair_table_v0.csv",
                     usecols=["GLORIA_ID", "Date_Time_UTC", "wb_group", "log10_Chla", "log10_TSS"])
    t_ins = pd.to_datetime(pt.set_index("GLORIA_ID")["Date_Time_UTC"], utc=True, errors="coerce")
    t_sat = pd.to_datetime(px["isodate"], utc=True, errors="coerce")
    out = pd.DataFrame({"GLORIA_ID": px["GLORIA_ID"].values, "scene_id": px["scene_id"].values})
    for k in range(1, 7):
        out[f"acolite_B{k}"] = px[f"Rrs_B{k}_m3w"].values
    out["n_valid"] = px["n_valid"].values
    out["lag_h"] = (t_sat.values - t_ins.reindex(px["GLORIA_ID"]).values) / pd.Timedelta(hours=1)
    out["lag_h"] = out["lag_h"].abs()
    out["cv_B3"] = 0.0  # D-A1: CV(B3) not computable from stored medians; strict criterion = lag <= 3 h and n_valid = 9
    out.to_csv(FB / "acolite_input.csv", index=False)
    # counts only (label presence, never values)
    m = out.merge(pt, on="GLORIA_ID")
    ok = m[(m["n_valid"] >= 5) & (m["lag_h"] <= 24)]
    n_chla_wb = ok.loc[ok["log10_Chla"].notna(), "wb_group"].nunique()
    n_tss_wb = ok.loc[ok["log10_TSS"].notna(), "wb_group"].nunique()
    log(f"acolite_input.csv rows {len(out)}; loose-valid rows {len(ok)}; labelled Chla WB {n_chla_wb}; TSS WB {n_tss_wb}")
    return n_chla_wb


def run(args):
    cmd = [sys.executable, "-c", f"from src.relaunch.r4a2.{args[0]} import main; main()"] + args[1:]
    log("RUN " + " ".join(args))
    t0 = time.time()
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    with open(OUTD / "acolite_orchestrator_cmd.log", "a", encoding="utf-8") as f:
        f.write(f"\n### {' '.join(args)}\n{r.stdout[-4000:]}\n{r.stderr[-4000:]}\n")
    log(f"  rc={r.returncode} {(time.time() - t0) / 60:.1f} min")
    return r.returncode


def main():
    OUTD.mkdir(parents=True, exist_ok=True)
    log("orchestrator start")
    assert sha(ROOT / "research" / "relaunch" / "PREREG_R4_A2.md") == PREREG_SHA, "prereg SHA changed"
    assert code_hash() == CODE_HASH, "r4a2 code hash changed"
    q12 = wait_passes()
    while (q := qa_ok()) is None:
        log("waiting for FULLBAND_QA.md")
        time.sleep(600)
    if not q[0]:
        log("QA unresolved: NOT running. " + q[1])
        return
    log("QA: " + q[1])
    q12 = wait_passes()  # again, in case QA re-queued scenes
    n = build_input(q12)
    if n < 40:
        log(f"only {n} labelled-Chla WB (< 40): NOT running (A2-0 item 5)")
        return
    F = str(FB / "acolite_input.csv")
    base = ["--input", "acolite", "--acolite-file", F]
    rc = []
    rc.append(run(["run"] + base + ["--protocol", "loose", "--scheme", "random", "--reps", "20", "--jobs", "6", "--out", "acolite"]))
    rc.append(run(["run"] + base + ["--protocol", "strict", "--scheme", "random", "--reps", "20", "--jobs", "6", "--out", "acolite"]))
    rc.append(run(["run"] + base + ["--protocol", "loose", "--scheme", "region", "--reps", "5", "--jobs", "6", "--out", "acolite"]))
    rc.append(run(["run"] + base + ["--protocol", "loose", "--scheme", "contrib", "--reps", "5", "--jobs", "6", "--out", "acolite"]))
    lock_old = GPU_LOCK.read_text(encoding="utf-8")
    if "holder: none" in lock_old:
        GPU_LOCK.write_text(lock_old.replace("holder: none", f"holder: GLORIA r4a2 MDN ACOLITE, {datetime.now():%H:%M} IST 12-22"), encoding="utf-8")
        rc.append(run(["mdn_run"] + base + ["--protocol", "loose", "--reps", "5", "--device", "cuda", "--out", "acolite"]))
        GPU_LOCK.write_text(lock_old, encoding="utf-8")
        log("GPU lock released (restored to holder: none)")
    else:
        log("GPU lock held by someone else: MDN skipped (deviation)")
    rc.append(run(["analyze", "--out", "acolite", "--tag", "loose_random", "--input", "acolite", "--protocol", "loose", "--acolite-file", F]))
    rc.append(run(["analyze", "--out", "acolite", "--tag", "strict_random", "--input", "acolite", "--protocol", "strict", "--acolite-file", F]))
    rc.append(run(["analyze", "--out", "acolite", "--tag", "loose_region"]))
    rc.append(run(["analyze", "--out", "acolite", "--tag", "loose_contrib"]))
    rc.append(run(["run", "--input", "aquacorr", "--pool-input", "acolite", "--acolite-file", F, "--reps", "20", "--jobs", "5", "--out", "aquacorr_acolite"]))
    rc.append(run(["analyze", "--out", "aquacorr_acolite", "--tag", "aquacorr"]))
    log(f"all commands finished; return codes {rc}")
    (FB / "STOP").write_text("stop after confirmatory run (lead decision: pass 3 deferred)\n", encoding="utf-8")
    log("STOP written for the extraction job")
    (OUTD / "ACOLITE_RUN_DONE").write_text(f"rc={rc}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
