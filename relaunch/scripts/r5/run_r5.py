"""Frozen R5 commands per set (PREREG_R5 s.1; R4A2_BUILD.md s.7 without MDN, region, contrib, AquaCorr).
  py -3.14 scripts/r5/run_r5.py --set N --dry-run      # print the commands
  py -3.14 scripts/r5/run_r5.py --set N                # assert the frozen code hash, then run (resumable: run.py skips finished pickles)
Sets: N -> r5_inputs/setN_acolite.csv (out r5_N); C -> setC_c2rcc.csv (r5_C); P -> setP_acolite.csv (r5_P).
Order per set: loose run, strict run (secondary), analyze loose_random, analyze strict_random. One analysis run per set (PREREG s.3)."""
import argparse
import glob
import hashlib
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTD = ROOT / "results" / "relaunch_r4a2"
CODE_HASH = "254314141a9c75c5e414dc86d84229e3179404ae896b2d75f4f7813184643c53"
FILES = {"N": "setN_acolite.csv", "C": "setC_c2rcc.csv", "P": "setP_acolite.csv"}


def code_hash():
    fs = sorted(glob.glob(str(ROOT / "src" / "relaunch" / "r4a2" / "*.py")))
    return hashlib.sha256(b"".join(Path(f).read_bytes() for f in fs)).hexdigest()


def commands(S, reps=20, jobs=6):
    F = str(OUTD / "r5_inputs" / FILES[S]); out = f"r5_{S}"
    cmds = []
    for proto in ("loose", "strict"):
        cmds.append(["run", "--input", "acolite", "--acolite-file", F, "--protocol", proto, "--scheme", "random", "--reps", str(reps), "--jobs", str(jobs), "--out", out])
    for proto in ("loose", "strict"):
        cmds.append(["analyze", "--out", out, "--tag", f"{proto}_random", "--input", "acolite", "--protocol", proto, "--acolite-file", F])
    return cmds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=list(FILES)); ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--reps", type=int, default=20); ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    cmds = commands(a.set, a.reps, a.jobs)
    for c in cmds:
        print("py -3.14 -c \"from src.relaunch.r4a2.%s import main; main()\" %s" % (c[0], " ".join(f'"{x}"' if " " in x else x for x in c[1:])))
    if a.dry_run:
        return
    assert code_hash() == CODE_HASH, "frozen r4a2 code hash changed; NOT running"
    assert (OUTD / "r5_inputs" / FILES[a.set]).exists(), "input table missing; run scripts/r5/build_tables.py first"
    log = OUTD / f"r5_{a.set}_cmd.log"
    for c in cmds:
        t0 = time.time()
        r = subprocess.run([sys.executable, "-c", f"from src.relaunch.r4a2.{c[0]} import main; main()"] + c[1:], cwd=ROOT, capture_output=True, text=True)
        with open(log, "a", encoding="utf-8") as f:
            f.write(f"\n### {' '.join(c)}\n{r.stdout[-6000:]}\n{r.stderr[-4000:]}\n")
        print(f"rc={r.returncode} {(time.time() - t0) / 60:.1f} min  {c[0]} {c[c.index('--protocol') + 1] if '--protocol' in c else ''}", flush=True)
        if r.returncode != 0:
            sys.exit(r.returncode)
    assert code_hash() == CODE_HASH, "frozen code hash changed during the run"


if __name__ == "__main__":
    main()
