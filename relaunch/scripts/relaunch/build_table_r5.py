"""Write tables/T_r5.tex of the RSE manuscript: the eight primary tests of the preregistered replication (PREREG_R5)
plus the two R4A2 reference rows (H14b, 78 scenes), read only from results/relaunch_r4a2/ledger_core.csv and
results/relaunch_r4a2/figdata/flow_counts.csv. Every row ends with a `% key:` comment checked by check_numbers.py.
Usage: py -3.14 scripts/relaunch/build_table_r5.py
"""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "submission/RSE/manuscript/tables"
L = {r["key"]: r for r in csv.DictReader(open(ROOT / "results/relaunch_r4a2/ledger_core.csv", newline=""))}
F = {r["step"]: r for r in csv.DictReader(open(ROOT / "results/relaunch_r4a2/figdata/flow_counts.csv", newline=""))}


def num(x, d=3):
    s = f"{float(x):.{d}f}"
    return f"$-{s[1:]}$" if s.startswith("-") else s


def ci(key, d=3):
    r = L[key]
    return f"{num(r['est'], d)} [{num(r['lo'], d)}, {num(r['hi'], d)}]"


def verdict_ci(key):
    """verdict by the preregistered rule (upper limit < 0), asserted equal to the ledger verdict"""
    hi = float(L[key]["hi"])
    v = "supported" if hi < 0 else "not supported"
    lv = L[key]["verdict"]
    assert lv in ("", v), (key, lv, v)
    return v


TESTS = [  # (test, set, processor, contrast)
    ("P1", "N", "ACOLITE", "TRC($f^{*}$) $-$ B2($f_0$)"),
    ("P3N", "N", "ACOLITE", "B2($f^{*}$) $-$ B2($f_0$)"),
    ("P2", "C", "C2RCC", "TRC($f^{*}$) $-$ B2($f_0$)"),
    ("P3C", "C", "C2RCC", "B2($f^{*}$) $-$ B2($f_0$)"),
]


def main():
    o = []
    o.append("\\begin{table}[!htbp]\n\\centering\n\\footnotesize\\linespread{1}\\selectfont\n\\setlength{\\tabcolsep}{3pt}")
    o.append("\\caption{Preregistered replication: the eight primary tests and the 78-scene reference (H14b). "
             "Interval-score differences (log$_{10}$ units, loose protocol, 95\\% interval); supported: upper limit below zero. "
             "Sets: R4A2, the 78 confirmatory scenes; N, the 133 new ACOLITE scenes; C, all 211 scenes processed with C2RCC. "
             "Holm: one-sided $p$ adjusted over the eight tests (sensitivity only). WB: labelled test water bodies.}")
    o.append("\\label{tab:r5}")
    o.append("\\begin{tabular}{@{}llllccl@{}}\n\\toprule")
    o.append("Target & Test & Set, processor & Contrast & Estimate [95\\% interval] & Holm $p$ & WB, verdict\\\\\n\\midrule")
    for t in ("Chla", "TSS"):
        k = f"acolite_loose.{t}.hyp.H14b"
        fk = f"flow:A1-{t}.water_bodies"
        wb = str(int(float(F[f"A1-{t}"]["water_bodies"])))
        o.append(f"{t} & H14b & R4A2, ACOLITE & TRC($f^{{*}}$) $-$ B2($f_0$) & {ci(k)} & n/a & {wb}, {verdict_ci(k)}"
                 f"\\\\ % key: {k}; {fk}; allow: 78")
        for test, s, proc, con in TESTS:
            base = f"r5.primary.{test}.{t}"
            k, kh, kw = f"{base}.iscore", f"{base}.holm_p", f"{base}.n_wb_test"
            hol = f"{float(L[kh]['est']):.4f}"
            wbn = str(int(float(L[kw]["est"])))
            n_scene = "133" if s.startswith("N") else "211"
            o.append(f" & {test} & {s}, {proc} & {con} & {ci(k)} & {hol} & {wbn}, {verdict_ci(k)}"
                     f"\\\\ % key: {k}; {kh}; {kw}; allow: {n_scene}")
        o.append("\\midrule")
    o[-1] = "\\bottomrule"
    o.append("\\end{tabular}\n\\end{table}")
    (OUT / "T_r5.tex").write_text("\n".join(o) + "\n", encoding="utf-8")
    print("written", OUT / "T_r5.tex")


if __name__ == "__main__":
    main()
