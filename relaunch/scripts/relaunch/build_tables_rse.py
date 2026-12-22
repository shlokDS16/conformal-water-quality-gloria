"""Write the auto-generated tables T1, T3, T4, T5 of the RSE manuscript from ledger_core.csv and flow_counts.csv.
Every row ends with a `% key:` comment that scripts/relaunch/check_numbers.py verifies.
Usage: python scripts/relaunch/build_tables_rse.py
"""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "submission/RSE/manuscript/tables"
OUT.mkdir(parents=True, exist_ok=True)
L = {r["key"]: r for r in csv.DictReader(open(ROOT / "results/relaunch_r4a2/ledger_core.csv", newline=""))}
F = {r["step"]: r for r in csv.DictReader(open(ROOT / "results/relaunch_r4a2/figdata/flow_counts.csv", newline=""))}
VCODE = {"supported": "S", "not supported": "N", "descriptive": "D", "not computed": "n.c.", "not run": "n.r."}


def num(x, d=3):
    s = f"{float(x):.{d}f}"
    return f"$-{s[1:]}$" if s.startswith("-") else s


def has(key, col="est"):
    return key in L and L[key][col] not in ("", None)


def est(key, d=3):
    return num(L[key]["est"], d)


def ci(key, d=3):
    return f"{num(L[key]['est'], d)} [{num(L[key]['lo'], d)}, {num(L[key]['hi'], d)}]"


def ci2(key, d=3):
    return f"\\makecell{{{num(L[key]['est'], d)}\\\\ {{[}}{num(L[key]['lo'], d)}, {num(L[key]['hi'], d)}{{]}}}}"


def ci1(key, d=3):
    return f"{num(L[key]['est'], d)}~{{[}}{num(L[key]['lo'], d)}, {num(L[key]['hi'], d)}{{]}}"


def verdict(key):
    if key not in L:
        return "n/a"
    return VCODE.get(L[key]["verdict"], L[key]["verdict"])


def fl(step, col):
    v = F[step][col]
    return "" if v == "" else str(int(float(v)))


# ---------------------------------------------------------------- T1
def t1():
    steps = [
        ("S0", "Scene queue, all passes", ""),
        ("S1", "Level-1C product found", "one scene without product"),
        ("S2", "Confirmatory scenes (passes 1 and 2)", "pass 3 deferred (scenes)"),
        ("P0", "Pair rows extracted", ""),
        ("P1", "At least 5 of 9 water pixels", "too few water pixels"),
        ("P2", "Loose-valid (lag at most 24 h)", "lag above 24 h"),
        ("P4", "Strict-valid (lag at most 3 h, 9 of 9 pixels)", "lag or pixel count"),
        ("A0", "All 12 bands positive (analysis table)", "non-positive or missing"),
        ("A1", "Loose after positivity", "non-positive band"),
        ("A1-Chla", "Loose, Chla label", "no Chla value"),
        ("A1-TSS", "Loose, TSS label", "no TSS value"),
        ("A2", "Strict after positivity", "non-positive band"),
        ("A2-Chla", "Strict, Chla label", "no Chla value"),
        ("A2-TSS", "Strict, TSS label", "no TSS value"),
        ("L-Chla", "Loose-valid Chla, before positivity", "no Chla value"),
        ("L-TSS", "Loose-valid TSS, before positivity", "no TSS value"),
    ]
    o = []
    o.append("\\begin{table}[!htbp]\n\\centering\n\\footnotesize\\linespread{1}\\selectfont\n\\setlength{\\tabcolsep}{3pt}")
    o.append("\\caption{Data summary. Panel A: flow from the scene queue to the analysed pairs (pair rows, "
             "pair water bodies, WB; excluded is the count removed at that step, in scenes for S1 and S2 and in rows otherwise). "
             "Panel B: mean absolute error (MAE, log$_{10}$ units) of the base models on in situ (ins.) and on ACOLITE satellite (sat.) input, loose protocol, "
             "20 repetitions, and of the constant (training mean). The last block gives exploratory E4 reference baselines on the first 10 repetitions: an empirical index algorithm fitted on the training water bodies, and a model trained on labelled satellite match-ups of the pool.}")
    o.append("\\label{tab:data}")
    o.append("\\begin{tabular}{p{5.0cm}rrrrp{3.3cm}}\n\\toprule")
    o.append("\\multicolumn{6}{l}{\\textit{A. Flow}}\\\\")
    o.append("Step & Scenes & Rows & WB & Excluded & Reason\\\\\n\\midrule")
    for st, lab, why in steps:
        cells, keys = [], []
        for col in ("scenes", "rows", "water_bodies", "excluded_vs_previous"):
            v = fl(st, col)
            cells.append(v)
            if v != "":
                keys.append(f"flow:{st}.{col}")
        key_comment = "; ".join(keys)
        o.append(f"{lab} & {' & '.join(cells)} & {why}\\\\ % key: {key_comment}; allow: 24, 12")
    o.append("\\midrule")
    o.append("\\multicolumn{6}{l}{\\textit{B. Base-model error}}\\\\")
    o.append("Base model & Chla ins. & Chla sat. & TSS ins. & TSS sat. & \\\\\n\\midrule")
    pre = "acolite_loose"
    rows = [("Constant", None), ("$f_3$ (B2 to B4)", "f3"), ("$f_0$ (clean, B1 to B6)", "f0"), ("$f_{\\mathrm{aug10}}$ ($f^{*}$)", "f_aug10")]
    for lab, b in rows:
        if b is None:
            ks = [f"{pre}.Chla.base.f0.mae_const", f"{pre}.TSS.base.f0.mae_const"]
            o.append(f"{lab} & & {est(ks[0])} & & {est(ks[1])} & \\\\ % key: {'; '.join(ks)}")
        else:
            ks = [f"{pre}.{t}.base.{b}.{m}" for t in ("Chla", "TSS") for m in ("mae_ins", "mae_sat")]
            o.append(f"{lab} & " + " & ".join(est(k) for k in ks) + f" & \\\\ % key: {'; '.join(ks)}")
    o.append("\\midrule")
    o.append("\\multicolumn{6}{l}{\\textit{Exploratory reference baselines (E4, post hoc, 10 repetitions)}}\\\\")
    ki = [f"expl.E4.{t}.idx.{m}" for t in ("Chla", "TSS") for m in ("mae_ins", "mae_sat")]
    o.append("Index algorithm (NDCI for Chla, 665 nm band for TSS) & " + " & ".join(est(k) for k in ki) + f" & \\\\ % key: {'; '.join(ki)}")
    ks_ = [f"expl.E4.{t}.satref.mae_sat" for t in ("Chla", "TSS")]
    o.append(f"Satellite-trained reference & & {est(ks_[0])} & & {est(ks_[1])} & \\\\ % key: {'; '.join(ks_)}")
    kf = [f"expl.E4.{t}.fstar.{m}" for t in ("Chla", "TSS") for m in ("mae_ins", "mae_sat")]
    o.append("$f^{*}$ on the same 10 repetitions & " + " & ".join(est(k) for k in kf) + f" & \\\\ % key: {'; '.join(kf)}")
    o.append("\\bottomrule\n\\end{tabular}\n\\end{table}")
    (OUT / "T1_data.tex").write_text("\n".join(o) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- T3
def t3():
    rows = [
        ("H11", "$\\Delta_{\\mathrm{AC}}(f_0)$ of B2 $>0$", "H11"),
        ("", "$\\Delta_{\\mathrm{AC}}$ on $f^{*}$ (descriptive)", "H11_fstar"),
        ("H12", "$\\Delta_{\\mathrm{AC}}$ full-band minus three-band $>0$", "H12"),
        ("", "same on $f^{*}$ (descriptive)", "H12_fstar"),
        ("H13", "coverage of TRC, lower limit at least 0.85", "H13"),
        ("H14", "interval score, TRC minus B2 $<0$", "H14"),
        ("H13 and H14", "method claim (intersection-union)", "H13&H14"),
        ("H14b", "TRC($f^{*}$) minus B2($f_0$) $<0$ (secondary)", "H14b"),
        ("H15", "TRC minus B7 (CQR)", "H15:B7"),
        ("", "TRC minus B8 (weighted)", "H15:B8"),
        ("", "TRC minus B9 (MDN native)", "H15:B9"),
        ("", "TRC minus B10 (MDN + PIT)", "H15:B10"),
        ("H16", "TRC$_m$ minus B4$_m$, $m=10$", "H16:m10"),
        ("", "$m=20$", "H16:m20"),
        ("", "$m=40$ (descriptive)", "H16:m40"),
        ("", "all water bodies (descriptive)", "H16:mall"),
        ("H19", "coverage in lowest tercile, TRC minus B2 $>0$", "H19"),
    ]
    panels = [("A. ACOLITE, loose protocol (primary)", "acolite_loose"), ("B. ACOLITE, strict protocol", "acolite_strict"),
              ("C. AquaCorr replicate (three bands)", "aquacorr")]
    o = []
    o.append("\\begingroup\\scriptsize\\linespread{1}\\selectfont\\setlength{\\tabcolsep}{2pt}")
    o.append("\\begin{longtable}{@{}p{0.07\\textwidth}p{0.235\\textwidth}p{0.265\\textwidth}p{0.025\\textwidth}p{0.265\\textwidth}p{0.025\\textwidth}@{}}")
    o.append("\\caption{Verdicts of all preregistered tests (Section~\\ref{sec:methods:inference}): paired difference or coverage with 95\\% two-stage bootstrap interval in square brackets. "
             "S: supported, N: not supported, D: descriptive, n.c.: not computed (no clean in situ twin in this arm), n.r.: not run, n/a: not in this arm. "
             "H14b is secondary and was added after development.}\\label{tab:verdicts}\\\\")
    o.append("\\toprule\nTest & Contrast & Chla & & TSS & \\\\\n\\midrule\n\\endfirsthead")
    o.append("\\toprule\nTest & Contrast & Chla & & TSS & \\\\\n\\midrule\n\\endhead")
    o.append("\\bottomrule\n\\endfoot")
    for pn, pre in panels:
        o.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\textit{{{pn}}}}}\\\\")
        for h, lab, suf in rows:
            kc, kt = f"{pre}.Chla.hyp.{suf}", f"{pre}.TSS.hyp.{suf}"
            if kc not in L and kt not in L:
                continue
            cells, keys = [], []
            for k in (kc, kt):
                if k not in L:
                    cells += ["n/a", ""]
                    continue
                keys.append(k)
                if has(k):
                    cells += [ci1(k), verdict(k)]
                else:
                    cells += ["", verdict(k)]
            o.append(f"{h} & {lab} & {cells[0]} & {cells[1]} & {cells[2]} & {cells[3]}\\\\ % key: {'; '.join(keys)}")
        o.append("\\midrule")
    o[-1] = "\\bottomrule"
    o.append("\\end{longtable}\n\\endgroup")
    (OUT / "T3_verdicts.tex").write_text("\n".join(o) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- T4
def t4():
    o = []
    o.append("\\begin{table}[!htbp]\n\\centering\n\\footnotesize\\linespread{1}\\selectfont\n\\setlength{\\tabcolsep}{3pt}")
    o.append("\\caption{Matched budget on the noise-aware base $f^{*}$: interval score (IS, lower is better) and water-body-weighted coverage "
             "of calibration with $m$ labelled satellite water bodies (B4$_m$), of TRC$_m$ (paired radiometry only) and of B11$_m$, "
             "against B2 and B1 on in situ calibration, which use no satellite label (reference rows). "
             "Contrast rows give the preregistered paired difference TRC$_m$ minus B4$_m$ in interval score with its 95\\% interval (H16; negative favours TRC$_m$). "
             "$m=40$ and all are descriptive.}")
    o.append("\\label{tab:budget}")
    o.append("\\begin{tabular}{@{}llcccc@{}}\n\\toprule")
    for pn, pre in (("A. Loose protocol", "acolite_loose"), ("B. Strict protocol", "acolite_strict")):
        o.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{{pn}}}}}\\\\")
        o.append(" & & \\multicolumn{2}{c}{Chla} & \\multicolumn{2}{c}{TSS}\\\\\n\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}")
        o.append("Method & $m$ & IS & Coverage & IS & Coverage\\\\\n\\midrule")
        meth = [("B2 on $f^{*}$ (reference)", "", "B2"), ("B1 on $f^{*}$ (reference)", "", "B1"),
                ("B4$_m$ (labelled)", "10", "B4_m10"), ("TRC$_m$", "10", "TRC_m10"), ("B11$_m$", "10", "B11_m10"),
                ("B4$_m$ (labelled)", "20", "B4_m20"), ("TRC$_m$", "20", "TRC_m20")]
        for lab, m, mk in meth:
            ks = [f"{pre}.{t}.fstar.{mk}.{c}" for t in ("Chla", "TSS") for c in ("iscore", "cov_wb")]
            if not all(k in L for k in ks):
                continue
            o.append(f"{lab} & {m} & " + " & ".join(est(k) for k in ks) + f"\\\\ % key: {'; '.join(ks)}")
        o.append("\\midrule")
        for m, sfx in (("10", "m10"), ("20", "m20"), ("40", "m40"), ("all", "mall")):
            kc, kt = f"{pre}.Chla.hyp.H16:{sfx}", f"{pre}.TSS.hyp.H16:{sfx}"
            if kc not in L:
                continue
            o.append(f"H16 contrast & {m} & \\multicolumn{{2}}{{c}}{{{ci(kc)}}} & \\multicolumn{{2}}{{c}}{{{ci(kt)}}}\\\\ % key: {kc}; {kt}")
        o.append("\\midrule")
    o[-1] = "\\bottomrule"
    o.append("\\end{tabular}\n\\end{table}")
    (OUT / "T4_budget.tex").write_text("\n".join(o) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- T5
def t5():
    o = []
    o.append("\\begin{table}[!htbp]\n\\centering\n\\scriptsize\\linespread{1}\\selectfont\n\\setlength{\\tabcolsep}{2pt}")
    o.append("\\caption{Robustness of the key contrasts across protocols and hold-outs (estimate and 95\\% interval). "
             "Columns 1 to 3 are preregistered contrasts: $\\Delta_{\\mathrm{AC}}(f_0)$ (H11), TRC minus B2 on $f^{*}$ (H14) and TRC($f^{*}$) minus B2($f_0$) (H14b), "
             "the last two in interval score. Column 4 is the exploratory attribution B2($f^{*}$) minus B2($f_0$) in interval score (E1). "
             "Region and contributor hold-outs use 5 repetitions and are descriptive; AquaCorr is a three-band replicate with no clean in situ twin, so H11 and H14b are not computed (n.c.). "
             "n/a: not available for this arm.}")
    o.append("\\label{tab:robust}")
    o.append("\\begin{tabular}{@{}llcccc@{}}\n\\toprule")
    o.append("Target & Arm & H11 & H14 & H14b & E1 (exploratory)\\\\\n\\midrule")
    arms = [("ACOLITE loose", "loose_random", "acolite_loose"), ("ACOLITE strict", "strict_random", "acolite_strict"),
            ("Region hold-out", "loose_region", None), ("Contributor hold-out", "loose_contrib", None), ("AquaCorr", None, "aquacorr")]
    for t in ("Chla", "TSS"):
        for lab, tag, pre in arms:
            cells, keys = [], []
            if pre:
                k = f"{pre}.{t}.hyp.H11"
                if has(k):
                    cells.append(ci2(k)); keys.append(k)
                else:
                    cells.append("n.c.")
            else:
                cells.append("n/a")
            # H14 and H14b
            if pre:
                for h in ("H14", "H14b"):
                    k = f"{pre}.{t}.hyp.{h}"
                    if has(k):
                        cells.append(ci2(k)); keys.append(k)
                    else:
                        cells.append("n.c.")
            else:
                for nm in ("TRC__minus__fstar.B2", "TRC__minus__f0.B2"):
                    k = f"expl.E1.{tag}.{t}.fstar.{nm}.iscore"
                    cells.append(ci2(k)); keys.append(k)
            if tag:
                k = f"expl.E1.{tag}.{t}.fstar.B2__minus__f0.B2.iscore"
                cells.append(ci2(k)); keys.append(k)
            else:
                cells.append("n/a")
            o.append(f"{t} & {lab} & " + " & ".join(cells) + f"\\\\ % key: {'; '.join(keys)}")
        o.append("\\midrule")
    o[-1] = "\\bottomrule"
    o.append("\\end{tabular}\n\\end{table}")
    (OUT / "T5_robust.tex").write_text("\n".join(o) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- T6 (E4)
def t6():
    o = []
    o.append("\\begin{table}[!htbp]\n\\centering\n\\footnotesize\\linespread{1}\\selectfont\n\\setlength{\\tabcolsep}{3pt}")
    o.append("\\caption{Exploratory E4 (post hoc; grid and reading rules fixed before running). Input-side correction, centred-residual training and reference baselines, ACOLITE input, loose protocol, random folds, 10 repetitions. "
             "Panel A: B2 interval score (IS, lower is better), water-body-weighted coverage and satellite-input MAE (log$_{10}$ units). "
             "Panel B: paired differences in B2 interval score with 95\\% two-stage bootstrap intervals (negative favours the first-named variant). "
             "$f^{*}$ is the transport-augmented base in every fold of these repetitions. E4a: the clean base (or $f^{*}$) applied to a satellite input corrected by the pool median residual. "
             "E4b: augmentation with centred residuals. Satellite-trained: model trained on labelled pool pairs. Index: NDCI (Chla) or red-band (TSS) regression.}")
    o.append("\\label{tab:e4}")
    o.append("\\begin{tabular}{@{}p{5.6cm}cccccc@{}}\n\\toprule")
    o.append("\\multicolumn{7}{l}{\\textit{A. Variants}}\\\\")
    o.append(" & \\multicolumn{3}{c}{Chla} & \\multicolumn{3}{c}{TSS}\\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}")
    o.append("Variant & IS & Coverage & MAE sat. & IS & Coverage & MAE sat.\\\\\n\\midrule")
    vs = [("$f_0$ (clean)", "f0"), ("$f^{*}$ (transport-augmented)", "fstar"), ("E4a: $f_0$ on corrected input", "e4a_f0"),
          ("E4a: $f^{*}$ on corrected input", "e4a_fstar"), ("E4b: centred-residual training", "e4b"),
          ("Satellite-trained reference", "satref"), ("Index algorithm", "idx")]
    for lab, v in vs:
        ks = [f"expl.E4.{t}.{v}.{c}" for t in ("Chla", "TSS") for c in ("iscore", "cov_wb", "mae_sat")]
        o.append(f"{lab} & " + " & ".join(est(k) for k in ks) + f"\\\\ % key: {'; '.join(ks)}")
    o.append("\\midrule")
    o.append("\\multicolumn{7}{l}{\\textit{B. Paired contrasts in interval score}}\\\\")
    o.append(" & \\multicolumn{3}{c}{Chla} & \\multicolumn{3}{c}{TSS}\\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}")
    cs = [("E4a ($f_0$ on corrected input) minus $f^{*}$ (primary)", "e4a_f0__minus__fstar"), ("E4a ($f_0$ on corrected input) minus $f_0$", "e4a_f0__minus__f0"),
          ("E4a ($f^{*}$ on corrected input) minus $f^{*}$", "e4a_fstar__minus__fstar"),
          ("E4b minus $f^{*}$ (primary)", "e4b__minus__fstar"), ("E4b minus $f_0$", "e4b__minus__f0"),
          ("Satellite-trained minus $f^{*}$", "satref__minus__fstar"), ("Satellite-trained minus $f_0$", "satref__minus__f0"),
          ("Index minus $f^{*}$", "idx__minus__fstar"), ("Index minus $f_0$", "idx__minus__f0")]
    for lab, c in cs:
        kc, kt = f"expl.E4.Chla.{c}.B2.iscore", f"expl.E4.TSS.{c}.B2.iscore"
        o.append(f"{lab} & \\multicolumn{{3}}{{c}}{{{ci(kc)}}} & \\multicolumn{{3}}{{c}}{{{ci(kt)}}}\\\\ % key: {kc}; {kt}")
    o.append("\\bottomrule\n\\end{tabular}\n\\end{table}")
    (OUT / "T6_e4.tex").write_text("\n".join(o) + "\n", encoding="utf-8")


if __name__ == "__main__":
    t1(); t3(); t4(); t5(); t6()
    print("tables written to", OUT)
