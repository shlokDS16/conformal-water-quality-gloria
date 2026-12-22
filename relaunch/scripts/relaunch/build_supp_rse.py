"""Write the generated tables of the RSE Supplement (submission/RSE/manuscript/supp/*.tex) from ledger_core.csv.
Every number row ends with a `% key:` comment checked by check_numbers.py. Usage: py -3.14 scripts/relaunch/build_supp_rse.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import build_tables_rse as B
from build_tables_rse import L, num, est, ci, has, verdict
OUT = B.ROOT / "submission/RSE/manuscript/supp"; OUT.mkdir(exist_ok=True)
HEAD = "\\begin{table}[!htbp]\n\\centering\n\\footnotesize\\linespread{1}\\selectfont\n\\setlength{\\tabcolsep}{3pt}\n"
def w(name, lines): (OUT / name).write_text("\n".join(lines) + "\n", encoding="utf-8")

# S3 A4
o = [HEAD + "\\caption{Coefficients of the A4 diagnostic: partial Spearman correlation of the residual norm and of each band residual with the label, given the standardised in situ spectrum, on the labelled loose-valid pairs (descriptive; $n$ pairs; $p$ from the $t$ approximation).}\n\\label{stab:a4}\n\\begin{tabular}{@{}lrrrr@{}}\n\\toprule",
     " & \\multicolumn{2}{c}{Chla ($n=184$)} & \\multicolumn{2}{c}{TSS ($n=195$)}\\\\\n Variable & Coefficient & $p$ & Coefficient & $p$\\\\\n\\midrule"]
for v, lab in [("norm_r", "$\\lVert r\\rVert$")] + [(f"r_B{k}", f"$r_{{B{k}}}$") for k in range(1, 7)]:
    ks = [f"a4.{t}.{v}.partial_spearman" for t in ("Chla", "TSS")]
    cells = []
    for k in ks:
        p = float(L[k]["p"]); cells += [est(k), (f"{p:.3f}" if p >= 0.001 else "$<0.001$")]
    o.append(f"{lab} & " + " & ".join(cells) + f"\\\\ % key: {'; '.join(ks)}; allow: 0.001")
o.append("\\bottomrule\n\\end{tabular}\n\\end{table}"); w("ST_a4.tex", o)

# S4 E1 full
o = [HEAD + "\\caption{Exploratory E1, all settings: paired interval-score contrasts (estimate and 95\\% two-stage bootstrap interval; negative favours the first-named variant). Settings: loose and strict protocols with random water-body folds (20 repetitions), region and contributor hold-outs (5 repetitions). Run after the confirmatory results were known; no refit.}\n\\label{stab:e1}\n\\begin{tabular}{@{}llp{3.9cm}p{3.9cm}@{}}\n\\toprule\nSetting & Contrast & Chla & TSS\\\\\n\\midrule"]
cons = [("B2($f^{*}$) minus B2($f_0$)", "B2__minus__f0.B2"), ("B1($f^{*}$) minus B1($f_0$)", "B1__minus__f0.B1"), ("B1 minus B2 on $f^{*}$", "B1__minus__fstar.B2"),
        ("TRC minus B2 on $f^{*}$", "TRC__minus__fstar.B2"), ("TRC($f^{*}$) minus B2($f_0$)", "TRC__minus__f0.B2"),
        ("B2 on $f^{*}$ minus B4$_{10}$", "B2__minus__fstar.B4_m10"), ("B2 on $f^{*}$ minus TRC$_{10}$", "B2__minus__fstar.TRC_m10")]
for sl, tag in [("Loose random", "loose_random"), ("Strict random", "strict_random"), ("Region hold-out", "loose_region"), ("Contributor hold-out", "loose_contrib")]:
    for cl, c in cons:
        ks = [f"expl.E1.{tag}.{t}.fstar.{c}.iscore" for t in ("Chla", "TSS")]
        if not all(k in L for k in ks): continue
        o.append(f"{sl} & {cl} & {ci(ks[0])} & {ci(ks[1])}\\\\ % key: {'; '.join(ks)}")
    o.append("\\midrule")
o[-1] = "\\bottomrule"; o.append("\\end{tabular}\n\\end{table}"); w("ST_e1.tex", o)

# S6 Sen2Cor
o = [HEAD + "\\caption{Sen2Cor development results (loose and strict protocols, 20 repetitions), shown for transparency; they are development data, are not confirmatory and lie outside the hypotheses. Estimate and 95\\% two-stage bootstrap interval, with the verdict code of the frozen rules (S supported, N not supported, D descriptive).}\n\\label{stab:sen2cor}\n\\begin{tabular}{@{}llp{3.3cm}cp{3.3cm}c@{}}\n\\toprule\nProtocol & Test & Chla & & TSS &\\\\\n\\midrule"]
for pl, pre in [("Loose", "dev_sen2cor_loose_random"), ("Strict", "dev_sen2cor_strict_random")]:
    for h, lab in [("H11", "$\\Delta_{\\mathrm{AC}}(f_0)$"), ("H11_fstar", "$\\Delta_{\\mathrm{AC}}(f^{*})$"), ("H13", "TRC coverage"), ("H14", "TRC minus B2"), ("H14b", "TRC($f^{*}$) minus B2($f_0$)")]:
        ks = [f"{pre}.{t}.hyp.{h}" for t in ("Chla", "TSS")]
        if not all(has(k) for k in ks): continue
        o.append(f"{pl} & {h.replace("_", chr(92)+"_")} {lab} & {ci(ks[0])} & {verdict(ks[0])} & {ci(ks[1])} & {verdict(ks[1])}\\\\ % key: {'; '.join(ks)}")
    o.append("\\midrule")
o[-1] = "\\bottomrule"; o.append("\\end{tabular}\n\\end{table}"); w("ST_sen2cor.tex", o)

# S7 E4 extra
o = [HEAD + "\\caption{Exploratory E4 (post hoc), additional results. Panel A: mean over folds of the band-wise median log ratio $\\bar r$ of the pool (satellite over in situ). Panel B: further paired contrasts, estimate and 95\\% interval (constant-width interval B1 in interval score, and water-body-weighted coverage of B2).}\n\\label{stab:e4}\n\\begin{tabular}{@{}lcc@{}}\n\\toprule\n\\multicolumn{3}{l}{\\textit{A. Pool median residual $\\bar r$}}\\\\\nBand & Chla & TSS\\\\\n\\midrule"]
for k, wl in enumerate((443, 492, 560, 665, 704, 740), 1):
    ks = [f"expl.E4.{t}.rbar_B{k}" for t in ("Chla", "TSS")]
    o.append(f"B{k} ({wl} nm) & {est(ks[0])} & {est(ks[1])}\\\\ % key: {'; '.join(ks)}")
o.append("\\midrule\n\\multicolumn{3}{l}{\\textit{B. Further contrasts}}\\\\\nContrast & Chla & TSS\\\\\n\\midrule")
for lab, c, m in [("B1 interval score: E4a minus $f^{*}$", "e4a_f0__minus__fstar", "B1.iscore"), ("B1 interval score: E4b minus $f^{*}$", "e4b__minus__fstar", "B1.iscore"),
                  ("B1 interval score: satellite-trained minus $f^{*}$", "satref__minus__fstar", "B1.iscore"),
                  ("B2 coverage: E4a minus $f^{*}$", "e4a_f0__minus__fstar", "B2.cov_wb"), ("B2 coverage: E4b minus $f^{*}$", "e4b__minus__fstar", "B2.cov_wb")]:
    ks = [f"expl.E4.{t}.{c}.{m}" for t in ("Chla", "TSS")]
    if all(k in L for k in ks):
        o.append(f"{lab} & {ci(ks[0])} & {ci(ks[1])}\\\\ % key: {'; '.join(ks)}")
o.append("\\bottomrule\n\\end{tabular}\n\\end{table}"); w("ST_e4.tex", o)

# S8 MDN
o = [HEAD + "\\caption{Mixture density network (MDN) sub-run, ACOLITE loose protocol, 5 repetitions (descriptive): AC term of the clean MDN base and interval-score contrasts of TRC against the native (B9) and recalibrated (B10) MDN intervals (H15).}\n\\label{stab:mdn}\n\\begin{tabular}{@{}lcc@{}}\n\\toprule\nQuantity & Chla & TSS\\\\\n\\midrule"]
for lab, tmpl in [("$\\Delta_{\\mathrm{AC}}$ of the MDN", "acolite_loose.{t}.dec.mdn.delta_AC"), ("TRC minus B9", "acolite_loose.{t}.hyp.H15:B9"), ("TRC minus B10", "acolite_loose.{t}.hyp.H15:B10")]:
    ks = [tmpl.format(t=t) for t in ("Chla", "TSS")]
    o.append(f"{lab} & {ci(ks[0])} & {ci(ks[1])}\\\\ % key: {'; '.join(ks)}")
o.append("\\bottomrule\n\\end{tabular}\n\\end{table}"); w("ST_mdn.tex", o)
print("supp tables written")
