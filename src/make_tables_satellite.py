"""Satellite-test tables (session 5, pre-registration Amendments 6 and 7), rendered only from the ledgers.

Reads results/satellite_v1/{summary_w24,summary_w3,aqc_summary}.csv and the flow files; every printed number
is a ledger value, formatted here. No number is typed by hand.
Writes tables/tableSAT_s2.tex (main text, tab:sat) and the supplement tables tableS_sat_other.tex,
tableS_sat_w3.tex, tableS_sat_point.tex, tableS_sat_aqc.tex.
Run: python src/make_tables_satellite.py
"""
from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "satellite_v1"
TAB = ROOT / "tables"
SHORT = {"Chla": "Chl-a", "TSS": "TSS", "aCDOM440": r"$a_\mathrm{CDOM}(440)$", "Secchi_depth": "Secchi depth"}
METH = {"split_gsub": "Split conformal", "cqr_gsub": "CQR"}
MINIMUM = "100 match-ups over 20 water bodies"


def load_ledger() -> dict[str, float]:
    """All satellite ledger keys: summaries plus the two flow tables (keys sat.w<h>.flow.<i>.<rows|samples>)."""
    vals: dict[str, float] = {}
    for name in ("summary_w24.csv", "summary_w3.csv", "aqc_summary.csv", "derived_extra.csv"):
        p = RES / name
        if p.exists():
            d = pd.read_csv(p)
            vals.update({str(k): float(v) for k, v in zip(d["key"], d["value"])})
    for w in ("w24", "w3"):
        p = RES / f"flow_{w}.csv"
        if p.exists():
            d = pd.read_csv(p)
            for i, (rows, samples) in enumerate(zip(d["rows"], d["samples"])):
                vals[f"sat.{w}.flow.{i}.rows"] = float(rows)
                vals[f"sat.{w}.flow.{i}.samples"] = float(samples)
    for t in ("Chla", "TSS"):
        p = RES / f"aqc_flow_{t}.csv"
        if p.exists():
            d = pd.read_csv(p)
            for i, rows in enumerate(d["rows"]):
                vals[f"aqc.{t}.flow.{i}.rows"] = float(rows)
    return vals


def sgn(v: float) -> str:
    return f"{v:+.3f}".replace("-", "$-$")


def n(v: float) -> str:
    return f"{round(v):,}"


def cov(v) -> str:
    return "n.a." if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.3f}"


def wid(v) -> str:
    """Three significant figures; thousands in scientific notation."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n.a."
    if v >= 1000:
        e = int(math.floor(math.log10(v)))
        return rf"${v / 10 ** e:.2f}\times10^{{{e}}}$"
    d = 2 - int(math.floor(math.log10(v)))
    return f"{round(v, d):.{max(d, 0)}f}"


def sat_rows(V: dict, w: str, targets: list[str]) -> list[str]:
    rows = []
    for t in targets:
        nt, nw = V[f"sat.{w}.{t}.n_test"], V[f"sat.{w}.{t}.n_test_wb"]
        for j, m in enumerate(METH):
            g = lambda arm, s: V.get(f"sat.{w}.{t}.{arm}.{m}.a0.10.{s}")
            head = f"{SHORT[t]} & {n(nt)} & {n(nw)} & " if j == 0 else " & & & "
            rows.append(head + f"{METH[m]} & " + " & ".join(
                [cov(g(a, "cov_wb.mean")) for a in "RAC"] + [wid(g(a, "width_wb.mean")) for a in "RAC"]) + r" \\")
        if t != targets[-1]:
            rows.append(r"\addlinespace[2pt]")
    return rows


def sat_table(V: dict, w: str, targets: list[str], caption: str, label: str, note: str, star: bool) -> str:
    env = "table*" if star else "table"
    out = [rf"\begin{{{env}}}[!tp]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
           r"\footnotesize\renewcommand{\arraystretch}{0.9}", (r"\setlength{\tabcolsep}{2.6pt}" if star else r"\setlength{\tabcolsep}{1.6pt}"),
           r"\begin{tabular}{@{}lrr@{\hspace{8pt}}lrrrrrr@{}}", r"\toprule",
           r" & & & & \multicolumn{3}{c}{Coverage} & \multicolumn{3}{c}{Width factor} \\",
           r"\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
           r"Target & Match-ups & Water bodies & Interval method & R & A & C & R & A & C \\", r"\midrule"]
    out += sat_rows(V, w, targets)
    out += [r"\bottomrule", r"\end{tabular}", r"\par\smallskip\raggedright\footnotesize " + note, rf"\end{{{env}}}"]
    return "\n".join(out) + "\n"


def flow_note(V: dict, w: str, win: str) -> str:
    return (rf"Match-up flow (samples), window $\pm${win}\,h: {n(V[f'sat.{w}.flow.0.samples'])} eligible samples extracted, "
            rf"{n(V[f'sat.{w}.flow.2.samples'])} with a Sentinel-2 acquisition within the window, "
            rf"{n(V[f'sat.{w}.flow.3.samples'])} after the water and cloud mask, {n(V[f'sat.{w}.flow.6.samples'])} final.")


def pooled_n(v) -> str:
    """Number of water bodies behind a worst-water-body coverage: integer, or one decimal when averaged over partitions."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n.a."
    return f"{round(v)}" if abs(v - round(v)) < 1e-9 else f"{v:.1f}"


def worst_cell(V: dict, key: str, nkey: str) -> str:
    c, k = V.get(key), V.get(nkey)
    return "n.a." if c is None or k is None or k == 0 else f"{cov(c)} ({pooled_n(k)})"


def boot_cell(V: dict, key: str) -> str:
    lo, hi = V.get(key + "_lo"), V.get(key + "_hi")
    return "n.a." if lo is None or hi is None else f"{lo:.3f} to {hi:.3f}"


def prereg_rows(V: dict) -> list[tuple[str, str, str, list[str]]]:
    """Cells of Table S14: (target, method, arm, cells) from the Sentinel-2 ledger, one row per arm, method and target."""
    out = []
    for t in ("Chla", "TSS", "aCDOM440", "Secchi_depth"):
        for m, ml in (("split_gsub", "Split"), ("cqr_gsub", "CQR")):
            for arm in "RAC":
                p = f"sat.w24.{t}.{arm}.{m}.a0.10."
                if p + "cov_pooled.mean" not in V:
                    continue
                cells = [cov(V[p + "cov_pooled.mean"]),
                         worst_cell(V, p + "cov_worst_ge5.mean", p + "n_wb_ge5.mean"),
                         worst_cell(V, p + "cov_worst_ge10.mean", p + "n_wb_ge10.mean"),
                         boot_cell(V, p + "boot_seed0.cov_wb") if arm != "C" else "n.a.",
                         cov(V[f"sat.w24.{t}.{arm}.{m}.a0.05.cov_wb.mean"]),
                         cov(V[f"sat.w24.{t}.{arm}.{m}.a0.20.cov_wb.mean"])]
                out.append((t, ml, arm, cells))
    return out


def aqc_prereg_rows(V: dict) -> list[tuple[str, str, list[str]]]:
    out = []
    for t in ("Chla", "TSS"):
        for m, ml in (("split_gsub", "Split"), ("cqr_gsub", "CQR")):
            p = f"aqc.{t}.A.{m}.a0.10."
            cells = [cov(V[p + "cov_pooled.mean"]),
                     worst_cell(V, p + "cov_worst_ge10.mean", p + "n_wb_ge10.mean"),
                     worst_cell(V, p + "cov_worst_ge30.mean", p + "n_wb_ge30.mean"),
                     boot_cell(V, p + "boot_seed0.cov_wb"),
                     cov(V[f"aqc.{t}.A.{m}.a0.05.cov_wb.mean"]), cov(V[f"aqc.{t}.A.{m}.a0.20.cov_wb.mean"])]
            cells += [cov(V[p + f"tier_{x}.cov_pooled.mean"]) for x in "CDE"]
            out.append((t, ml, cells))
    return out


def write_prereg_tables(V: dict) -> None:
    """Tables S14 and S16: preregistered endpoints of Amendments 6 and 7 that no other table prints (review fix M1)."""
    out = [r"\begin{table}[!tp]", r"\centering",
           r"\caption{Sentinel-2 test, all preregistered coverage endpoints (Amendment 6), $\pm$24\,h window, $\alpha = 0.10$ unless stated, "
           r"for the four targets: pooled coverage, coverage of the worst water body among those with at least 5 and at least 10 match-ups "
           r"(number of such water bodies in parentheses), the cluster-bootstrap 95\% interval of the water-body-averaged coverage, "
           r"and the water-body-averaged coverage at $\alpha = 0.05$ and $0.20$. Descriptive: no target reaches the preregistered minimum size.}",
           r"\label{tab:sat_prereg}", r"\scriptsize\renewcommand{\arraystretch}{0.9}", r"\setlength{\tabcolsep}{1.8pt}",
           r"\begin{tabular}{@{}llccccccc@{}}", r"\toprule",
           r"Target & Method & Arm & Pooled & Worst, $\ge$5 & Worst, $\ge$10 & Bootstrap 95\% & $\alpha=0.05$ & $\alpha=0.20$ \\", r"\midrule"]
    rows = prereg_rows(V)
    for i, (t, ml, arm, cells) in enumerate(rows):
        first = arm == "R" and ml == "Split"
        if i and first:
            out.append(r"\addlinespace[2pt]")
        out.append((SHORT[t] if first else "") + f" & {ml if arm == 'R' else ''} & {arm} & " + " & ".join(cells) + r" \\")
    note = (r"Arm R: in situ simulated MSI input of the same samples; A: Sentinel-2 input; C: recalibration on half of the satellite water bodies "
            r"(pooled coverage and worst-water-body coverage are means over 200 partitions; no bootstrap interval is defined). "
            r"The bootstrap interval resamples water bodies and uses the intervals of model seed 0. Nominal coverage is 0.90, 0.95 and 0.80 in the last three columns.")
    out += [r"\bottomrule", r"\end{tabular}", r"\par\smallskip\raggedright\footnotesize " + note, r"\end{table}"]
    (TAB / "tableS_sat_prereg.tex").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")

    out = [r"\begin{table}[!tp]", r"\centering",
           r"\caption{AquaCorr-Global test, all preregistered coverage endpoints of arm A (Amendment 7), $\alpha = 0.10$ unless stated: "
           r"pooled coverage, coverage of the worst cluster among those with at least 10 and at least 30 match-ups (number of such clusters in "
           r"parentheses), the cluster-bootstrap 95\% interval of the cluster-averaged coverage (model-seed 0), the cluster-averaged coverage at "
           r"$\alpha = 0.05$ and $0.20$, and pooled coverage by AquaCorr quality tier (C, D, E). Not interpretable as evidence of satellite transfer "
           r"(Section~\ref{supp:aqc}).}",
           r"\label{tab:sat_aqc_prereg}", r"\scriptsize\renewcommand{\arraystretch}{0.9}", r"\setlength{\tabcolsep}{1.8pt}",
           r"\begin{tabular}{@{}llccccccccc@{}}", r"\toprule",
           r"Target & Method & Pooled & Worst, $\ge$10 & Worst, $\ge$30 & Bootstrap 95\% & $\alpha=0.05$ & $\alpha=0.20$ & C & D & E \\", r"\midrule"]
    for i, (t, ml, cells) in enumerate(aqc_prereg_rows(V)):
        if i == 2:
            out.append(r"\addlinespace[2pt]")
        out.append((SHORT[t] if ml == "Split" else "") + f" & {ml} & " + " & ".join(cells) + r" \\")
    tiers = "; ".join(f"{SHORT[t]} {n(V[f'aqc.{t}.A.split_gsub.a0.10.tier_C.n'])}, {n(V[f'aqc.{t}.A.split_gsub.a0.10.tier_D.n'])} "
                      f"and {n(V[f'aqc.{t}.A.split_gsub.a0.10.tier_E.n'])}" for t in ("Chla", "TSS"))
    note = rf"Match-ups in tiers C, D and E: {tiers}. Nominal coverage is 0.90, 0.95 and 0.80 at $\alpha = 0.10$, $0.05$ and $0.20$."
    out += [r"\bottomrule", r"\end{tabular}", r"\par\smallskip\raggedright\footnotesize " + note, r"\end{table}"]
    (TAB / "tableS_sat_aqc_prereg.tex").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    V = load_ledger()
    NW = {3: "three", 2: "two"}
    # session 5 review fix m13: the reason arm C is absent for Chl-a is the calibration half, not the water-body count
    chla_note = lambda w: (rf" (not computed for Chl-a: with {NW[int(V[f'sat.{w}.Chla.n_test_wb']) // 2]} calibration water bodies "
                           r"the split-conformal interval at $\alpha = 0.10$ is infinite)")
    base_note = (
        r"$\alpha = 0.10$ (nominal coverage 0.90); coverage is averaged over test water bodies and then over 20 model seeds "
        r"(arms A and R) or 200 random partitions of the water bodies (arm C). Width factor: median multiplicative width "
        r"$10^{u-l}$. Arm R: the same intervals on the in situ simulated MSI reflectance of the same samples; arm A: on the "
        r"Sentinel-2 Level-2A reflectance; arm C: recalibrated on half of the satellite water bodies and evaluated on the other half "
        r"@@CHLA@@. Arms A and R share the split-conformal limits, so their widths are equal. ")
    note_main = (flow_note(V, "w24", "24") + r" Descriptive: no target reaches the preregistered minimum of "
                 + MINIMUM + ". " + base_note.replace("@@CHLA@@", chla_note("w24")))
    (TAB / "tableSAT_s2.tex").write_text(sat_table(
        V, "w24", ["Chla", "TSS"],
        r"Coverage and width of GLORIA-calibrated intervals on Sentinel-2 match-ups for the two primary targets, "
        r"in situ reference (R), satellite input (A) and satellite recalibration (C).",
        "tab:sat", note_main, star=True), encoding="utf-8", newline="\n")
    (TAB / "tableS_sat_other.tex").write_text(sat_table(
        V, "w24", ["aCDOM440", "Secchi_depth"],
        r"Sentinel-2 match-up test for $a_\mathrm{CDOM}(440)$ and Secchi depth, $\pm$24\,h window: coverage and width of "
        r"GLORIA-calibrated intervals by arm.",
        "tab:sat_other", flow_note(V, "w24", "24") + " " + base_note.replace("@@CHLA@@", "").replace(" . Arms", ". Arms"), star=False), encoding="utf-8", newline="\n")
    (TAB / "tableS_sat_w3.tex").write_text(sat_table(
        V, "w3", ["Chla", "TSS"],
        r"Sensitivity of the Sentinel-2 match-up test to a $\pm$3\,h window (Chl-a and TSS). "
        r"$a_\mathrm{CDOM}(440)$ and Secchi depth fall below the preregistered minimum for reporting (50 match-ups over 15 water bodies) "
        r"and are not reported.",
        "tab:sat_w3", flow_note(V, "w3", "3") + " " + base_note.replace("@@CHLA@@", chla_note("w3")), star=False), encoding="utf-8", newline="\n")

    # point accuracy: median absolute log10 error of the point models on satellite (A) and in situ simulated (R) inputs
    models = {"Chla": [("const", "Constant median"), ("lgbm", "LightGBM"), ("ridge", "Ridge"), ("emp_ndci", "NDCI"), ("emp_oc", "OC-type ratio")],
              "TSS": [("const", "Constant median"), ("lgbm", "LightGBM"), ("ridge", "Ridge"), ("emp_nechad", "Nechad")],
              "aCDOM440": [("const", "Constant median"), ("lgbm", "LightGBM"), ("ridge", "Ridge"), ("emp_ratio", "Band ratio")],
              "Secchi_depth": [("const", "Constant median"), ("lgbm", "LightGBM"), ("ridge", "Ridge"), ("emp_ratio", "Band ratio")]}
    out = [r"\begin{table}[!tp]", r"\centering",
           r"\caption{Point accuracy on the Sentinel-2 match-ups, $\pm$24\,h window: median absolute error in log$_{10}$ units, and bias in log$_{10}$ units "
           r"(prediction minus observation), for satellite inputs (A) and in situ simulated MSI inputs of the same samples (R).}",
           r"\label{tab:sat_point}", r"\footnotesize\renewcommand{\arraystretch}{0.9}", r"\setlength{\tabcolsep}{5pt}",
           r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule",
           r"Target & Model & Error A & Bias A & Error R & Bias R \\", r"\midrule"]
    for t, ms in models.items():
        for i, (k, lab) in enumerate(ms):
            g = lambda arm, s: V[f"sat.w24.{t}.point.{arm}.{k}.{s}_log10"]
            out.append((SHORT[t] if i == 0 else "") + f" & {lab} & {g('A', 'mdae'):.3f} & {sgn(g('A', 'bias'))} & "
                       f"{g('R', 'mdae'):.3f} & {sgn(g('R', 'bias'))}" + r" \\")
        if t != "Secchi_depth":
            out.append(r"\addlinespace[2pt]")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TAB / "tableS_sat_point.tex").write_text("\n".join(out).replace("+-", "-") + "\n", encoding="utf-8", newline="\n")

    # AquaCorr-Global (Amendment 7)
    out = [r"\begin{table}[!tp]", r"\centering",
           r"\caption{AquaCorr-Global Sentinel-2 test (Amendment 7), $\alpha = 0.10$: GLORIA-calibrated intervals on AquaCorr reflectance (A) "
           r"and recalibration on $k$ AquaCorr clusters (C). Coverage is averaged over clusters and over 20 model seeds (A) or 200 partitions (C); "
           r"the width factor is the median multiplicative width $10^{u-l}$. Not interpretable as evidence of satellite transfer (Section~\ref{supp:aqc}).}",
           r"\label{tab:sat_aqc}", r"\footnotesize\renewcommand{\arraystretch}{0.9}", r"\setlength{\tabcolsep}{4pt}",
           r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule",
           r"Target & Arm & Coverage, split & Coverage, CQR & Width, split & Width, CQR \\", r"\midrule"]
    arms = [("A", "A"), ("C_k10", "C, $k=10$"), ("C_k20", "C, $k=20$"), ("C_k50", "C, $k=50$"), ("C_kall", "C, all")]
    for t in ("Chla", "TSS"):
        for i, (key, lab) in enumerate(arms):
            g = lambda m, s: V[f"aqc.{t}.{key}.{m}.a0.10.{s}"]
            out.append((SHORT[t] if i == 0 else "") + f" & {lab} & {cov(g('split_gsub', 'cov_wb.mean'))} & {cov(g('cqr_gsub', 'cov_wb.mean'))} & "
                       f"{wid(g('split_gsub', 'width_wb.mean'))} & {wid(g('cqr_gsub', 'width_wb.mean'))}" + r" \\")
        if t == "Chla":
            out.append(r"\addlinespace[2pt]")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TAB / "tableS_sat_aqc.tex").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    write_prereg_tables(V)
    print("wrote tableSAT_s2, tableS_sat_other, tableS_sat_w3, tableS_sat_point, tableS_sat_aqc, tableS_sat_prereg, tableS_sat_aqc_prereg")


if __name__ == "__main__":
    main()
