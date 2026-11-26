"""Claims for every number printed about the Sentinel-2 test (session 5, pre-registration Amendments 6 and 7).

Used by src/check_numbers.py. Ledger keys: sat.w24.<target>.<arm>.<method>.a0.10.<stat>, sat.w3.*, aqc.*,
sat.w<h>.flow.<i>.samples (written by src/make_tables_satellite.load_ledger from results/satellite_v1).
Each claim is (id, block, printed string, computed string); both must agree and the printed string must occur in the block.
"""
from __future__ import annotations

import math


def fmt(v: float, rule: str) -> str:
    kind, n = rule[0], int(rule[1:])
    if kind == "d":
        return f"{v:.{n}f}"
    if kind == "i":
        return f"{round(v):,}"
    if kind == "s":
        d = n - 1 - math.floor(math.log10(abs(v)))
        return f"{round(v, d):.{max(d, 0)}f}"
    raise ValueError(rule)


def satellite_claims(vals: dict) -> list[tuple[str, str, str, str]]:
    out: list[tuple[str, str, str, str]] = []
    if "sat.w24.flow.0.samples" not in vals:
        print("  WARN satellite ledgers not found (results/satellite_v1): satellite claims skipped")
        return out

    def add(cid, block, printed, computed):
        out.append((cid, block, printed, computed))

    SP, CQ = "split_gsub", "cqr_gsub"
    T4 = ["Chla", "TSS", "aCDOM440", "Secchi_depth"]
    AC = r"\acdom{}"

    def sv(w, t, arm, m, stat):
        return vals[f"sat.{w}.{t}.{arm}.{m}.a0.10.{stat}"]

    def d3(v):
        return fmt(v, "d3")

    def w3s(v):
        return fmt(v, "s3")

    def n_(k):
        return fmt(vals[k], "i1")

    def pt(t, arm, k):
        return vals[f"sat.w24.{t}.point.{arm}.{k}.mdae_log10"]

    nt = {t: (n_(f"sat.w24.{t}.n_test"), n_(f"sat.w24.{t}.n_test_wb")) for t in T4}
    f0, f2, f3, f6 = (n_(f"sat.w24.flow.{i}.samples") for i in (0, 2, 3, 6))

    # ---- flow and counts
    add("sat.flow_res", "body",
        f"Of {f0} eligible samples, {f2} had a Sentinel-2 acquisition within 24~h, {f3} passed the water and cloud mask and {f6} remained after all rules",
        "Of 2,311 eligible samples, 1,103 had a Sentinel-2 acquisition within 24~h, 99 passed the water and cloud mask and 91 remained after all rules")
    add("sat.counts_res", "body",
        "{} match-ups in {} water bodies for Chl-a, {} in {} for TSS, {} in {} for {} and {} in {} for Secchi depth".format(
            *nt["Chla"], *nt["TSS"], *nt["aCDOM440"], AC, *nt["Secchi_depth"]),
        "25 match-ups in 6 water bodies for Chl-a, 78 in 24 for TSS, 78 in 24 for " + AC + " and 89 in 25 for Secchi depth")
    ns = [vals[f"sat.w24.{t}.n_test"] for t in T4]
    nw = [vals[f"sat.w24.{t}.n_test_wb"] for t in T4]
    add("sat.counts_data", "body",
        f"Of {f0} eligible samples, {f2} had a Sentinel-2 acquisition within 24~h and {f6} remained after all rules, and each target had "
        f"{fmt(min(ns), 'i1')} to {fmt(max(ns), 'i1')} match-ups in {fmt(min(nw), 'i1')} to {fmt(max(nw), 'i1')} water bodies",
        "Of 2,311 eligible samples, 1,103 had a Sentinel-2 acquisition within 24~h and 91 remained after all rules, and each target had 25 to 89 match-ups in 6 to 25 water bodies")
    add("sat.wb_range_disc", "body", f"{fmt(min(nw), 'i1')} to {fmt(max(nw), 'i1')} water bodies per target",
        "6 to 25 water bodies per target")
    add("sat.n91_lim", "body", f"{f6} Sentinel-2 match-ups, below the preregistered minimum",
        "91 Sentinel-2 match-ups, below the preregistered minimum")
    add("sat.min_all_targets", "body",
        "No target reached the preregistered minimum of 100 match-ups over 20 water bodies",
        "No target reached the preregistered minimum of 100 match-ups over 20 water bodies"
        if all(vals[f"sat.w24.{t}.meets_min_size"] == 0 for t in T4) else "a target met the minimum")

    # ---- Results: coverage, width, arm C
    add("sat.A_cov", "body",
        f"was {d3(sv('w24', 'Chla', 'A', SP, 'cov_wb.mean'))} for Chl-a and {d3(sv('w24', 'TSS', 'A', SP, 'cov_wb.mean'))} for TSS "
        f"with split conformal, and {d3(sv('w24', 'Chla', 'A', CQ, 'cov_wb.mean'))} and {d3(sv('w24', 'TSS', 'A', CQ, 'cov_wb.mean'))} with CQR",
        "was 0.611 for Chl-a and 0.840 for TSS with split conformal, and 0.750 and 0.843 with CQR")
    add("sat.R_cov", "body",
        f"covered {d3(sv('w24', 'Chla', 'R', SP, 'cov_wb.mean'))} and {d3(sv('w24', 'TSS', 'R', SP, 'cov_wb.mean'))} with split conformal "
        f"and {d3(sv('w24', 'Chla', 'R', CQ, 'cov_wb.mean'))} and {d3(sv('w24', 'TSS', 'R', CQ, 'cov_wb.mean'))} with CQR",
        "covered 0.909 and 0.981 with split conformal and 0.998 and 0.958 with CQR")
    same = sv("w24", "Chla", "A", SP, "width_wb.mean") == sv("w24", "Chla", "R", SP, "width_wb.mean")
    add("sat.width_AR", "body",
        f"their widths agree ({w3s(sv('w24', 'Chla', 'A', SP, 'width_wb.mean'))} and {w3s(sv('w24', 'TSS', 'A', SP, 'width_wb.mean'))})",
        "their widths agree (11.8 and 39.1)" if same else "A and R widths differ")
    add("sat.width_cqr", "body",
        f"from {w3s(sv('w24', 'Chla', 'R', CQ, 'width_wb.mean'))} to {w3s(sv('w24', 'Chla', 'A', CQ, 'width_wb.mean'))} for Chl-a and "
        f"from {w3s(sv('w24', 'TSS', 'R', CQ, 'width_wb.mean'))} to {w3s(sv('w24', 'TSS', 'A', CQ, 'width_wb.mean'))} for TSS",
        "from 17.5 to 26.4 for Chl-a and from 21.2 to 43.6 for TSS")
    c_sp, c_cq = d3(sv("w24", "TSS", "C", SP, "cov_wb.mean")), d3(sv("w24", "TSS", "C", CQ, "cov_wb.mean"))
    add("sat.armC_tss", "body",
        f"restored the TSS coverage to {c_sp} with both methods, at a median width factor of "
        f"{fmt(sv('w24', 'TSS', 'C', SP, 'width_wb.mean'), 'i1')} for split conformal against "
        f"{w3s(sv('w24', 'TSS', 'A', SP, 'width_wb.mean'))} in arm A. The 2.5th percentile over partitions was "
        f"{d3(sv('w24', 'TSS', 'C', SP, 'cov_wb.p025'))} for split conformal and {d3(sv('w24', 'TSS', 'C', CQ, 'cov_wb.p025'))} for CQR",
        ("restored the TSS coverage to 0.932 with both methods, at a median width factor of 795 for split conformal against 39.1 "
         "in arm A. The 2.5th percentile over partitions was 0.775 for split conformal and 0.721 for CQR") if c_sp == c_cq else "arm C split and CQR coverage differ")
    add("sat.width_reached", "body", f"reached {fmt(sv('w24', 'TSS', 'C', SP, 'width_wb.mean'), 'i1')}, which suggests",
        "reached 795, which suggests")
    add("sat.other_A", "body",
        f"arm A covered {d3(sv('w24', 'Secchi_depth', 'A', SP, 'cov_wb.mean'))} and {d3(sv('w24', 'aCDOM440', 'A', SP, 'cov_wb.mean'))}",
        "arm A covered 0.783 and 0.831")

    # ---- point accuracy
    add("sat.pt_A", "body",
        f"({d3(pt('Chla', 'A', 'lgbm'))} against {d3(pt('Chla', 'A', 'const'))}) and for TSS "
        f"({d3(pt('TSS', 'A', 'lgbm'))} against {d3(pt('TSS', 'A', 'const'))})",
        "(0.271 against 0.173) and for TSS (0.316 against 0.275)")
    add("sat.pt_R", "body",
        f"for TSS ({d3(pt('TSS', 'R', 'lgbm'))}) but not for Chl-a ({d3(pt('Chla', 'R', 'lgbm'))})",
        "for TSS (0.128) but not for Chl-a (0.270)")
    ok = (pt("Chla", "A", "lgbm") > pt("Chla", "A", "const") and pt("TSS", "A", "lgbm") > pt("TSS", "A", "const")
          and pt("TSS", "R", "lgbm") < pt("TSS", "R", "const") and pt("Chla", "R", "lgbm") > pt("Chla", "R", "const"))
    add("sat.pt_order", "body", "exceeded that of the constant median for Chl-a",
        "exceeded that of the constant median for Chl-a" if ok else "point ordering changed")

    # ---- +-3 h window
    add("sat.w3_main", "body",
        f"left {n_('sat.w3.Chla.n_test')} match-ups in {n_('sat.w3.Chla.n_test_wb')} water bodies for Chl-a and "
        f"{n_('sat.w3.TSS.n_test')} in {n_('sat.w3.TSS.n_test_wb')} for TSS, with arm A split-conformal coverage of "
        f"{d3(sv('w3', 'Chla', 'A', SP, 'cov_wb.mean'))} and {d3(sv('w3', 'TSS', 'A', SP, 'cov_wb.mean'))}",
        "left 13 match-ups in 4 water bodies for Chl-a and 41 in 18 for TSS, with arm A split-conformal coverage of 0.741 and 0.847")

    # ---- Discussion, abstract, conclusions, highlights
    A_all = [sv("w24", t, "A", m, "cov_wb.mean") for t in ("Chla", "TSS") for m in (SP, CQ)]
    R_all = [sv("w24", t, "R", m, "cov_wb.mean") for t in ("Chla", "TSS") for m in (SP, CQ)]
    rngA = f"{d3(min(A_all))} to {d3(max(A_all))}"
    add("sat.disc_A", "body", f"gave water-body-averaged coverage of {rngA} for Chl-a and TSS against a nominal 0.90",
        "gave water-body-averaged coverage of 0.611 to 0.843 for Chl-a and TSS against a nominal 0.90")
    add("sat.disc_R", "body", f"covered {d3(min(R_all))} or more", "covered 0.909 or more")
    add("sat.abs_A", "abstract", f"gave water-body-averaged coverage of {rngA} for Chl-a and TSS on satellite reflectance",
        "gave water-body-averaged coverage of 0.611 to 0.843 for Chl-a and TSS on satellite reflectance")
    add("sat.abs_R", "abstract", f"against {d3(min(R_all))} or more", "against 0.909 or more")
    add("sat.abs_n", "abstract", f"A descriptive test on {f6} Sentinel-2 match-ups", "A descriptive test on 91 Sentinel-2 match-ups")
    add("sat.con_A", "conclusions", f"gave water-body-averaged coverage of {rngA} for Chl-a and TSS against 0.90",
        "gave water-body-averaged coverage of 0.611 to 0.843 for Chl-a and TSS against 0.90")
    add("sat.con_R", "conclusions", f"They covered {d3(min(R_all))} or more", "They covered 0.909 or more")
    add("sat.con_n", "conclusions", f"A descriptive test on {f6} Sentinel-2 match-ups", "A descriptive test on 91 Sentinel-2 match-ups")
    add("sat.hl", "highlights", f"covered {rngA}, not 0.90", "covered 0.611 to 0.843, not 0.90")

    # ---- Supplement
    def S(t, arm, stat):
        return sv("w24", t, arm, SP, stat)

    add("sat.s_other", "body",
        f"arm R covered {d3(S('Secchi_depth', 'R', 'cov_wb.mean'))} and {d3(S('aCDOM440', 'R', 'cov_wb.mean'))} for Secchi depth and {AC}, "
        f"arm A covered {d3(S('Secchi_depth', 'A', 'cov_wb.mean'))} and {d3(S('aCDOM440', 'A', 'cov_wb.mean'))}, and arm C covered "
        f"{d3(S('Secchi_depth', 'C', 'cov_wb.mean'))} and {d3(S('aCDOM440', 'C', 'cov_wb.mean'))} at median width factors of "
        f"{fmt(S('Secchi_depth', 'C', 'width_wb.mean'), 'i1')} and {fmt(S('aCDOM440', 'C', 'width_wb.mean'), 'i1')}",
        "arm R covered 0.994 and 0.990 for Secchi depth and " + AC + ", arm A covered 0.783 and 0.831, and arm C covered 0.920 "
        "and 0.909 at median width factors of 108 and 375")

    def w3f(i):
        return n_(f"sat.w3.flow.{i}.samples")

    add("sat.s_w3acq", "body", f"{w3f(2)} had a Sentinel-2 acquisition within 3~h",
        "648 had a Sentinel-2 acquisition within 3~h")
    add("sat.s_w3flow", "body",
        f"{w3f(3)} passed the water and cloud mask and {w3f(6)} remained, which is {n_('sat.w3.Chla.n_test')} match-ups in "
        f"{n_('sat.w3.Chla.n_test_wb')} water bodies for Chl-a and {n_('sat.w3.TSS.n_test')} in {n_('sat.w3.TSS.n_test_wb')} for TSS",
        "54 passed the water and cloud mask and 47 remained, which is 13 match-ups in 4 water bodies for Chl-a and 41 in 18 for TSS")
    add("sat.s_w3small", "body",
        f"Secchi depth ({n_('sat.w3.Secchi_depth.n_test')} match-ups, {n_('sat.w3.Secchi_depth.n_test_wb')} water bodies) and "
        f"{AC} ({n_('sat.w3.aCDOM440.n_test')}, {n_('sat.w3.aCDOM440.n_test_wb')})",
        "Secchi depth (46 match-ups, 18 water bodies) and " + AC + " (41, 18)")
    add("sat.s_w3R", "body",
        f"against {d3(sv('w3', 'Chla', 'R', SP, 'cov_wb.mean'))} and {d3(sv('w3', 'TSS', 'R', SP, 'cov_wb.mean'))} in arm R",
        "against 0.883 and 0.992 in arm R")
    add("sat.s_pt", "body",
        f"{AC} ({d3(pt('aCDOM440', 'A', 'lgbm'))} against {d3(pt('aCDOM440', 'A', 'const'))}) and not for Secchi depth "
        f"({d3(pt('Secchi_depth', 'A', 'lgbm'))} against {d3(pt('Secchi_depth', 'A', 'const'))})",
        AC + " (0.386 against 0.405) and not for Secchi depth (0.224 against 0.153)")
    ok = [pt(t, "R", "lgbm") < pt(t, "R", "const") for t in T4] == [False, True, True, True]
    add("sat.s_pt_R", "body", "its error was below that of the constant for three of the four targets, all except Chl-a",
        "its error was below that of the constant for three of the four targets, all except Chl-a" if ok else "R point ordering changed")

    def aq(t, k):
        return n_(f"aqc.{t}.{k}")

    add("sat.s_aqc_flow", "body",
        f"{aq('Chla', 'n_test')} match-ups at {aq('Chla', 'n_test_sites')} sites in {aq('Chla', 'n_test_wb')} clusters, and for TSS "
        f"{aq('TSS', 'n_test')} match-ups at {aq('TSS', 'n_test_sites')} sites in {aq('TSS', 'n_test_wb')} clusters",
        "22,067 match-ups at 5,435 sites in 2,640 clusters, and for TSS 56,567 match-ups at 13,475 sites in 7,207 clusters")

    def ag(t, arm, m, stat):
        return vals[f"aqc.{t}.{arm}.{m}.a0.10.{stat}"]

    add("sat.s_aqc_A", "body",
        f"covered {d3(ag('Chla', 'A', SP, 'cov_wb.mean'))} with split conformal and {d3(ag('Chla', 'A', CQ, 'cov_wb.mean'))} with CQR "
        f"for Chl-a, and {d3(ag('TSS', 'A', SP, 'cov_wb.mean'))} and {d3(ag('TSS', 'A', CQ, 'cov_wb.mean'))} for TSS",
        "covered 0.658 with split conformal and 0.751 with CQR for Chl-a, and 0.403 and 0.532 for TSS")

    def ap(t, k):
        return d3(vals[f"aqc.{t}.point.A.{k}.mdae_log10"])

    add("sat.s_aqc_pt", "body",
        f"({ap('Chla', 'lgbm')} against {ap('Chla', 'const')} for Chl-a, {ap('TSS', 'lgbm')} against {ap('TSS', 'const')} for TSS)",
        "(0.552 against 0.489 for Chl-a, 0.949 against 0.413 for TSS)")
    wk = ag("Chla", "C_k10", SP, "width_wb.mean")
    e = int(math.floor(math.log10(wk)))
    add("sat.s_aqc_C", "body",
        f"{d3(ag('Chla', 'C_k10', SP, 'cov_wb.mean'))} with split conformal for Chl-a at $k = 10$, but at a median width factor of "
        f"${wk / 10 ** e:.2f}" + r"\times10^{" + f"{e}" + "}$",
        r"0.909 with split conformal for Chl-a at $k = 10$, but at a median width factor of $7.65\times10^{4}$")

    # ================= session 5 review fixes (research/session5/06_REVIEW_FIXES.md) =================
    WORD = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}

    def boot(t, m, arm="A", lo=True):
        return vals[f"sat.w24.{t}.{arm}.{m}.a0.10.boot_seed0.cov_wb_{'lo' if lo else 'hi'}"]

    def contains90(t, m):
        return boot(t, m) <= 0.90 <= boot(t, m, lo=False)

    all_contain = all(contains90(t, m) for t in ("Chla", "TSS") for m in (SP, CQ))
    wC, le2 = vals["sat.w24.Chla.n_test_wb"], vals["sat.w24.Chla.n_wb_le2"]
    add("sat.b1_chla", "body",
        f"The {n_('sat.w24.Chla.n_test')} match-ups lie in {WORD[int(wC)]} water bodies, {WORD[int(le2)]} of which hold one or two match-ups each",
        "The 25 match-ups lie in six water bodies, four of which hold one or two match-ups each")
    chla_ok = contains90("Chla", SP)
    add("sat.b1_pooled", "body",
        f"Pooled coverage was {d3(sv('w24', 'Chla', 'A', SP, 'cov_pooled.mean'))} on satellite input against "
        f"{d3(sv('w24', 'Chla', 'R', SP, 'cov_pooled.mean'))} on in situ simulated input, and the water-body bootstrap 95\\% interval of arm A contained 0.90 "
        f"({d3(boot('Chla', SP))} to {d3(boot('Chla', SP, lo=False))}, split conformal, seed 0)",
        ("Pooled coverage was 0.840 on satellite input against 0.884 on in situ simulated input, and the water-body bootstrap 95\\% interval "
         "of arm A contained 0.90 (0.417 to 1.000, split conformal, seed 0)") if chla_ok else "Chl-a interval excludes 0.90")
    tss_ok = contains90("TSS", SP)
    add("sat.b1_tss", "body",
        f"For TSS the gap also held for pooled coverage ({d3(sv('w24', 'TSS', 'A', SP, 'cov_pooled.mean'))} against "
        f"{d3(sv('w24', 'TSS', 'R', SP, 'cov_pooled.mean'))}), but the bootstrap interval of arm A contained 0.90 as well "
        f"({d3(boot('TSS', SP))} to {d3(boot('TSS', SP, lo=False))})",
        ("For TSS the gap also held for pooled coverage (0.871 against 0.984), but the bootstrap interval of arm A contained 0.90 as well "
         "(0.760 to 0.989)") if tss_ok else "TSS interval excludes 0.90")
    add("sat.b1_disc", "body",
        f"the bootstrap intervals of arm A contain 0.90 for both targets, and the Chl-a gap rests on {WORD[int(wC)]} water bodies",
        "the bootstrap intervals of arm A contain 0.90 for both targets, and the Chl-a gap rests on six water bodies" if all_contain
        else "an arm A bootstrap interval excludes 0.90")
    add("sat.b1_abs", "abstract",
        f"The Chl-a result rests on {n_('sat.w24.Chla.n_test')} match-ups in {WORD[int(wC)]} water bodies and is not informative, and the bootstrap "
        "intervals for both targets contain 0.90",
        "The Chl-a result rests on 25 match-ups in six water bodies and is not informative, and the bootstrap intervals for both targets contain 0.90"
        if all_contain else "an arm A bootstrap interval excludes 0.90")
    add("sat.b1_con", "conclusions",
        f"The Chl-a figure rests on {n_('sat.w24.Chla.n_test')} match-ups in {WORD[int(wC)]} water bodies and the bootstrap intervals of arm A contain 0.90 for both targets",
        "The Chl-a figure rests on 25 match-ups in six water bodies and the bootstrap intervals of arm A contain 0.90 for both targets"
        if all_contain else "an arm A bootstrap interval excludes 0.90")

    # m4: empirical baselines against LightGBM and the constant, satellite input
    emp_ok = (pt("Chla", "A", "emp_ndci") < min(pt("Chla", "A", "lgbm"), pt("Chla", "A", "const"))
              and pt("TSS", "A", "emp_nechad") < min(pt("TSS", "A", "lgbm"), pt("TSS", "A", "const")))
    add("sat.m4", "body",
        f"The NDCI and Nechad forms had smaller errors than both ({d3(pt('Chla', 'A', 'emp_ndci'))} for Chl-a, "
        f"{d3(pt('TSS', 'A', 'emp_nechad'))} for TSS; Supplementary Table~S13)",
        "The NDCI and Nechad forms had smaller errors than both (0.151 for Chl-a, 0.247 for TSS; Supplementary Table~S13)" if emp_ok
        else "empirical forms no longer beat both")

    # m8: ridge against LightGBM in MdSA (point accuracy, main ledger)
    def md(t, m):
        return fmt(vals[f"cell.{t}.hyp.waterbody.primary.{m}.point.point.mdsa_mean"], "i0")

    rid_ok = all(vals[f"cell.{t}.hyp.waterbody.primary.ridge.point.point.mdsa_mean"]
                 < vals[f"cell.{t}.hyp.waterbody.primary.lgbm.point.point.mdsa_mean"] for t in ("TSS", "aCDOM440"))
    add("sat.m8_ridge", "body",
        f"had a lower MdSA than LightGBM for TSS and {AC} ({md('TSS', 'ridge')} against {md('TSS', 'lgbm')}\\% and "
        f"{md('aCDOM440', 'ridge')} against {md('aCDOM440', 'lgbm')}\\%)",
        "had a lower MdSA than LightGBM for TSS and " + AC + " (69 against 71\\% and 66 against 71\\%)" if rid_ok else "ridge no longer lower")

    # supplement: bootstrap intervals and the Chl-a water bodies
    add("sat.s_boot", "body",
        f"{d3(boot('Chla', SP))} to {d3(boot('Chla', SP, lo=False))} for Chl-a, and {d3(boot('TSS', SP))} to {d3(boot('TSS', SP, lo=False))} "
        f"(split conformal) and {d3(boot('TSS', CQ))} to {d3(boot('TSS', CQ, lo=False))} (CQR) for TSS",
        "0.417 to 1.000 for Chl-a, and 0.760 to 0.989 (split conformal) and 0.671 to 0.949 (CQR) for TSS"
        if all_contain and boot("Chla", SP) == boot("Chla", CQ) else "bootstrap intervals changed")

    def wbc(arm, slug):
        return d3(vals[f"sat.w24.Chla.{arm}.split_gsub.a0.10.wb.{slug}.cov"])

    def wbn(slug):
        return n_(f"sat.w24.Chla.n_wb.{slug}")

    add("sat.s_chla_ge5", "body",
        f"{WORD[int(vals['sat.w24.Chla.n_wb_ge5'])]} of the {WORD[int(wC)]} water bodies hold five or more match-ups, "
        f"{n_('sat.w24.Chla.n_in_wb_ge5')} of the {n_('sat.w24.Chla.n_test')} in all",
        "two of the six water bodies hold five or more match-ups, 19 of the 25 in all")
    add("sat.s_chla_big", "body",
        f"They were covered at {wbc('A', 'burrinjuck_dam')} (Burrinjuck Dam, {wbn('burrinjuck_dam')} match-ups) and {wbc('A', 'lake_hume')} "
        f"(Lake Hume, {wbn('lake_hume')}) in arm A, against {wbc('R', 'burrinjuck_dam')} and {wbc('R', 'lake_hume')} in arm R",
        "They were covered at 0.944 (Burrinjuck Dam, 8 match-ups) and 0.923 (Lake Hume, 11) in arm A, against 0.863 and 0.891 in arm R")
    add("sat.s_chla_small", "body",
        f"(Lake Dartmouth {wbc('A', 'lake_dartmouth')}, Blowering Reservoir {wbc('A', 'blowering_reservoir')}, Lake Jindabyne {wbc('A', 'lake_jindabyne')})",
        "(Lake Dartmouth 0.000, Blowering Reservoir 0.300, Lake Jindabyne 0.500)")

    # AquaCorr offset (m6) and baselines
    def aqm(k):
        return vals[f"aqc.Chla.rrs_median_{k}"]

    def glm(k):
        return vals[f"gloria.Chla.msi_median_{k}"]

    ratios = [aqm(k) / glm(k) for k in ("B2", "B3", "B4")]
    add("sat.s_aqc_offset", "body",
        f"are {fmt(aqm('B2'), 'd3')}, {fmt(aqm('B3'), 'd3')} and {fmt(aqm('B4'), 'd3')}~sr$^{{-1}}$ at 492, 560 and 665~nm. The corresponding "
        f"simulated MSI medians of the GLORIA training rows are {fmt(glm('B2'), 'd4')}, {fmt(glm('B3'), 'd4')} and {fmt(glm('B4'), 'd4')}~sr$^{{-1}}$ "
        "for bands B2, B3 and B4, about an order of magnitude lower",
        "are 0.070, 0.092 and 0.091~sr$^{-1}$ at 492, 560 and 665~nm. The corresponding simulated MSI medians of the GLORIA training rows are "
        "0.0062, 0.0105 and 0.0047~sr$^{-1}$ for bands B2, B3 and B4, about an order of magnitude lower"
        if min(ratios) > 8 else "AquaCorr offset no longer an order of magnitude")

    def gs(k):
        return fmt(vals[f"aqc.gloria_subset.rrs_median_{k}"], "d3")

    add("sat.s_aqc_gsub", "body",
        f"The {n_('aqc.gloria_subset.n')} rows of the database that come from GLORIA stations also lie above those values, with medians of "
        f"{gs('B2')}, {gs('B3')} and {gs('B4')}~sr$^{{-1}}$",
        "The 412 rows of the database that come from GLORIA stations also lie above those values, with medians of 0.031, 0.044 and 0.020~sr$^{-1}$"
        if all(vals[f"aqc.gloria_subset.rrs_median_{k}"] > vals[f"gloria.Chla.msi_median_{k}"] for k in ("B2", "B3", "B4")) else "GLORIA subset no longer above")

    def apt(t, k):
        return d3(vals[f"aqc.{t}.point.A.{k}.mdae_log10"])

    add("sat.s_aqc_pt2", "body",
        f"({apt('Chla', 'emp_oc')} against {apt('Chla', 'const')} for the constant, {apt('Chla', 'lgbm')} for LightGBM and {apt('Chla', 'ridge')} for the ridge baseline). "
        f"For TSS the ridge baseline ({apt('TSS', 'ridge')}), LightGBM ({apt('TSS', 'lgbm')}) and the Nechad form ({apt('TSS', 'emp_nechad')}) were all worse than the constant ({apt('TSS', 'const')})",
        "(0.476 against 0.489 for the constant, 0.552 for LightGBM and 0.603 for the ridge baseline). For TSS the ridge baseline (0.992), "
        "LightGBM (0.949) and the Nechad form (1.334) were all worse than the constant (0.413)")

    # tables written by src/make_tables_satellite.py: the printed rows must be the ledger rows
    from make_tables_satellite import aqc_prereg_rows, prereg_rows
    for t, ml, arm, cells in prereg_rows(vals):
        add(f"sat.tab_prereg.{t}.{ml}.{arm}", "table_prereg", " & ".join(cells) + r" \\", " & ".join(cells) + r" \\")
    for t, ml, cells in aqc_prereg_rows(vals):
        add(f"sat.tab_aqcprereg.{t}.{ml}", "table_aqcprereg", " & ".join(cells) + r" \\", " & ".join(cells) + r" \\")
    return out
