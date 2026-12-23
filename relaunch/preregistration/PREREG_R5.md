# PREREG_R5: preregistered replication of the training-side finding on new Sentinel-2 scenes and a second atmospheric-correction processor

Status: FROZEN when its SHA256 is recorded in progress.md ("PREREG_R5 frozen") and in `PREREG_R5.sha256`. Written by
the R5 lead (Opus) on 2026-12-22 under project CLAUDE.md s.8, from research/relaunch/R5_PLAN.md. Every rule below is
fixed before any R5 input (new ACOLITE pixel rows of set N, any C2RCC value) has been compared with an in situ value or a
label, and before any R5 interval, coverage, interval score or error has been computed.

## 0. What was known when this file was written (disclosure)
1. Development and earlier confirmatory data (seen): GLORIA in situ, all labels, Sen2Cor pairs, AquaCorr, and the R4A2
   ACOLITE confirmatory run on the 78 scenes of queue passes 1-2 (results/relaunch_r4a2/, ledger_core.csv), including
   the exploratory E1-E4 analyses. H14b and the E1 contrast were supported there (R4A2_RESULTS.md, EXPL_E123_REPORT.md).
2. Set N metadata read by the lead (counts of pairs, water bodies and label availability from scene_queue.csv and
   pair_table_v0.csv; no reflectance, residual or label value): 133 scenes, 450 pairs, 450 distinct GLORIA samples (none
   shared with the 78 scenes), 49 water bodies (WB) of which 42 also occur in the 78 scenes, 29 WB / 287 pairs with a
   Chla label, 39 WB / 291 pairs with a TSS label (before protocol screening). Set N is dominated by repeat visits to a few
   WB (the largest holds 73 pairs). All 211 scenes: 782 pairs, 109 WB, 73 Chla WB, 98 TSS WB.
3. The 6 pass-3 scenes already extracted (17SNV 2021-11-19, 2022-06-02, 2022-09-15; 32TNT 2021-09-08; 50RKU
   2021-09-11; 60HWB 2021-09-19; 84 pixel rows) entered only `qa_labelfree.py` (satellite against satellite, no in situ,
   no label) and the v2.0.0 data release. They were excluded from acolite_input.csv and from every analysis
   (orchestrate_a2.py keeps passes 1-2; the figure scene is 32TNT 2020-09-03, a pass-1/2 scene). No outcome of these six
   scenes was computed or read; they stay in set N. One pass-3 scene (17TLG 2015-08-24) has no product (not_found).
4. No C2RCC output exists. SNAP is not installed at freeze time.

## 1. Data sets and roles
- Set N (new ACOLITE): the 133 pass-3 scenes of results/fullband/scene_queue.csv with status not equal to not_found,
  ACOLITE DSF exactly as run_scene.py (10 m, same settings and version as R4A2; Rrs = rhow / pi via acolite_B1..B6 in
  Rrs as in acolite_input.csv), pair rows built by the orchestrate_a2.py rules (one row per GLORIA_ID, status ok).
- Set C (second processor): C2RCC (ESA SNAP `gpt`, operator c2rcc.msi) on all 211 scenes (78 + 133). Pixel table in
  the acolite_input.csv format (`acolite_B1..B6` hold C2RCC Rrs, plus n_valid, lag_h, cv_B3, scene_id).
- Set P (pooled ACOLITE, secondary): the 78 confirmatory scenes plus set N in one ACOLITE input table.
- Everything else (T, C, P roles; folds; f0, f_aug10, f* rule; methods; metrics; bootstrap; seeds; leakage asserts;
  tuned_params.json SHA 07e77fc4...89149) is the frozen R4A2 code `src/relaunch/r4a2/` (code hash 254314141a9c75c5e414
  dc86d84229e3179404ae896b2d75f4f7813184643c53), run with `--input acolite --acolite-file <set file> --protocol loose
  --scheme random --reps 20 --jobs 6`, outputs under results/relaunch_r4a2/r5_{N,C,P}/. Each set is analysed on its own:
  the TRC/augmentation pool and the test pairs of a set come only from that set (processor-matched residual pools:
  C2RCC residuals train and calibrate the C2RCC models). The MDN arms are not run (H15 B9/B10 reported as not run).
- "C2RCC input mode" means only this: the C2RCC table is passed through the frozen acolite loader; no frozen file
  changes. The R5 wrapper code (pixel extraction, table building, contrast script) gets its own hash, recorded in
  progress.md before the first R5 analysis call.

## 2. Primary hypotheses (loose protocol, alpha = 0.1, two-stage bootstrap B = 2000, 95 % percentile CI)
Definitions are those of the frozen analyze.py: interval score = Winkler score of finite 90 % intervals in log10 units;
coverage = water-body-weighted; f0 = clean in situ LightGBM; f* = label-free choice between f0 and f_aug10 (R4A1 rule);
"standard practice" = B2(f0), split conformal on in situ calibration with the clean in situ model.
- P1 (set N, ACOLITE, new scenes): H14b, interval score TRC(f*) - B2(f0) < 0 (ledger key `r5_N.<T>.hyp.H14b`).
- P2 (set C, C2RCC, all 211 scenes): H14b on set C (`r5_C.<T>.hyp.H14b`).
- P3 (attribution, upgraded from exploratory E1 to confirmatory): interval score B2(f*) - B2(f0) < 0 on set N (P3N)
  and on set C (P3C), computed with the frozen `load`, `assemble`, `Boot`, `diff` exactly as
  scripts/relaunch/expl_e1_attribution.py (same Boot seed).
- Targets: Chla (primary target), TSS (second target); each hypothesis is tested for both: 8 primary tests.
- Decision rule (as R4A2): supported when the 95 % CI upper bound < 0. A method with infinite share > 0.5 fails.
- Multiplicity (decided now): each of the 8 tests is reported with its own unadjusted 95 % CI and verdict, as in R4A2
  (targets and data sets are separate claims; the text states each claim separately and never says "replicated in
  all" unless all relevant tests pass). The family size (8) is stated in the paper; Holm-adjusted one-sided bootstrap
  p-values over the 8 are reported beside them as a sensitivity column, without changing the verdicts.
- Wording rules fixed now: "replicated on new scenes" for a target only if P1 and P3N pass for it; "holds for a second
  processor" only if P2 and P3C pass for it; otherwise the direction, estimate and CI are reported as not replicated.

## 3. Minimum sample size and data cut-off
- A set and target enters the primary test only if it has at least 20 labelled water bodies with at least one
  loose-valid pair (needed for 5 folds with at least 4 WB each). Below 20, that set and target is descriptive only.
- Analysis starts once every scene of the set has been attempted (each failed download or processing retried at most
  3 times). Scenes and pairs are excluded only by rule (no product, download or processor failure, no valid pixel,
  protocol), with counts reported. No interim look at any outcome; one analysis run per set.
- If the network or SNAP fails permanently, the analysis runs on the attempted scenes only after the lead records,
  before running, that extraction has stopped and why; the minimum-size rule then applies.

## 4. C2RCC processing and exclusions (fixed now)
- SNAP `gpt` graph per scene: Read L1C -> Resample (reference band B2, 10 m, to match ACOLITE s2_target_res 10 and its
  3x3 geometry; R5_PLAN said 20 m; 10 m is used for identical pixel geometry) -> Subset (the site box of run_scene.py)
  -> c2rcc.msi with default parameters (net set C2RCC-Nets; salinity 35 PSU, temperature 15 C, ozone 330 DU, pressure
  1000 hPa, elevation 0 m, no ECMWF auxiliary data, default validPixelExpression) -> output Rrs (outputAsRrs = true;
  if only rhow is written, Rrs = rhow / pi). Heap -Xmx4G, -q 4. Defaults are recorded from the installed version.
- Valid pixel: inside the default validPixelExpression, none of the c2rcc_flags Rtosa_OOS, Rhow_OOR, Cloud_risk set,
  and Rrs B1-B6 finite and > 0. If a named flag is absent in the installed SNAP version, the closest documented flag is
  used and recorded in R5_QA.md before any outcome. 3x3 window centred on the pixel nearest to the GLORIA location (as
  run_scene.py), median of valid pixels; n_valid = valid count of 9; lag_h from the pair table; cv_B3 as for ACOLITE.
- Bands used: B1-B6 (443-740 nm). Pairs with a non-positive band are dropped by the frozen rule.
- QA before the bulk run (R5_QA.md): on 2 of the 78 scenes, C2RCC against ACOLITE Rrs on the same pixels (per-band
  median ratio and Spearman); no in situ value and no label used; no interval computed.

## 5. Secondary analyses (reported whatever they show; not part of the primary verdicts)
1. Pooled set P (78 + N, ACOLITE): H14b and B2(f*) - B2(f0). Not new data for the 78; labelled secondary.
2. TRC against B2 at the same base (H14) and TRC coverage (H13) on sets N and C (expected to fail again; reported).
3. Coverage of B2(f0), B2(f*), TRC(f*) on N and C (water-body-weighted; finite-interval coverage beside it).
4. All other hypothesis rows the frozen analyze.py writes (H11, H12, H15 without MDN, H16, H19) for N and C: descriptive.
5. Strict protocol on sets N and C: descriptive (same frozen rule; if fewer than 20 WB, counts only).
6. Cross-processor augmentation: base trained with ACOLITE residuals (f_aug10 from the set P pool), evaluated with B2 on
   C2RCC test inputs, against B2(f0) on the same samples. Run only if it can be done with a wrapper that does not touch
   frozen files and is hashed before running; otherwise reported as not run.
7. Set C restricted to the set N scenes (new samples on a new processor): P2 and P3 contrasts, descriptive.
8. Trivial baselines (rule 2.2): constant, B0 climatology, B1 constant width; satellite MAE of f0, f*, constant.

## 6. Power note (expected 95 % CI half-width, not used to change anything)
R4A2 loose H14b half-widths: Chla 0.652 (63 WB), TSS 0.659 (78 WB). Scaled by sqrt(n_old / n_new) with n_new the
labelled WB count before screening (an optimistic bound): set N Chla 0.96 (29 WB), TSS 0.93 (39 WB); set C Chla 0.61
(73 WB), TSS 0.59 (98 WB). With the R4A2 effect sizes (Chla -0.62, TSS -0.85) set N is underpowered (an upper bound
below 0 needs an effect larger than about -0.96 / -0.93); set C has adequate power if the effect transfers. The plan
is not changed for this reason; a failed P1 with a negative estimate is reported as underpowered and not replicated.

## 7. Order and deviations
Freeze this file (SHA in progress.md) -> SNAP install and QA (R5_QA.md) -> pipeline extension and bulk extraction ->
hash the R5 wrapper code -> one analysis run per set -> ledger (`r5.*` keys) -> R5_RESULTS.md (decision first). A bug
fix after the freeze is allowed only if found without reading R5 outcomes; each is a numbered deviation with the diff.
No re-specification, re-run or tuning after R5 outcomes are seen; negative results stay in the paper.
