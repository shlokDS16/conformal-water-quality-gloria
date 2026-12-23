# R5 results: preregistered replication on new scenes and a second atmospheric-correction processor

Written 2026-12-23 by the R5 lead, after the single analysis run per set. Every number is copied from
`results/relaunch_r4a2/r5_analysis/r5_results_table.md`, which `scripts/r5/r5_table.py` generates from the ledger
`results/relaunch_r4a2/ledger_core.csv` (r5.* and r5_<set>.* keys; ledger_r5.csv holds the same rows). PREREG_R5.md
(SHA fca7baea...c7df) and addendum A1 (88034c6e...b48eb68d) were not edited; nothing was re-specified, re-run or tuned
after outcomes were seen.

## Decision
1. **Chla (primary target): not replicated on new scenes; holds for a second processor.**
   - P1 on set N fails: TRC(f*) - B2(f0) = -0.371 [-1.143, 0.058], 22 water bodies (WB).
   - P3N also fails: B2(f*) - B2(f0) = -0.334 [-1.056, 0.082].
   - The direction matches R4A2 (-0.622 [-1.358, -0.054]). Set N is the case the power note flagged as underpowered,
     so the wording is "not replicated, same direction".
   - Power is not the whole story: the observed CI half-width (about 0.60) is narrower than the expected 0.96, while
     the estimate (-0.371 against -0.622) and the atmospheric-correction penalty of f0 (H11 0.005) are smaller.
   - P2 on set C passes: -2.503 [-4.173, -0.866], 61 WB. P3C passes: -2.496 [-4.156, -0.880].
   - Both survive Holm over the family of 8 (Holm p 0.0040).
2. **TSS (second target): replicated on new scenes; does not hold for a second processor.**
   - P1 passes: -0.753 [-1.644, -0.134], 24 WB. P3N passes: -0.745 [-1.627, -0.139].
   - Holm p is 0.0570 for both, so neither survives the Holm sensitivity column at 0.05.
   - P2 fails: -0.309 [-0.736, 0.193], 77 WB. P3C fails: -0.337 [-0.738, 0.011].
   - The power note expected adequate power for set C (half-width 0.59; observed about 0.46), so this is an
     informative non-transfer, not a power failure.
3. **Where the gain comes from (all three sets): the training side; no calibration-side difference was detected.**
   - H14 (TRC against B2 at the same base) is not supported anywhere: its CI contains 0 in every set and target, with
     point estimates from -0.037 to 0.028, as in R4A2. No equivalence test was run; the C Chla H14 CI is wide
     ([-0.310, 0.307]).
   - H14b = H14 + P3 identically, so P3 is close to H14b wherever H14 is near 0; this restates H14 and is not
     separate evidence.
   - P1 and P3N (and P2 and P3C) share B2(f0) and nearly the same estimate, so the 4 passing tests are 2 independent
     target-set successes (N TSS, C Chla).
   - TRC coverage (H13) fails on its lower bound in every set; point coverage lies inside 0.85-0.95 in 5 of 6
     set-target cells (C Chla 0.801 is below).
4. **Pooled set P (secondary, not new data for the 78 scenes): both targets supported.**
   - Chla H14b -0.509 [-1.084, -0.159]. TSS H14b -0.898 [-1.551, -0.412].
5. **Allowed wording for the paper (PREREG_R5 s.2 rules):**
   - "replicated on new scenes" for TSS only.
   - "holds for a second processor" for Chla only.
   - Never "replicated in all".
   - Every other test is stated with its estimate, CI and "not replicated".

## Primary tests (loose protocol, interval score in log10 units, 95 % percentile CI, B = 2000)
| test | target | est [95 % CI] | p one-sided | Holm p (8) | WB | verdict |
|---|---|---|---|---|---|---|
| P1 (set N, TRC(f*) - B2(f0)) | Chla | -0.371 [-1.143, 0.058] | 0.0470 | 0.1409 | 22 | not supported |
| P1 | TSS | -0.753 [-1.644, -0.134] | 0.0095 | 0.0570 | 24 | supported |
| P3N (set N, B2(f*) - B2(f0)) | Chla | -0.334 [-1.056, 0.082] | 0.0630 | 0.1409 | 22 | not supported |
| P3N | TSS | -0.745 [-1.627, -0.139] | 0.0095 | 0.0570 | 24 | supported |
| P2 (set C, TRC(f*) - B2(f0)) | Chla | -2.503 [-4.173, -0.866] | 0.0005 | 0.0040 | 61 | supported |
| P2 | TSS | -0.309 [-0.736, 0.193] | 0.1149 | 0.1409 | 77 | not supported |
| P3C (set C, B2(f*) - B2(f0)) | Chla | -2.496 [-4.156, -0.880] | 0.0005 | 0.0040 | 61 | supported |
| P3C | TSS | -0.337 [-0.738, 0.011] | 0.0300 | 0.1199 | 77 | not supported |

- The infinite-interval share of the first method is 0.0 in all eight tests.
- Family size is 8: all eight tests met the 20-WB minimum (A1 item 7).
- Reproduction check: the H14 and H14b values recomputed by contrasts_r5.py equal the frozen hypotheses files for
  sets N, C and P (12 of 12 match; ledger r5.repro.*).

## Data and counts (counts.csv; ledger r5.counts.*)
- **New scenes, mostly old water bodies.**
  - Prereg s.0.2: set N has 450 new GLORIA samples at 49 WB, of which 42 also occur in the 78 R4A2 scenes.
  - After the positivity rule the 78 scenes alone give 60 Chla and 76 TSS WB (R5_ANALYSIS_BUILD counts test); set P
    gives 60 and 78, so set N adds no new Chla WB and 2 new TSS WB.
  - The manuscript's 63 Chla / 78 TSS WB are counted before the positivity rule (results.tex); R5 counts are after it.
- **Set N (new ACOLITE scenes).**
  - Pass 3: 133 scenes attempted and done; 1 product not found.
  - Labelled WB with a loose-valid pair: Chla 22, TSS 24. Strict: 17 and 19, below 20, so counts only.
- **Set C (C2RCC on all 211 scenes).**
  - Loose: Chla 61, TSS 77. Strict: 34 and 45.
  - P2 includes the samples of the 78 R4A2 scenes: new processor inputs, old labels (A1 item 4).
- **Set P (78 + N, ACOLITE).**
  - Loose: Chla 60, TSS 78. Strict: 38 and 50.
- Pipeline:
  - All 211 scenes were done, 0 failed.
  - Deviations R5-D1 to R5-D4 were all implementation issues found before any outcome was read; see progress.md.

## Secondary analyses (PREREG_R5 s.5; reported whatever they show)
- **S2, TRC against B2 at the same base (H14) and TRC coverage (H13).**
  - Both fail in every set, as expected.
  - H14 point estimates: N -0.037 / -0.008; C -0.006 / 0.028; P -0.030 / 0.014 (Chla / TSS); every CI contains 0.
  - TRC(f*) water-body-weighted coverage: N 0.864 / 0.930; C 0.801 / 0.885; P 0.878 / 0.921.
  - H13 lower bounds are all below 0.85.
- **S3, coverage of standard practice B2(f0), water-body-weighted.**
  - N 0.818 / 0.764; C 0.581 / 0.832; P 0.825 / 0.751.
  - The point estimates are below the 0.90 target on every set (not tested).
  - The worst case is C2RCC Chla at 0.581: there, B2(f0) interval score 5.226 falls to 2.729 with B2(f*).
- **S4, other frozen rows.**
  - H11 (atmospheric-correction penalty of B2(f0) > 0): supported for N TSS, C Chla and P TSS; not supported for N Chla,
    C TSS and P Chla. All rows are in the ledger (r5_<set>.<T>.hyp.*).
- **S5, strict protocol (descriptive).**
  - C Chla -2.652 [-4.638, -0.478]; C TSS -0.221 [-0.658, 0.260].
  - P Chla -0.425 [-1.151, 0.047]; P TSS -0.759 [-1.589, -0.219].
  - Set N: counts only (below 20 WB).
- **S6, cross-processor augmentation (ACOLITE residuals, f_aug10 from the set P pool, B2 on C2RCC inputs).**
  - See the S6 addendum at the end of this file (filled once xproc_r5.py finishes; ledger r5.xproc.*).
- **S7, set C restricted to the set N scenes (new samples on a new processor; descriptive).**
  - Chla: 56 scenes, 19 WB, which is below the 20-WB minimum, so descriptive only.
    - H14b -3.381 [-5.854, -0.631]; P3 -3.364 [-5.835, -0.679].
  - TSS: 64 scenes, 20 WB.
    - H14b -0.343 [-0.936, 0.198]; P3 -0.374 [-0.955, 0.016].
  - H14 contains 0 for both targets.
- **S8, trivial baselines (rule 2.2).**
  - Constant-width interval B1(f0) interval score:
    - N 2.277 / 2.382; C 5.676 / 1.975; P 2.404 / 2.350.
    - For TSS, B1(f0) beats standard practice B2(f0) on all three sets (N 2.382 vs 2.504; C 1.975 vs 2.270;
      P 2.350 vs 2.633).
    - It does not beat B2(f*) or TRC(f*) on any set.
  - Satellite mean absolute error (log10) of f0 / f_aug10 / constant:
    - N Chla 0.352 / 0.327 / 0.635; N TSS 0.397 / 0.291 / 0.408.
    - C Chla 0.603 / 0.467 / 0.586; C TSS 0.372 / 0.356 / 0.465.
    - P Chla 0.359 / 0.301 / 0.596; P TSS 0.435 / 0.308 / 0.471.
  - **On C2RCC inputs, the clean in situ model f0 is worse than a constant for Chla (0.603 against 0.586).**
    f_aug10 beats the constant on every set and target.
- **Selection share.** The label-free rule chose f_aug10 in 0.78 to 1.00 of fits; the lowest share is C TSS.

## Reading for the paper (checked by gate G4, research/relaunch/G4_DECISION.md; corrections applied)
- **What R5 confirms in a preregistered test.**
  - Training on match-up residuals lowers the interval score of standard split conformal intervals; no difference
    between TRC and split conformal calibration was detected.
  - The effect is replicated on new scenes for TSS, and holds for a second processor for Chla.
  - The large C2RCC Chla gain partly rescues a base (f0) that is worse than a constant there, so its size is not
    comparable with R4A2.
- **What R5 does not confirm.**
  - Chla on the 22 set N water bodies: the CI reaches 0.058; same direction, smaller estimate and smaller AC penalty.
  - TSS under C2RCC: the CI reaches 0.193 for P2 and 0.011 for P3C, with adequate power.
- **The headline claim must be target- and processor-specific.**
  - Of the 8 primary tests, 4 pass the preregistered rule (2 independent target-set successes) and 2 pass Holm.
  - "New scenes" are new samples of mostly the same water bodies.

## S6 addendum (xproc_r5.py finished 17:45 IST; ledger r5.xproc.*)
- Test inputs: C2RCC pairs (set C). Training residual pool: ACOLITE pairs of set P (cross-processor). 20 repetitions.
- f_aug10 B2 - f0 B2, interval score: Chla 0.331 [-0.541, 1.420]; TSS -0.019 [-0.332, 0.244]. No gain detected for
  either target; the Chla point estimate is positive (worse).
- f* B2 - f0 B2: Chla 0.354 [-0.456, 1.420]; TSS -0.019 [-0.332, 0.244].
- Beside the processor-matched result on the same test inputs (P3C: Chla -2.496 [-4.156, -0.880]; TSS
  -0.337 [-0.738, 0.011]), this indicates that the residual pool must come from the processor that produced the test
  inputs. Descriptive (secondary); no test of the difference between the two pools was run.
- The extra rows TRC(f*) - B2(f*) (Chla -0.221 [-1.193, 0.395]; TSS 0.001 [-0.110, 0.163]) are descriptive.
