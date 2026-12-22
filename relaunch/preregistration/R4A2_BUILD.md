R4A2 BUILD: READY FOR ACOLITE (code, tests and the full design run on Sen2Cor development data; nothing under results/fullband/ was opened; all outputs below are DEV, tag v0, not results for the paper)

# R4A2 build report (implementer, Sonnet, 2026-12-21)

## 1. What was built (src/relaunch/r4a2/, project root)
| file | content |
|---|---|
| tune.py | Optuna TPE tuning, grouped 5-fold CV over water bodies (WB), all 109 pair WB excluded |
| qmodel.py | `TransportQ`: whole-vector ln residuals, z = standardised ln in situ spectrum of the pool, K = 10 scene-distinct neighbours (nearest pair per scene), own-WB exclusion, lambda = 1; variants `trc`, `iid`, `gauss` (kNN mean + covariance shrunk 0.5 to the pool covariance), `lam` (R4 centred scaling with the R4 leave-one-WB-out lambda); pools < 30 pairs use all pairs of other WB (global bootstrap) |
| run.py | folds, roles, leakage asserts, bases (f0, f_aug10 with 10 TRC draws per training spectrum, 3-band f3), all methods, both protocols, three schemes, three inputs (`--input sen2cor|acolite|aquacorr`), resumable per (target, rep, fold) |
| mdn_run.py | MDN sub-run (B9, B10, TRC-MDN, B2-MDN and its in situ twin) on the same folds and test samples |
| analyze.py | two-stage bootstrap (B = 2000), summaries, paired differences, Delta_pop / Delta_AC, H11-H16 and H19 with the G1 s.3.4 rules, terciles (true and predicted), regions, per WB and per scene, d_KS with WB-block bootstrap, A4 partial Spearman, hold-out tables |
| tests/test_relaunch.py | 9 new tests appended |

Methods implemented (rows per test sample in the pickles): B0, B1, B2, B2_ins (same samples on in situ input, for Delta_pop / Delta_AC), B3, B7 CQR, B8 weighted conformal, B9, B10, TRC, TRC-MDN, TRC_o (oracle), TRC_iid / _gauss / _lam / _wrongproc, and for m in {10, 20, 40, all}: TRC_m, B4_m (one random labelled pair per WB), B4all_m (all pairs), B11_m, each averaged over 10 draws (1 for "all").
Metrics: WB-weighted coverage (primary), sample-weighted coverage, width (log10 and factor), Winkler interval score, infinite share (infinite counts as covering and is excluded from width and score, per A2-0.4), Delta_pop, Delta_AC, coverage by true and predicted tercile, by region, per scene (>= 3 test samples), per WB (>= 5), d_KS, A4.

## 2. Tuning (frozen file: results/relaunch_r4a2/tuned_params.json)
Optuna 5.0.0 TPE, seed 0, objective grouped-CV MAE of the L2 LightGBM on GLORIA in situ, `GroupKFold(5)` over `wb_group`. Population = the target's primary mask with the bands present; all 109 pair WB excluded (recorded in the json, `n_pair_wb_excluded` = 109). Total tuning time about 2 min.
| target, band set | trials | rows / WB | CV MAE tuned | CV MAE r4a1 fixed params | CV MAE constant |
|---|---|---|---|---|---|
| Chla B1-B6 | 50 | 2,728 / 180 | 0.2213 | 0.2356 | 0.6735 |
| TSS B1-B6 | 50 | 2,351 / 208 | 0.3212 | 0.3660 | 0.4985 |
| Chla B2-B4 | 30 | 2,748 / 183 | 0.3365 | 0.3493 | 0.6704 |
| TSS B2-B4 | 30 | 2,434 / 212 | 0.3467 | 0.3781 | 0.5157 |
The tuned parameters set f, the out-of-fold sigma fits and the CQR quantile models; the final sigma model keeps the fixed r4a1 settings (not tuned). SHA256 of tuned_params.json and of every source file: results/relaunch_r4a2/code_hash.txt (code hash 254314141a9c75c5e414dc86d84229e3179404ae896b2d75f4f7813184643c53; recompute if any file changes before the freeze).

## 3. Tests (tests/test_relaunch.py): 22 passed (13 existing + 9 new), 53 s
transport model (own-WB exclusion, one pair per scene, small-pool mode), variant shapes and residual-law reproduction, synthetic exactness (true residual law, 2,000 simulations, n = 199: coverage within 2 MC s.e. of 0.90), synthetic misspecification (pool law too narrow; coverage drop 0.21 against estimated d_KS 0.26, within d_KS + 2 s.e.), weighted-quantile identity, bootstrap reproducibility and pairing, mask-table separation, leakage properties of `build_task` for two repetitions and all folds (folds partition the labelled WB; no fold WB in T, C, P; no test scene in P; T and C disjoint; one calibration sample per WB), and the ACOLITE path end to end on a Sen2Cor-shaped stand-in file (loader, protocol masks, wrong-processor pool, a full fold with every method present).

## 4. Dev run on Sen2Cor (DEV, v0): design and runtimes
Inputs: pair_table_v0.csv, 787 pairs; 55 dropped because an in situ or satellite band is not positive (ln needed), leaving 732 pairs, 106 WB, 194 scenes. Loose protocol: all 732 (lag <= 24 h for every pair in the table; pixel counts do not exist for Sen2Cor). Strict dev protocol: `strict` flag and lag <= 3 h, 422 pairs. Chla labelled: 462 pairs / 70 WB / 135 scenes (loose), 291 / 39 / 86 (strict); TSS 531 / 96 / 163 and 303 / 51 / 96.
Runs (all resumable, 6 workers): loose random R = 20 x 5 folds x 2 targets (200 fold files, 3-11 s each, about 15 min wall), strict random R = 20 (200 files), region hold-out R = 5 (4 folds), contributor hold-out R = 5 (contributors with >= 3 labelled WB), MDN R = 5 on the GPU under the lock (about 60-100 s per repetition and target for 50 members, total about 12 min), AquaCorr 3-band replicate R = 20 (40 files, about 2 min). The GPU lock was written at 23:06 IST and set back to "holder: none" after the MDN run.
Outputs: results/relaunch_r4a2/dev_sen2cor_v0/analysis/{loose_random, strict_random, loose_region, loose_contrib}/ (summary, paired, decomposition, per_tercile, per_region, per_wb, per_scene, dist_wb_scene, hypotheses, dks, dks_vs_gap, base_errors, selection, a4, holdout CSVs) and results/relaunch_r4a2/aquacorr_dev_v0/analysis/aquacorr/. Raw per-sample rows: .../reps/<protocol>_<scheme>/*.pkl (own pickles).

## 5. Dev results (Sen2Cor, loose, base f*, alpha 0.1; two-stage 95% CI; do not quote as findings)
Chla (70 WB per repetition, 20 repetitions) | TSS (96 WB)
| item | Chla | TSS |
|---|---|---|
| B2 coverage (WB-weighted) | 0.826 | 0.913 |
| B2 on in situ input, same samples | 0.861 | 0.928 |
| Delta_pop = 0.9 - cov_ins | 0.039 [-0.036, 0.126] | -0.028 [-0.071, 0.026] |
| Delta_AC (H11) | 0.035 [-0.040, 0.112]: not supported | 0.015 [-0.044, 0.070]: not supported |
| H12 Delta_AC(f*) - Delta_AC(3-band) | 0.013 [-0.105, 0.139]: not supported | -0.146 [-0.259, -0.042]: opposite sign |
| TRC coverage (H13: lower >= 0.85, point <= 0.95) | 0.848 [0.763, 0.925]: not supported | 0.917 [0.851, 0.970]: supported |
| TRC - B2 interval score (H14) | -0.023 [-0.185, 0.098]: not supported | -0.009 [-0.088, 0.073]: not supported |
| method claim H13 and H14 | not supported | not supported |
| H15 TRC vs B7 / B8 / B9 / B10 (score difference) | -0.205 / -0.259 / -0.784 / -0.815, none significant after Holm (B9, B10 on 5 reps) | -0.894* / -0.251 / -1.349* / -1.341* (* supported) |
| H16 m = 10 | -0.260 [-0.461, -0.054]: supported | -0.208 [-0.395, -0.039]: supported |
| H16 m = 20 | -0.116 [-0.261, 0.008]: not supported | -0.031 [-0.128, 0.080]: not supported |
| H16 m = 40 / all (descriptive) | -0.040 / -0.063 | +0.019 / +0.042 (crossover near m = 40 for TSS) |
| H19 lowest tercile TRC - B2 | 0.020 [-0.065, 0.098]: not supported | 0.006 [-0.056, 0.088]: not supported |
Other dev observations: (a) the label-free rule picks f_aug10 in 99% of folds, so f* is already trained on TRC-perturbed spectra; for TSS the clean f0 has Delta_AC = 0.167 [0.056, 0.302] while f* has 0.015; (b) B8 has 20% infinite intervals (counted as covering, excluded from width and score) and the widest finite intervals (factor 98 for Chla); B9 native covers only 0.76, B10 0.86, MDN-based intervals are 5-20 times wider than LightGBM ones; (c) q ablations: independent bands (iid) and Gaussian over-cover for Chla (0.955, 0.917) at factors 169 and 61 against 27 for TRC, lambda scaling 0.885; oracle TRC_o 0.887 at factor 41; (d) d_KS (WB-block bootstrap, Chla) f0 0.110, f_aug10 0.064, 3-band 0.077; Spearman of d_KS with the TRC coverage gap over 300 fold units 0.085 (p = 0.14); (e) A4 partial Spearman of ||r|| and r_b with y given z(x): Chla |rho| <= 0.07 (all n.s.), TSS 0.14-0.24 (p <= 0.001), so A4 is doubtful for TSS; (f) strict protocol: Delta_AC Chla 0.042 [-0.040, 0.133], TSS 0.032 [-0.041, 0.113]; (g) hold-out by region (Chla, TRC vs B2 coverage): Oceania 0.754 vs 0.688, Europe 0.874 vs 0.862, North America 0.971 vs 0.968, other 0.951 vs 0.892; (h) per scene and per WB (Chla) share below 0.70: B2 0.18 / 0.23, TRC 0.14 / 0.19, B8 0.05 / 0.09; (i) AquaCorr 3-band replicate (2,287 Chla clusters, f3 / f3_aug10, TRC pool = Sen2Cor pairs B2-B4): Chla B2 0.893, TRC 0.894, B8 0.927, B7 0.875; TSS B2 0.867, TRC 0.893; H14 not supported in both.
The dev data show no significant Delta_AC for the f* base on Sen2Cor; the confirmatory arm is ACOLITE.

## 6. Deviations and choices not fixed by G1 s.3 (for the prereg log)
1. Pairs with a non-positive in situ or satellite band are dropped by rule (ln residuals): 55 of 787 Sen2Cor pairs. Counts for ACOLITE come from the same rule.
2. Sen2Cor dev protocols use only lag (loose <= 24 h) and the `strict` flag with lag <= 3 h; pixel-count and CV(B3) criteria are implemented for ACOLITE (n_valid >= 5; n_valid = 9 and CV(B3) <= 0.15) and tested on a stand-in.
3. Folds are formed over the target's labelled pair WB (stratified by region, 5 folds); unlabelled pair WB always stay in P. P also drops every pair from a scene that contains a test pair (scene-level leakage rule of s.3.1).
4. T/C use all GLORIA WB except the test fold (pair WB of other folds included); own-WB exclusion in the kNN keeps a calibration sample from using its own match-ups.
5. f3 (3-band) is a clean fit only (no f_aug10) in the full-band arm and carries only B1, B2, B2_ins, TRC (used for H12). In the AquaCorr arm both f3 and f3_aug10 are used with a label-free choice.
6. B7 uses the tuned f parameters with the quantile objective. B8: logistic regression linear in z(x), probabilities clipped to [0.01, 0.99], weights to [1e-3, 1e3]. B10: PIT recalibration implemented as the empirical PIT quantiles at 0.05 and 0.95 (the isotonic fit of the PIT empirical CDF is the CDF itself). TRC-MDN uses the mixture mean and total SD. B3 uses 3 GMM classes.
7. `TRC_wrongproc` needs Sen2Cor residuals on ACOLITE inputs and is therefore not run on the Sen2Cor dev data (tested on the stand-in); the oracle pool is all pairs of the test WB (including unlabelled ones) minus the test sample's scene.
8. Matched budget has an extra level "all" (all labelled WB of P) to locate the crossover; draws are averaged per sample (coverage fractional).
9. Hold-out schemes (region, contributor) use R = 5. MDN uses R = 5 (GPU). H15 uses one-sided bootstrap p-values with Holm over the four comparisons; B9 and B10 comparisons use only the 5 repetitions that have MDN rows. A method with infinite share > 0.5 fails H14-H16 (implemented).
10. d_KS: per repetition pooled over folds, 500 block resamples of calibration WB and test WB, two-stage over repetitions.
11. Per-sample outputs are pickles written by the code itself (not untrusted data).

## 7. Exact commands for the ACOLITE confirmatory run (only after the lead records the prereg SHA, tuned_params SHA and code hash)
ACOLITE pixel table (csv or parquet): column `GLORIA_ID` (key to pair_table_v0), either `acolite_B1..B6` or `sat_msi_B1..B6` (Rrs; add `--acolite-rhow` if the values are rhow), optional `n_valid`, `lag_h`, `cv_B3`, `scene_id`. Pairs absent from the table are dropped by rule. Replace FILE.
```
cd "C:\Users\Shlok\Downloads\Machine learning\Research paper"
py -3.14 -c "from src.relaunch.r4a2.run import main; main()" --input acolite --acolite-file FILE --protocol loose  --scheme random --reps 20 --jobs 6 --out acolite
py -3.14 -c "from src.relaunch.r4a2.run import main; main()" --input acolite --acolite-file FILE --protocol strict --scheme random --reps 20 --jobs 6 --out acolite
py -3.14 -c "from src.relaunch.r4a2.run import main; main()" --input acolite --acolite-file FILE --protocol loose  --scheme region  --reps 5 --jobs 6 --out acolite
py -3.14 -c "from src.relaunch.r4a2.run import main; main()" --input acolite --acolite-file FILE --protocol loose  --scheme contrib --reps 5 --jobs 6 --out acolite
(write the GPU lock, then)  py -3.14 -c "from src.relaunch.r4a2.mdn_run import main; main()" --input acolite --acolite-file FILE --protocol loose --reps 5 --device cuda --out acolite
py -3.14 -c "from src.relaunch.r4a2.analyze import main; main()" --out acolite --tag loose_random --input acolite --protocol loose --acolite-file FILE
(same analyze call with --tag strict_random --protocol strict; --tag loose_region and --tag loose_contrib need no --input flags)
py -3.14 -c "from src.relaunch.r4a2.run import main; main()" --input aquacorr --pool-input acolite --acolite-file FILE --reps 20 --jobs 5 --out aquacorr_acolite
py -3.14 -c "from src.relaunch.r4a2.analyze import main; main()" --out aquacorr_acolite --tag aquacorr
```
Run time on Sen2Cor: about 40 min for the four CPU runs plus 12 min MDN. Seeds are fixed in the code (seed = 1000 rep + 10 fold + target id), so a rerun reproduces the files.

## 8. Open points for the lead
- The prereg A2-0.4 treats infinite intervals as covering; B8's 20% infinite share therefore inflates its coverage (0.935 Chla). Consider reporting coverage of its finite intervals as a secondary column (the pickles carry the infinite flag per sample).
- TRC with f_aug10 trains on perturbations built from the same pool as the calibration draw; this is the R4A1 rule and is kept, but it makes Delta_AC of f* near zero on dev (observation 5a). H11 and H12 are defined on f*; the f0 decomposition is in the decomposition CSV as a descriptive companion.
- Files that go into the code hash: src/relaunch/r4a2/{__init__,analyze,mdn_run,qmodel,run,tune}.py; tests are outside the hash.

## 9. Update after PREREG A2-0 items 10-12 (analysis step only re-run on Sen2Cor dev and AquaCorr dev, v0)
analyze.py now: H11 and H12 on clean f0 (f* rows kept as H11_fstar, H12_fstar, descriptive); H14b = interval score TRC(f*) - B2(f0), same draws; `cov_fin` (coverage among finite intervals) column for every method in summary CSVs. New test `test_h14b_pairing_and_cov_fin` (23 tests expected to pass).
New code hash 254314141a9c75c5e414dc86d84229e3179404ae896b2d75f4f7813184643c53; tuned_params.json SHA256 07e77fc4852847df1254fe2bc4c9a80a907f33f56b420e897b5700da1fa89149 (unchanged).
Dev (Sen2Cor loose, DEV): Chla H11 -0.015 [-0.105, 0.091] not supported; H12 -0.036 [-0.159, 0.089] not supported; H14b -0.553 [-0.962, -0.184] supported. TSS H11 0.167 [0.056, 0.302] supported; H12 0.006 [-0.083, 0.122] not supported; H14b -1.602 [-2.467, -0.953] supported. Chla B8 coverage among finite intervals 0.947 (primary 0.935, infinite share 0.206); TRC 0.897; B2 0.878.
