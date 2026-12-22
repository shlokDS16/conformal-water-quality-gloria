# E4 addendum (EXPLORATORY, post hoc; requested by G3_REVIEW s.9 M3, s.10 S6, S7, S10)

Written 2026-12-22 05:50 IST, before any E4 computation. Grids and reading rules below are fixed and are not changed after any result is seen.
Setting: ACOLITE input, loose protocol, random water-body folds, R = 10 (reps 0-9), 5 folds, Chla and TSS; same folds, seeds, `build_task` and `Base` as the E2 wrapper (`scripts/relaunch/expl_e23.py`, `seed = 1000*rep + 10*fold + TID`). `src/relaunch/r4a2/` is not edited.

## References
- f0 = LightGBM on T; trc = f_aug10 (E2 wrapper variant "trc", NAUG = 10); f* = the frozen label-free selected base of the confirmatory run for the same (rep, fold) (column `fstar` of its test table; always f0 or f_aug10 in the 6-band group). The primary "B2(f*)" below is read from the confirmatory pickles (`results/relaunch_r4a2/acolite/reps/loose_random`, reps 0-9); "B2(trc)" is the E2-wrapper trc variant (which equals f_aug10 exactly, per the E2 check).
- Reproduction check before anything else: the wrapper's f0 and trc B2 rows must equal the E2 pickles (max abs diff 0, cov, w, isc) and the confirmatory f0 and f_aug10 B2 rows. Stop if not.

## E4a (input-side correction, zero extra refits beyond f0 and trc)
- r_bar (per fold) = band-wise median over the pool P pairs of that fold only of ln(x_sat) - ln(x_ins), 6 bands (P as built by `build_task`; test scenes and test water bodies excluded).
- x_sat_corr = x_sat * exp(-r_bar) on the test pairs. B2 and B1 calibrated as usual on in situ C (q fixed from C; sigma(x) of the model); intervals applied to f(x_sat_corr).
- Variants: `e4a_f0` (f0 on x_sat_corr), `e4a_fstar` (the fold's f*, f0 or f_aug10, on x_sat_corr).
- Contrasts (interval score, paired, same bootstrap as E2): e4a_f0 B2 minus f* B2 (primary), minus trc B2, minus f0 B2; e4a_fstar B2 minus f* B2. Also B1, coverage (cov_wb) and width.

## E4b (centred-residual augmentation)
- As the E2 trc variant (TransportQ(K=10) fitted on P, `neighbours` with own-water-body exclusion, `rA = default_rng(seed + 13)`, NAUG = 10), but the residual table is centred: R_c = R - r_bar (same r_bar as E4a). Refit; B2 and B1 on in situ C as usual.
- Contrasts: e4b B2 minus trc B2 (primary), minus f* B2, minus f0 B2.

## Reading rule (fixed now)
- E4a: if the 95 % CI of [e4a_f0 B2 - B2(f*)] interval score includes 0 or lies below 0 (lower limit <= 0), the "train, not calibrate" framing must say that the offset alone explains the gain. If the lower limit is > 0, the offset alone does not explain it. Applied per target; stated per target.
- E4b: if [e4b B2 - trc B2] has a CI above 0 (lower limit > 0), the offset learned in training matters. Otherwise the spread matters.

## SATREF (exploratory reference, G3 S6)
- Labels of pool pairs exist (`y` of `build_task` P, the GLORIA in situ label of the pair's record) but the frozen design never uses them. Leak-free version used here: LightGBM (frozen tuned 6-band params, same `Base` incl. sigma model) trained on satellite spectra (`P["sat"]`) with labels of the pool pairs whose water body is in the fold's T water bodies; B1 and B2 calibrated on the labelled pool pairs whose water body is in the fold's C water bodies (one pair per water body, `group_subsample`, seed + 7). Test water bodies are in F, which are excluded from P; test scenes are excluded from P. No pair of a water body outside T and C is used. The labels used belong to water bodies whose in situ labels are already used by the frozen pipeline, so the role separation (T train, C calibrate, F test) is kept.
- Limitation to report: the training set is the pairs of the training water bodies only (typically 100-200 pairs), far smaller than T, so the reference measures "the practice with the labelled match-ups that this dataset offers", not a large-sample satellite model. Tasks with fewer than 20 training pairs or fewer than 5 training or 5 calibration water bodies are skipped and counted.

## INDEX (G3 S7)
- Bands: `BANDS6 = B1..B6`, Sentinel-2 B1 443, B2 490, B3 560, B4 665, B5 705, B6 740 nm (to be confirmed against `lgbm_matrix`/config in the report). NDCI = (B5 - B4)/(B5 + B4).
- Chla: log10 Chla = a + b NDCI. TSS: log10 TSS = a + b log10(B4). Each fitted by OLS on the fold's T (in situ spectra), per task.
- Intervals: B1 = constant width q1 from |y - f| on C; B2 = |y - f|/sigma(x) with sigma from the same 3-fold by-water-body out-of-fold LightGBM machinery as `Base` (one feature, the index), q2 from C. Evaluated on satellite test input (and MAE on in situ input of the same test pairs). Reported with coverage, interval score, MAE; contrasts against f0 and trc B2.

## OVERLAP (G3 S10)
- Count AquaCorr clusters (test table of `build_test`, DBSCAN 5 km, both targets) with a GLORIA pool pair site within 5 km (haversine on GLORIA latitude/longitude of the `ctx.pairs` records; cross-checked with `figdata/site_coords.csv` centroids).
- If the count is above 0: rerun the AquaCorr replicate (3-band, 20 reps as frozen, f3 and f3_aug10 with TRC on a pool without the pairs of the water bodies that have a pair site within 5 km of any test cluster) with a wrapper that substitutes the context; report H14 (TRC(f*) minus B2(f*), interval score) next to the frozen H14 recomputed from the frozen pickles. If 0, report 0.
