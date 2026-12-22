# PREREG_R4_A2: confirmatory test of transported-residual conformal (TRC) on unseen ACOLITE full-band Sentinel-2 inputs

Status: DRAFT until its SHA256 is recorded in progress.md ("PREREG_R4_A2 frozen"). Written by the lead (Opus) on
2026-12-21 from the G1 decision (research/relaunch/G1_DECISION.md, ml-expert Opus, deciding for the owner under
project CLAUDE.md s.8). Sections A2-1 to A2-8 below are copied verbatim from G1_DECISION.md s.1.3 and s.3; section
A2-0 states the lead's clarifications, which take precedence where they are more specific.

## A2-0. Lead clarifications (binding)
1. Roles per test fold F (pair water bodies, WB): training set T and in situ calibration set C use GLORIA in situ
   samples of all WB except the WB of F; C holds one random sample per WB (40 % of the non-F WB, T the other 60 %,
   split by WB). Match-up pool P = ACOLITE (or Sen2Cor, dev) pairs of pair-WB not in F; P never uses a constituent
   label. Test = labelled pairs of F that pass the protocol. Any WB or scene overlap between F and (T, C, P) fails
   the run. Tuning of LightGBM excluded all 109 pair WB (frozen in results/relaunch_r4a2/tuned_params.json; its
   SHA256 is recorded with this file's SHA).
2. Primary arm: ACOLITE DSF, loose protocol, target log10 Chla, primary base f* chosen label-free between f0 and
   f_aug10 by the R4A1 rule. Bands B1-B6 (443-740 nm). TSS: same rules, replicate. The 3-band f (B2-B4) is the
   comparator for H12.
3. Coverage endpoint: water-body-weighted coverage (mean over test WB of within-WB coverage); sample-weighted is
   secondary. Alpha = 0.1. CIs: two-stage bootstrap (A2-7), B = 2000, 95 % percentile.
4. Infinite intervals count as covering, are reported with their share, and are excluded from width and interval
   score; a method with infinite share > 0.5 in an arm is reported as "not finite" for H14-H16 (counts as failing).
5. Data cut-off for the ACOLITE confirmatory run (replaces G1 s.3.7, amended before any ACOLITE value was analysed,
   because the measured throughput of 4-6 min per scene (FULLBAND_BUILD.md) makes the 120-scene rule unreachable
   by 07:00): the confirmatory scene set is pass 1 plus pass 2 of results/fullband/scene_queue.csv (78 scenes; the
   greedy water-body cover for Chla, then TSS; fixed before extraction). The run starts when every scene of passes
   1-2 has been attempted and at least 40 labelled-Chla WB have valid pairs; below 40, no analysis, and the lead
   decides in a later session. Pass 3 (remaining scenes) is extracted afterwards for the data release and may be
   reported only as a descriptive extension, never in H11-H19. The 3.7 text below is superseded on this point.
   Scenes and pairs are excluded only by rule (download or ACOLITE failure, no valid water pixel, protocol), with
   counts reported. Queue order (greedy water-body cover) was fixed before any ACOLITE value was seen.
6. Known exposure before freezing (disclosed as deviation D0): the extraction agent's 2-scene unit check printed
   median per-band ratios of ACOLITE to in situ Rrs for the pairs of those two scenes, read by the lead; no
   coverage, residual distribution or label comparison of ACOLITE inputs was computed before the freeze. Sen2Cor
   inputs, all labels and the AquaCorr data are development data (seen in the pilot, R4 and R4A1).
7. Order: implement and debug on Sen2Cor (dev, tagged _v0) -> freeze this file's SHA, tuned_params.json SHA and
   the r4a2 code hash in progress.md -> switch input to ACOLITE -> one run. A bug fix after the freeze is allowed
   only if it is found by a test that does not read ACOLITE outcomes; each is a numbered deviation with the diff.
8. Multiplicity: the method claim requires H13 and H14 (intersection-union, no correction). H15 uses Holm over the
   four baselines B7, B8, B9, B10. Other hypotheses are secondary and reported with unadjusted intervals.
9. Everything is reported whatever it shows; negative results stay in the paper; no rule changes after outcomes.
10. Amendment after the Sen2Cor dev run, before any ACOLITE analysis (disclosed in the paper as informed by
    development data): the decomposition of H11 and H12 is defined on the clean in situ base model f0 (standard
    practice: trained and calibrated on in situ spectra), because the label-free rule selects f_aug10 in 99 % of dev
    folds and f_aug10 is already trained on TRC-perturbed spectra, so its Delta_AC measures the remedy, not the
    problem. H11: Delta_AC(B2, f0) > 0, CI lower bound > 0. H12: Delta_AC(full-band f0) - Delta_AC(3-band f0) > 0,
    CI lower bound > 0. The f* decomposition is reported beside it (descriptive). H13, H14, H15, H16, H19 keep f*.
11. Added secondary hypothesis (after dev, before ACOLITE): H14b, the full pipeline against standard practice:
    interval score TRC(f*) - B2(f0) < 0, CI upper bound < 0 (as R4A1 H7). Not part of the method claim.
12. Added secondary column (after dev): coverage among finite intervals for every method, beside the primary
    coverage that counts infinite intervals as covering (B8 had 20 % infinite intervals on dev).
13. Implementation facts fixed by the dev build (R4A2_BUILD.md s.6, items 1-11) are part of this protocol.

## A2-1. Method (verbatim from G1_DECISION.md s.1.3)
Data: in situ training set T (f, sigma), calibration set C = {(x_i, y_i, g_i)}, i = 1..n, one random sample per
water body g; match-up pool P = {(x_j^ins, x_j^sat, s_j, g_j)} (scene s, water body g), no constituent labels
used. Bands B = B1-B6 (443-740 nm); y = log10 Chla (TSS replicate).
1. r_j = ln x_j^sat - ln x_j^ins in R^B (whole vector: keeps band covariance and tails; no lambda, i.e. lambda = 1).
2. z(x) = (ln x - m_P) / s_P (mean, sd of ln x^ins over P). N_i = the K = 10 nearest j by ||z(x_i) - z(x_j^ins)||
   subject to g_j != g_i and at most one j per scene s (keep the nearest per scene).
3. J_i ~ Uniform(N_i), independent (seeded); x~_i = x_i * exp(r_{J_i}) (elementwise).
4. S_i = |y_i - f(x~_i)| / sigma(x~_i); q^ = S_(ceil((n+1)(1-a))) (infinite if index > n).
5. C(x^sat) = [f(x^sat) - q^ sigma(x^sat), f(x^sat) + q^ sigma(x^sat)] (log10; multiplicative in concentration).
f, sigma: LightGBM (sigma on out-of-fold absolute residuals, as r4a1 Base); f chosen label-free between f0
(clean) and f_aug10 (clean + 10 TRC draws per training spectrum, pool restricted to non-test WB) by the R4A1 rule
(median AE on TRC-perturbed calibration spectra).

Proposition 1. Let F~ be the CDF of S(X~, Y) under the transport law and F_sat that of S(X^sat, Y) on the test
population. If the n calibration units and the test unit are i.i.d. draws of water bodies and the draws J_i are
conditionally independent given the pool (A1), then, because q^ is independent of the test point,
  1 - a - d_KS(F~, F_sat) <= P(Y in C(X^sat)) <= 1 - a + 1/(n+1) + d_KS(F~, F_sat).
If r is independent of y given x and of the water body given x (A4), d_KS <= E_x TV(q^(.|x), p(.|x)); it is 0 when
the transport law equals the true residual law. The bound is the Barber et al. (2023) template with a fixed
threshold; we claim no new theory. d_KS is estimated on labelled match-ups (T5, two-sample KS with a WB-block
bootstrap). A4 is checked descriptively (partial Spearman of ||r|| and of r_b with y given z(x) on P).


## A2-2 to A2-8. Design (verbatim from G1_DECISION.md s.3)

### 3.1 Data and roles
- Test bed: GLORIA-S2 pairs with ACOLITE DSF full-band Rrs (rhow / pi) from results/fullband/ (B1-B6 used; B7, B8A
  stored for later). In situ input: GLORIA msi_B1-B6 of the same samples. Labels log10 Chla, log10 TSS.
- Development replicate: the same pairs with Sen2Cor L2A (pair_table_v0.csv, sat_msi_B1-B6, Rrs = rho/pi).
- Large-n replicate: AquaCorr Sentinel-2 (R4 rules, 2,287 Chla / 778 TSS clusters), 3-band f, TRC pool = our
  ACOLITE pairs restricted to B2-B4.
- Repeated grouped CV over the pair WBs: R = 20 repetitions x 5 folds (folds by WB, stratified by region). For a
  test fold F: T and C = all other GLORIA WBs split 60/40 (C one random sample per WB); P = pairs of pair-WBs not
  in F (labels not used); test = labelled pairs in F. Leakage asserts (no WB of F in T, C, P; no test scene in P)
  fail the run.

### 3.2 Methods (same f, sigma, folds; a = 0.1)
B0 climatology (5th-95th pct of training y); B1 constant width; B2 split conformal on in situ C; B3 Mondrian by
hard GMM class (descriptive); B7 CQR (LightGBM quantiles 0.05/0.95 on T, conformalised on C); B8 weighted
conformal, density ratio from a logistic classifier on z(x) of C vs unlabelled x^sat of P; B9 MDN native 90%
central interval (MDN-STREAM defaults, src/models/mdn.py); B10 MDN + isotonic PIT recalibration on C;
TRC (primary); TRC-MDN (TRC with the MDN mean and sd as f, sigma); oracle TRC_o (pool = pairs of F, excluding the
test sample's own scene); ablations q_iid, q_gauss, q_lam, q_wrongproc (Sen2Cor residuals on ACOLITE inputs).
Matched budget, m in {10, 20, 40} labelled WB drawn from P (10 draws each): TRC_m (residuals of those m WB only),
B4_m (split conformal on one random labelled pair per WB; valid, finite from m >= 9), B4_m^all (all their pairs,
practical), B11_m (B2 scaled by the ratio of satellite to in situ 0.9 score quantiles on the m WB). TRC_all uses
every pair in P, including pairs without the target label.

### 3.3 Metrics
Coverage (WB-weighted: mean over WB of within-WB coverage; sample-weighted secondary); width (log10 and factor);
interval score (Winkler, finite intervals) and infinite share; Delta_pop, Delta_AC (paired, same samples);
coverage by tercile (true and predicted), by region, per scene and per WB; d_KS (T5); A4 diagnostic.

### 3.4 Hypotheses and decision rules (Chla primary; TSS replicate with the same rules; ACOLITE, loose protocol, primary base f*)
- H11 (C1, finding): Delta_AC of B2 > 0, two-stage 95% CI lower bound > 0.
- H12 (C1, secondary): Delta_AC(full-band f*) - Delta_AC(3-band f) > 0, CI lower bound > 0.
- H13 (C2, validity): TRC coverage CI lower bound >= 0.85 and point coverage <= 0.95.
- H14 (C2, efficiency): interval score TRC - B2 < 0, CI upper bound < 0.
  The method claim requires H13 and H14 (intersection-union; no multiplicity correction).
- H15 (secondary, Holm over 4): interval score TRC < each of B7, B8, B9, B10 (paired; B9/B10 on the MDN sub-run).
- H16 (C3, secondary): at m = 10 and m = 20, interval score TRC_m < B4_m (valid version); m = 40 and m* descriptive.
- H19 (W4, secondary): lowest-tercile coverage TRC - B2 > 0, CI lower bound > 0.
- Descriptive only: H12-H19 on Sen2Cor and strict protocol; region and contributor hold-out; ablations; oracle;
  d_KS vs observed coverage gap across arms (Spearman); per-scene and per-WB distributions; AquaCorr replicate.
All outcomes reported whatever they show; no rule changes after outcomes; deviations numbered.

### 3.5 Development vs confirmatory
Development (seen): pilot, R4, R4A1, Sen2Cor pairs and all labels, GLORIA in situ. Confirmatory: ACOLITE inputs,
analysed once by frozen code. Order: implement and debug on Sen2Cor (outputs tagged dev) -> freeze PREREG_R4_A2.md
SHA and code hash in progress.md -> switch input to ACOLITE -> one run. Nobody reads ACOLITE residual or coverage
summaries before the freeze (the extraction agent writes pixel tables only).

### 3.6 Uncertainty
Two-stage bootstrap, B = 2000: draw a repetition uniformly, then resample its test WBs with replacement; compute
the metric (paired differences use the same draw for both methods). 95% percentile intervals. This includes split,
calibration-sample, TRC-draw and WB-sampling variation. Also report the per-repetition spread.

### 3.7 Data cut-off and fallback (ACOLITE extraction may be partial)
- Re-scope the FULLBAND agent now (keep it running): reorder the queue (scripts/fullband/build_queue.py currently
  sorts by n_strict, n_wb, n_pairs) to a greedy cover: first one scene per labelled-Chla WB (the scene with most
  labelled samples), then one per labelled-TSS WB, then the rest by labelled samples. Store per pair B1-B8A
  3x3 median, sd, n_valid, time lag, ACOLITE version and settings; no comparison with labels.
- Confirmatory run when all 212 scenes are attempted, or at 07:00 IST 2026-12-22 if the processed set covers
  N >= 40 labelled-Chla WB (and >= 120 scenes) and the rest needs > 12 h more; scene list frozen by queue order.
- If fewer than 40 labelled-Chla WB by 07:00: no interim look; continue extraction (next session) and run once at
  N >= 40. If extraction fails permanently below 40 WB: ACOLITE arm becomes descriptive, the paper is reframed by G2
  on the decomposition with Sen2Cor (development, disclosed) plus the AquaCorr replicate; this is a weaker paper.
- Scenes that fail ACOLITE, cloud or validity rules are excluded by rule and counted, never chosen.

### 3.8 Implementation (one Sonnet implementer, CPU; reuse code)
New package src/relaunch/r4a2/: TransportQ in r4a2/qmodel.py (extend r4/qmodel.QModel: scene-distinct kNN,
own-WB exclusion, lambda 1, iid and gauss variants); folds, roles and leakage asserts from r4a1/run.py
(run_rep, Base, ev); methods.anchor_quantile and mondrian_quantile from src/relaunch/methods.py; MDN from
src/models/mdn.py fit_members (GPU with GPU_LOCK, R = 5; CPU fallback R = 3); AquaCorr loader from
src/relaunch/r4/data.py. Tests (tests/test_relaunch.py): leakage; synthetic exactness (true residual law ->
coverage 0.90 +/- 2 MC s.e. over 2,000 sims); synthetic misspecification (coverage drop <= estimated d_KS + MC
error); bootstrap reproducibility. Outputs results/relaunch_r4a2/{dev_sen2cor_v0, acolite, aquacorr}/ with
summary, paired, per_wb, per_scene, per_tercile, per_region, hypotheses CSVs and R4A2_RESULTS.md.

