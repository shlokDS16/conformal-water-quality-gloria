G1 VERDICT: Drop the OWT-conditional (GCC) and anchored (M2) machinery; rebuild the paper on a paired GLORIA-Sentinel-2 match-up design that splits the satellite coverage loss into a water-body part and an atmospheric-correction part, and on one label-free method, transported-residual conformal (TRC), tested pre-registered on unseen full-band ACOLITE inputs against CQR, weighted conformal, MDN, isotonic and direct satellite calibration at matched match-up budgets.

# G1 decision (ml-expert, Opus, 2026-12-21, deciding for the owner under CLAUDE.md s.8)

Read: OVERNIGHT_PLAN.md; JOURNAL_DOSSIER.md s.2-3; R3_METHOD_REVIEW.md s.1.5-4; R4_RESULTS.md s.1-3, 7-8;
R4A1_RESULTS.md s.1-3, 6, 8-9; PREREG_R4(.A1).md; REJECTION.md; R4_PILOT_REPORT_v0.md (headings, s.5 note);
src/relaunch/r4/qmodel.py; pair_table_v0.csv (counted below). Numbers quoted only from those files or from counts
I ran on pair_table_v0.csv and data/processed/gloria.parquet (marked "count").

## 0. What the evidence says (drives every choice below)
- Label-free simulation raises satellite coverage (R4 H1: Chla 0.934 vs B2 0.888) but only by widening: same base
  model, M1 vs B2 interval score +0.111 [-0.039, 0.329] (worse, n.s.); M1 = B5 = B6 within noise (R4A1 s.6).
- Simulated scores are not closer to real ones than in situ scores (Chla KS 0.133 vs 0.095, R4 s.3). The width came
  from lambda = 1.8, not from a better error law.
- Soft-class conditioning: H2 near tie, H9 fails for Chla, H8 fails. M2 never beats B4 (width ratio 1.01-1.08).
- The 3-band base model is near a constant on satellite input (Chla median AE 0.341 vs 0.420). A model that ignores
  the spectrum is insensitive to AC error, so the AquaCorr test bed had no headroom for an AC-error method.
- Pilot (development, Sen2Cor, B1-B6): f on satellite MAE 0.37 vs constant 0.59 vs in situ input of the same
  samples 0.26 (R4_PILOT s.5). Full band gives skill, and the same-sample in situ vs satellite gap exists.
- Count: 787 pairs, 109 WB, 212 scenes, 79 tiles; Chla labelled 514 pairs / 73 WB / 152 scenes; TSS 538 / 98 / 166;
  strict 662 / 96 WB / 179 scenes; time lag median 1.9 h, 75th pct 18.7 h. Chla WB by region: Oceania 32,
  North America 16, Europe 12, Asia 7, Africa 3, S America 3; 19 contributors (Dataset_ID). GLORIA in situ
  Chla 5,131 samples / 259 WB with msi_B1-B6.

## 1. Core claim, contribution, final method

### 1.1 Claim (falsifiable; G2 rewrites it to the observed result)
On the same water samples observed in situ and by Sentinel-2, intervals calibrated on in situ reflectance lose
coverage on satellite reflectance. The paired design separates that loss into (a) the change of water bodies and
(b) atmospheric correction plus match-up mismatch, holding samples and labels fixed. TRC, which perturbs the in
situ calibration spectra with whole-spectrum residuals from radiometric match-ups of other water bodies, removes
part (b) without any satellite constituent label, with a finite-sample guarantee up to a score-law discrepancy
that is measured, and it is more efficient than direct calibration on labelled match-ups below m* labelled
water bodies.

### 1.2 Contributions RSE can accept as new (domain-new, not statistics-new; say so in the paper)
C1. Paired coverage-gap decomposition (first for water-colour UQ; dossier gaps G4, G5):
    Delta_B2 = (1-a) - cov(x_sat) = [(1-a) - cov(x_ins)] + [cov(x_ins) - cov(x_sat)] = Delta_pop + Delta_AC,
    both terms estimated on identical test samples, per processor (ACOLITE, Sen2Cor) and base model (3-band,
    full-band LightGBM, MDN). Tests the prediction that Delta_AC grows with the base model's spectral skill.
C2. TRC with Proposition 1 (below): a guarantee whose only unverifiable term is estimable on labelled match-ups.
C3. Matched-budget rule: at equal numbers m of match-up water bodies, radiometric pairs (TRC) vs labelled pairs
    (direct split conformal, scalar inflation); report the crossover m*. This is the decision a mission team faces.
C4. Negative results kept: OWT soft-class GCC adds nothing; anchored correction = direct calibration; inflated
    error laws buy coverage with width; weighted conformal cannot fix AC error (argument in 1.4).

### 1.3 Final method: transported-residual conformal (TRC)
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

### 1.4 Why the obvious alternatives are not the method
- Weighted conformal (Tibshirani 2019) assumes p(y|input) unchanged. AC error maps the same y to a different input,
  so p(y | x_sat) != p(y | x_ins): not covariate shift; reweighting cannot recover it. It stays as baseline B8.
- Singer et al. 2025 (MNRAS, 10.1093/mnras/staf515): per-object known error laws in astronomy catalogues (method not
  yet read; lead must read its method section before the positioning paragraph). TRC learns an unknown error law
  from paired match-ups and applies it to labelled data of another domain.
- Gibbs-Cherian-Candes (JRSSB 2025, 10.1093/jrsssb/qkaf008): tested as M1; no gain; reported as negative result.

### 1.5 Dropped
M1 (GCC soft classes), M1p, M2, M2p, B6 as a method, lambda inflation (kept only as ablation), the
"satellite-anchored" and "across optical water types" framing and title, any OWT-conditional guarantee claim,
Sentinel-3 OLCI arm, AquaCorr as the primary test bed (kept as a large-n 3-band replicate).

## 2. Weakness ledger (copy into WEAKNESS_LEDGER.md; status filled after A2)
| id | weakness | severity | fix | new prereg? |
|---|---|---|---|---|
| W1 | 3-band base model near a constant on satellite input | fatal | Full-band B1-B6 LightGBM, leakage-safe tuned (pair WBs excluded); MDN-STREAM reference model as second family; 3-band kept as sensitivity | yes |
| W2 | q too simple (independent bands, light tails, no scene structure, lambda 1.8) | major | Whole-vector empirical residuals, scene-distinct kNN, own-WB exclusion, lambda 1; ablations q_iid (bands shuffled independently), q_gauss (kNN mean + covariance Gaussian), q_lam (LOWO lambda, R4 rule), q_oracle, q_wrongproc | yes |
| W3 | Over-coverage and 1.29x width | major | lambda 1; interval score is the efficiency endpoint; H13 requires point coverage <= 0.95 | yes |
| W4 | Low-Chla tercile under-covered by every no-label method | major | H19 (TRC vs B2 in lowest tercile); report by true and by predicted tercile | yes |
| W5 | Novelty vs Singer 2025, GCC, Barber 2023, PRCP | major | Claim C1-C4 as domain contributions; state Proposition 1 as known template; read Singer method before writing | no |
| W6 | Missing baselines | major | B0 climatology, B7 CQR, B8 weighted conformal, B9 MDN native, B10 MDN + isotonic, oracle q, B4_m and B11_m at matched budget | yes |
| W7 | No region or contributor hold-out | major | Leave-one-region-out (Oceania, North America, Europe, other); leave-one-contributor-out for contributors with >= 3 WB (descriptive) | yes |
| W8 | Scene-level and WB-level coverage not shown | major | Distributions per scene (>= 3 test samples) and per WB (>= 5); share below 0.70 | yes (descr.) |
| W9 | One match-up protocol | minor | Loose (primary: lag <= 24 h, >= 5/9 valid water pixels) and strict (lag <= 3 h, 9/9 valid, CV(B3) <= 0.15) | yes |
| W10 | Sentinel-3 OLCI absent | minor | Future work: no open multi-site labelled OLCI match-up set (R3 data audit); one sentence in limitations | no |
| W11 | One AC processor | major | ACOLITE DSF (confirmatory) and Sen2Cor (development replicate) on the same pairs; C2RCC/POLYMER future work | yes |
| W12 | CIs omit split, calibration and draw variation | major | Two-stage bootstrap (repetition, then test WBs), section 3.6 | yes |
| W13 | All labelled data seen in development | major | ACOLITE inputs unseen: freeze PREREG_R4_A2 and code commit before any ACOLITE table is read by analysis code; disclose that labels and Sen2Cor inputs were seen | yes |
| W14 | Small n (73 Chla WB) | major, inherent | Paired differences; AquaCorr 3-band large-n replicate; state CI widths | no |
| W15 | Intervals wide (factor > 10) | major for use | Report multiplicative width; in situ width of the same samples as reference; no claim of narrow intervals | no |
| W16 | A4 (r independent of y given x) and A1 (pair WBs exchangeable with GLORIA WBs) untested | major | A4 diagnostic (1.3); Delta_pop measures the A1 departure | yes (descr.) |
| W17 | AquaCorr ACOLITE version differs from ours (rho ratio 0.85-0.90) | minor | AquaCorr arm read as a misspecified-q replicate | no |
| W18 | Untuned fixed LightGBM | minor | 50-trial TPE (Optuna) on GLORIA in situ with grouped 5-fold CV over WB, all 109 pair WB excluded; frozen before A2 | no (frozen in prereg) |
| W19 | Multi-target | minor | Chla primary, TSS replicate; no joint claim | no |

## 3. A2 confirmatory design (to pre-register as PREREG_R4_A2.md)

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

## 4. Priority order and compute (one laptop; CPU unless noted)
| # | step | time | owner |
|---|---|---|---|
| 1 | Message FULLBAND agent: greedy-cover queue and stored fields (3.7) | 5 min | lead |
| 2 | Write PREREG_R4_A2.md from section 3; record decisions in progress.md | 40 min | lead (Opus) |
| 3 | LightGBM TPE tuning (50 trials x 2 targets, pair WB excluded) and freeze params | 30 min CPU | implementer |
| 4 | Build r4a2, tests, run full design on Sen2Cor (dev_v0) | 2-3 h (run ~40 min, 6 workers) | implementer |
| 5 | Freeze prereg SHA + code hash | 5 min | lead |
| 6 | MDN sub-run on Sen2Cor dev, then ACOLITE (GPU, lock) | 1-1.5 h | implementer |
| 7 | AquaCorr 3-band replicate | 1 h CPU | implementer |
| 8 | ACOLITE confirmatory run at cut-off (3.7) | 1 h CPU | implementer |
| 9 | Region and contributor hold-out, strict protocol, ablations (same run, flags) | in 8 | implementer |
| 10 | G2 interpretation and title | after 8 | ml-expert (Opus) |
Cut first if time is short (in this order): contributor hold-out; q_gauss and q_lam ablations; MDN to R = 3 (never
below native B9 + B10); AquaCorr replicate moves to the next session; m = 40 arm. Never cut: H11, H13, H14, B2,
B7, B8, matched-budget m = 10/20, two-stage CIs, per-WB and per-scene distributions, both protocols.

## 5. Framing and candidate titles (finding-led; final title is Shlok's and the professor's, after G2)
Framing: an RSE validation-and-method paper. Opening problem: no water-colour interval in RSE carries AC error with
a guarantee (dossier G1, G4) and satellite tests use one lake or a few sites (G5). The paired match-up design is
the evidence engine; TRC is the remedy; the matched-budget rule is the practical output. Negative results (C4)
stay in the paper. Title options, to be chosen to match the H11-H16 outcomes:
1. "Atmospheric correction, not the change of water body, drives the coverage loss of Sentinel-2 water-quality
   prediction intervals" (if Delta_AC > Delta_pop).
2. "Residuals from radiometric match-ups restore the coverage of Sentinel-2 water-quality prediction intervals
   without satellite labels" (if H13 and H14 hold).
3. "Radiometric match-ups can replace labelled match-ups for calibrating satellite water-quality intervals below
   a measurable budget" (if H16 holds and m* is clear).

## 6. Unverified items (verify before writing)
- Singer et al. 2025 method details (not read). MDN-STREAM MSI band set (I did not check whether it uses 443-705;
  we use B1-B6 regardless). Pairing of the Barber et al. 2023 bound with a fixed-threshold KS term: write the proof
  in the supplement and have the statistician agent check it. ACOLITE throughput (scenes per hour) unknown:
  read it from FULLBAND_BUILD.md before setting the 07:00 rule as feasible.
