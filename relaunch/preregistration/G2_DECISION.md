G2 VERDICT: C (paired decomposition plus negative result on transported residuals) | journal: RSE | method claim: dropped

# G2 decision (ml-expert, Opus, 2026-12-22, deciding for the owner under CLAUDE.md s.8)

Read: R4A2_RESULTS.md; results/relaunch_r4a2/ledger_core.csv (keys grepped, cited below as `key`); G1_DECISION.md;
PREREG_R4_A2.md (header, A2-0, A2-1, s.3.4); WEAKNESS_LEDGER.md; PAPER_BLUEPRINT.md s.1-4, 7; POSITIONING.md (Werther,
flags, "what is new"); JOURNAL_DOSSIER.md; src/relaunch/r4a2/run.py (build_task, Base, core, main), qmodel.py,
analyze.py (load, assemble, Boot, diff, analyze_target); acolite orchestrator log; per-base fit times read from the
loose_random pickles (f_aug10 fit mean 4.3 s Chla, 1.4 s TSS, single thread; whole 200-task loose run 3.1 min on 6 jobs).
Numbers are quoted only from the ledger or R4A2_RESULTS.md. Where an analysis CSV holds a value that is not yet in the
ledger, only its sign or a qualitative statement is given and the item is listed in s.10 for ledgering.

## 0. Branch choice (why C, and how it is amended)
PAPER_BLUEPRINT s.7 branches: A (H11 and H13-H14 hold), B (H11-H12 fail, H13-H14 hold), C (H13 fails: decomposition plus
negative result on transported residuals), D (H13 holds, H14 fails). Observed for Chla (primary), loose: H13 not supported
(`acolite_loose.Chla.hyp.H13` lower bound 0.799 < 0.85), H14 not supported (`acolite_loose.Chla.hyp.H14` CI includes 0).
H13 passes only in loose TSS (`acolite_loose.TSS.hyp.H13`), which is the replicate and cannot carry the branch. So the
branch is C. Branch C carries the condition "submit only if the decomposition itself is resolved". It is resolved for TSS
(`acolite_loose.TSS.hyp.H11` and `acolite_strict.TSS.hyp.H11` supported) and for the absence of a detectable population
term in both targets (descriptive, s.2), not for the Chla AC term. I judge the condition met for submission because the
TSS result is preregistered under the same rules and survives the strict protocol, provided the Chla non-result is stated
in the abstract.
Amendment to branch C (not a new branch, a reading of preregistered secondary results): the residual transport that
fails as a calibration device works as a training device. H14b (`acolite_*.*.hyp.H14b`) is supported in all four arms;
f_aug10 is trained on the same transported residuals (run.py core: `tq.perturb(XT, ...)`, NAUG = 10), and it was the
label-free choice f* in every fold (selection_T.csv selected_share 1.0 for f_aug10). This becomes the paper's positive,
mechanism-level finding, labelled as a secondary hypothesis added after development (A2-0.11).

## 1. Verdict
`G2 VERDICT: C (paired decomposition plus negative result on transported residuals) | journal: RSE | method claim: dropped`
Fallback journal: International Journal of Applied Earth Observation and Geoinformation (JAG, Elsevier); see s.4.

## 2. Central claim (as the confirmatory evidence supports it)
On identical water samples observed in situ and by Sentinel-2 after ACOLITE correction, split conformal intervals built
on a clean in situ LightGBM lost coverage on satellite input for TSS (H11 supported, loose 0.146 [0.030, 0.299]
`acolite_loose.TSS.hyp.H11`; strict 0.157 [0.009, 0.331] `acolite_strict.TSS.hyp.H11`), with no detectable water-body term
(Delta_pop -0.018 [-0.078, 0.058] `acolite_loose.TSS.dec.f0.delta_pop`; descriptive), while for Chla the loss was in the
same direction but not resolved (H11 not supported, 0.076 [-0.039, 0.203] `acolite_loose.Chla.hyp.H11`).
Transporting match-up residuals into the conformal calibration scores (TRC) did not lower the interval score against
split conformal at the same base model in any arm (H14 not supported, four arms; method claim H13 and H14 not supported;
AquaCorr replicate also not supported), whereas training the base model on the same transported residuals lowered the
interval score against standard practice in all four arms (H14b supported, secondary, added after development; for
example loose Chla -0.622 [-1.358, -0.054] `acolite_loose.Chla.hyp.H14b`).
Once the base model is trained this way, the choice of calibration rule hardly matters: on f*, constant width B1, split
conformal B2 and TRC have interval scores of 1.859, 1.865 and 1.847 for loose Chla (`acolite_loose.Chla.fstar.B1.iscore`,
`.B2.iscore`, `.TRC.iscore`; descriptive, no paired test yet, see E1).

May NOT be claimed:
- That TRC is a better or a valid method (H13 fails in 3 of 4 arms; H14 fails in 4 of 4; AquaCorr H14 fails and TRC is
  worse than CQR for Chla, `aquacorr.Chla.hyp.H15:B7` +0.183 [0.030, 0.638]).
- That atmospheric correction drives the Chla coverage loss (H11 Chla not supported, loose and strict).
- That Delta_pop is zero or that f* removes the AC term: both are point estimates with CIs that include 0 and reach about
  +0.08 to +0.10 (`acolite_loose.Chla.dec.f0.delta_pop`, `acolite_loose.Chla.hyp.H11_fstar`); no equivalence test was
  preregistered. Allowed wording: "no population term was detected" and "the AC term was not resolved from zero on f*".
- That the gain of the full pipeline comes from TRC: H14b contrasts TRC(f*) with B2(f0) and mixes base model and
  calibration; until E1 runs, attribute it only as "the pipeline with the noise-aware base".
- That spectral detail increases exposure to AC error (H12 not supported anywhere).
- That radiometric match-ups substitute for labelled ones in general: H16 holds at m = 10 loose only
  (`acolite_loose.Chla.hyp.H16:m10`, `acolite_loose.TSS.hyp.H16:m10`), not at m = 20, not under strict; and B2(f*), which
  uses no satellite label at all, has a lower point interval score than B4_m10(f*) (1.865 against 2.124 Chla,
  `acolite_loose.Chla.fstar.B2.iscore`, `.B4_m10.iscore`), so H16 may only show that ten labelled match-up water bodies are
  a noisy calibration set.
- Any improvement in the lowest concentration tercile (H19 not supported, all arms) or in conditional coverage.
- That the training-side fix generalises to three-band models: on AquaCorr f3_aug10 does not lower satellite MAE
  (0.414 against 0.406, `aquacorr.Chla.base.f3_aug10.mae_sat`, `aquacorr.Chla.base.f3.mae_sat`); and AquaCorr H14b is not
  computed (no f0 base in that arm; the "not supported" label in the ledger is a NaN artefact, s.10).
- That Proposition 1's d_KS predicts coverage gaps (the d_KS against gap Spearman in dks_vs_gap_Chla.csv is negative).
- Processor specificity of the residual pool (TRC_wrongproc with Sen2Cor residuals is within CI of TRC on f*:
  `acolite_loose.Chla.fstar.TRC_wrongproc.iscore` 1.873 against 1.847).
- "First" without the qualifier of BLUEPRINT s.8 item 9; generalisation to other processors, sensors or OLCI.

## 3. Framing and contributions
Framing: an RSE validation-and-mechanism article. Question: when an interval built on in situ spectra is applied to
Sentinel-2 spectra of the same samples, where is coverage lost, and where should the atmospheric-correction error be
carried, into the calibration or into the model? The paired design is the evidence engine; the preregistered test of a
calibration-side remedy is reported as a negative result; the training-side finding is the practical output.

Contributions (domain-new, not statistics-new):
1. Paired decomposition on identical samples (H11, H12; Results 4.2, Fig 5). TSS: AC term resolved under both protocols;
   Chla: same sign, unresolved; population term not detected in either target; H12 not supported.
2. Preregistered negative result for calibration-side residual transport (H13, H14, H15, H19; Results 4.3-4.4, 4.6).
   TRC repairs the coverage of the clean base (loose Chla 0.932 against B2 0.833, `acolite_loose.Chla.f0.TRC.cov_wb`,
   `.f0.B2.cov_wb`) only by widening (interval score 2.750 against 2.469, `.f0.TRC.iscore`, `.f0.B2.iscore`), and adds
   nothing on f*. Explanation offered with evidence: A4 is violated (R4A2_RESULTS s.3), so a residual law resampled given
   x cannot reproduce the satellite score law; d_KS does not track the gap (Results 4.7, Fig 12).
3. Training-side residual transport (H14b; Results 4.4, Figs 6-8). Same residuals, used as training augmentation, lower
   the interval score against standard practice in four of four arms, cut satellite MAE (loose Chla 0.305 against 0.366,
   `acolite_loose.Chla.base.f_aug10.mae_sat`, `.f0.mae_sat`) at a cost in in situ MAE (0.266 against 0.230, `.f_aug10.mae_ins`,
   `.f0.mae_ins`), and leave the calibration rule nearly irrelevant. Label-free: uses unlabelled radiometric match-ups of
   other water bodies only. E2 and E3 (s.5) decide whether the match-up residual law matters or any noise of the right
   size does, and how many match-up water bodies are needed; the wording of this contribution follows their outcome.
4. Matched-budget comparison (H16; Results 4.5, Fig 9, Table 4): radiometric match-ups beat ten labelled match-up water
   bodies (loose only), not twenty; reported beside the no-satellite-label reference B2(f*).
5. Reporting practice for satellite intervals: report Delta_pop and Delta_AC on paired samples, per-water-body coverage,
   and trivial baselines (B0, B1); the constant-width B1 on a noise-aware base is a baseline any new interval method must
   beat (Discussion 5.3, Conclusions).

Honesty check (prereg rule 2.3: everything is reported). Every negative result and where it appears:
| Result | Key(s) | Where |
|---|---|---|
| Method claim H13 and H14 not supported (4 arms) | `*.hyp.H13&H14` | Abstract, 4.3, Table 3, 5.2, Conclusions |
| H13 fails (Chla loose and strict, TSS strict) | `*.hyp.H13` | 4.3, Fig 7, Table 3 |
| H14 fails (4 arms) | `*.hyp.H14` | Abstract, 4.4, Fig 8, Table 3 |
| H11 Chla not supported (loose, strict) | `acolite_*.Chla.hyp.H11` | Abstract, 4.2, Fig 5 |
| H12 not supported (all arms) | `*.hyp.H12` | 4.2, Fig 5, Table 3 |
| H15: Chla none after Holm; TSS B8 not; strict TSS none | `*.hyp.H15:*` | 4.4, Fig 8, Table 3 |
| H16 fails at m = 20 and under strict | `*.hyp.H16:*` | 4.5, Fig 9, Table 4 |
| H19 fails in every arm | `*.hyp.H19` | 4.6, Fig 11, 5.4 |
| AquaCorr: H14 fails; TRC worse than CQR for Chla; 3-band base near constant | `aquacorr.*` | 4.9, Fig 14, Table 5 |
| A4 violated (both targets) | R4A2_RESULTS s.3 | 4.1, Fig 4d, 5.2 |
| d_KS does not track the gap (negative Spearman, Chla) | dks_vs_gap_T.csv (ledger it) | 4.7, Fig 12 |
| Ablations iid, gauss, lam, oracle not better than TRC; wrongproc close to TRC | `*.fstar.TRC_*` | 4.7, Fig 12 |
| B8 weighted conformal: 31 % infinite intervals | `acolite_loose.Chla.fstar.B8.inf` | 4.4, Fig 7 |
| f_aug10 worse than f0 on in situ input; f3 better than f0 on TSS satellite MAE (0.380 against 0.463) | `*.base.*.mae_*` | 4.4, Fig 6 |
| Constant width B1 matches TRC and B2 on f* | `*.fstar.B1.*` | 4.3, Fig 7 |
| Intervals wide (log10 width about 1.39 for Chla TRC, factor above 10) | `acolite_loose.Chla.fstar.TRC.width` | 4.3, 5.4 |
| H14b added after development; deviation D0, D-A1; amendments A2-0.10 to 0.12 | PREREG A2-0 | 2.4, 3.7, 5.4 |
| Exploratory E1-E3 run after unblinding | this file s.5 | labelled in 4.x and figure captions |

## 4. Is RSE still realistic?
Against the RSE bar (JOURNAL_DOSSIER s.2, items 1-12):
| Dossier item | Status of this evidence |
|---|---|
| 1 random vs grouped vs region splits | met: grouped CV by water body (R = 20 x 5), region and contributor hold-outs (descriptive) |
| 2 re-fit baselines, add constant and climatology | met and exceeded: B0, B1, B2, B3, B7, B8, B9, B10, B4_m, B11_m, oracle |
| 3 coverage, width, proper score, per group | met: WB-weighted coverage, width, interval score, per-WB, per-scene, tercile, region |
| 4 repeats and CIs | met: two-stage bootstrap, B = 2000 |
| 5 multi-site satellite match-ups, two ACs | partly: 78 scenes, 63 Chla / 78 TSS labelled WB, multi-region; ACOLITE confirmatory, Sen2Cor development only |
| 6 loose and strict protocols | met |
| 7 water-type or trophic stratification | partly: terciles yes, OWT only as B3 Mondrian (descriptive) |
| 8 say what the interval covers; treat AC explicitly | met: paired Delta_pop / Delta_AC decomposition |
| 9 scene map and a downstream use | NOT met: F14 scene map optional and not run |
| 10 a rule with a guarantee, new beyond split conformal | NOT met as planned: the method failed. Replacement answer: no new interval rule is needed once the base model is trained on match-up residuals; this is a finding, not a method |
| 11 MDN reference model | met (B9, B10; R = 5) |
| 12 open code and data with DOI | planned |
Candid assessment: RSE is a stretch but not unrealistic. The design is more rigorous than every exemplar (preregistration,
paired samples, trivial baselines, CIs, hold-outs; dossier gap G6), and RSE publishes validation papers that change how
products are evaluated. Against it: the preregistered method failed, the positive result is a secondary hypothesis added
after development, the primary target's AC term is unresolved, n is small (63 Chla WB), and noise augmentation is an old
idea (Bishop 1995) whose novelty in water-colour ML is not yet checked. Desk rejection is a material risk; a major revision
is the best realistic first outcome.
Decision: RSE stays the target if all four conditions hold before drafting the abstract:
1. E1 attributes the H14b gain to the base model (paired interval score B2(f*) minus B2(f0), CI upper < 0, in at least
   3 of 4 arms). If not, the training-side finding cannot be stated and the paper drops to the fallback.
2. The novelty check of W21 finds no RSE or ISPRS paper that already trains water-quality retrieval on match-up
   residuals and evaluates intervals on paired match-ups. If one exists, drop to the fallback and cite it.
3. One scene-level product (F14 map, or a masking use that keeps coverage) is produced (dossier item 9).
4. Exploratory analyses E1-E3 are labelled as such everywhere, and no preregistered verdict is changed.
Fallback: International Journal of Applied Earth Observation and Geoinformation (JAG, Elsevier). Reason: Earth-observation
methods and validation scope, Sentinel-2 water-quality papers in scope, shorter path for a validation-plus-negative-result
paper, and an Elsevier journal (an RSE transfer offer may be available; unverified, check at submission). IEEE TGRS is the
second fallback. Q1 status and current impact factors: unverified here; check JCR before the switch.

## 5. Exploratory analyses (all EXPLORATORY, not confirmatory; run after unblinding; grids fixed here before running)
Common rules: no preregistered verdict changes; outputs go to `results/relaunch_r4a2/exploratory/` with `_expl` in every
file name; seeds as in run.py (`seed = 1000 * rep + 10 * fold + TID[target]`); figures and text say "exploratory".
Interpreter: `py -3.14` (the plain `python` on this machine has no numpy). Scripts are new wrappers in
`scripts/relaunch/`; they import the frozen modules and never edit `src/relaunch/r4a2/`.

### E1. Attribution of the H14b gain and a fair reference for H16 (zero refits; about 5 CPU-min)
- Inputs: `results/relaunch_r4a2/acolite/reps/{loose_random,strict_random,loose_region,loose_contrib}/{Chla,TSS}_r*_f*.pkl`
  (existing per-sample rows; `fstar` rows are created by `assemble`).
- Command sketch (`scripts/relaunch/expl_e1_attribution.py`):
  ```
  from src.relaunch.r4a2.analyze import load, assemble, Boot, one, diff
  C = [(("fstar","B2"),("f0","B2")), (("fstar","B1"),("f0","B1")), (("fstar","B1"),("fstar","B2")),
       (("fstar","TRC"),("fstar","B2")),            # reproduces H14: must equal the ledger value
       (("fstar","TRC"),("f0","B2")),               # reproduces H14b: must equal the ledger value
       (("fstar","B2"),("fstar","B4_m10")), (("fstar","B2"),("fstar","B4_m20")),
       (("fstar","B2"),("fstar","TRC_m10")), (("fstar","B2"),("fstar","B4all_m10")),
       (("fstar","B2",("terc_true",0)),("f0","B2",("terc_true",0)))]   # lowest true tercile
  for tag in tags: for t in ("Chla","TSS"):
      R = assemble(load("acolite", tag, t)); bt = Boot(R)
      for a, b in C: for kind in ("iscore","cov_wb","width"): row = diff(bt, a, b, kind)
  ```
  py -3.14 scripts/relaunch/expl_e1_attribution.py
- Output: `results/relaunch_r4a2/exploratory/E1_attribution_expl.csv` (tag, target, a, b, metric, est, lo, hi, p_le0, n_reps).
- Check: the H14 and H14b rows must equal `acolite_*.*.hyp.H14` and `.H14b` (same Boot seed); otherwise stop.
- Why: H14b mixes base model and calibration; E1 shows whether the gain belongs to the base model (condition 1 of s.4),
  whether the calibration rule matters at all on f* (B1 against B2), whether H16 only shows that ten labelled match-up
  water bodies are a noisy calibration set (B2(f*) against B4_m10), and whether the low tercile gains from f*.

### E2. Noise-law sensitivity of the training augmentation (ACOLITE, loose; R = 10 x 5 folds x 2 targets; about 0.75 CPU-h)
- Inputs: `results/fullband/acolite_input.csv` (confirmatory pairs), GLORIA in situ via `gloria_insitu`, Sen2Cor pool via
  `Ctx.wrong` (already loaded for ACOLITE input), frozen `results/relaunch_r4a2/tuned_params.json` via `tuned()`.
- Variants (fixed now; 10 base fits per task): f0 (no augmentation, pairing anchor); trc (`TransportQ(K)`, reproduces
  f_aug10); iid (`TransportQ(K, "iid")`); gauss (`TransportQ(K, "gauss")`); wrongproc (`TransportQ(K)` fitted on
  `task["W"]`, Sen2Cor residuals of the same pool pairs); xfree (`TransportQ(10**6)`: one residual per scene, uniform over
  scenes, no conditioning on x); generic isotropic Gaussian noise in ln Rrs with s in {0.05, 0.1, 0.2, 0.4}
  (`XT * exp(rng.normal(0, s, XT.shape))`). All with NAUG = 10 and `rA = default_rng(seed + 13)` per variant.
- Command sketch (`scripts/relaunch/expl_e2_noise_law.py`):
  ```
  from src.relaunch.r4a2.run import get_ctx, plan_folds, build_task, Base, tuned, cq, Rec, TID, NAUG, K, BANDS6
  from src.relaunch.r4a2.qmodel import TransportQ
  args = dict(input="acolite", protocol="loose", acolite_file=AF, acolite_rhow=False); ctx = get_ctx(args)
  for rep in range(10): for t in ("Chla","TSS"): for k, F in enumerate(plan_folds(ctx, t, "random", rep)):
      seed = 1000*rep + 10*k + TID[t]; task = build_task(ctx, t, F, seed)      # leakage asserts run here
      tq = TransportQ(K).fit(P.ins, P.sat, P.wb, P.scene); XtC = tq.perturb(XC, wbC, rng(seed+11), nb=tq.neighbours(XC, wbC))
      for v in variants: Xa = vstack([XT] + [noise_v(XT, rA) for _ in range(NAUG)])
          m = Base(BANDS6, tuned(t, 6), seed).fit(Xa, tile(yT), tile(wbT))
          q2 = cq(|yC - m.f(XC)| / m.sigma(XC)); rec.add(v, "B2", ...sat); rec.add(v, "B2_ins", ...ins); rec.add(v, "B1", ...)
          info: mae_sat, mae_ins, shift = median |m.f(Xsat) - m.f(Xins)| on test pairs, medae_pert_cal = median |yC - m.f(XtC)|
  then Boot over (rep, wb): one() per variant, diff() of each variant's B2 against f0 B2 and against trc B2
  ```
  py -3.14 scripts/relaunch/expl_e2_noise_law.py --reps 10 --jobs 6 --acolite-file "<abs path>/results/fullband/acolite_input.csv"
- Output: `results/relaunch_r4a2/exploratory/E2/reps/loose_random/*.pkl` and `E2_noise_law_expl_{Chla,TSS}.csv` (variant, s,
  cov_wb, iscore, width, delta_AC, mae_sat, mae_ins, shift, medae_pert_cal, d_iscore_vs_f0 [lo, hi], d_iscore_vs_trc [lo, hi]).
- Check: the trc variant's per-sample B2 rows for reps 0-9 must equal the confirmatory f_aug10 B2 rows (Base is
  deterministic); otherwise stop and fix the wrapper.
- Reading rule (fixed now): if the generic Gaussian chosen label-free (lowest medae_pert_cal over s) has an interval score
  whose paired difference to trc has a CI including 0, contribution 3 is worded "noise-aware training; match-up residuals
  set the noise level" (title option 4). If trc beats every generic s with CI upper < 0, it is worded "the empirical
  match-up residual law matters" (title option 1). The test-selected best s is shown only as an optimistic reference.
- Why: the most likely reviewer question is "is this just any noise?". The answer decides the wording of the main
  positive finding and whether paired match-ups are needed at all; the shift index gives the mechanism (how much the
  prediction moves between in situ and satellite spectra of the same sample) and the in situ cost curve.

### E3. How many unlabelled match-up water bodies does the training-side fix need? (R = 5; about 0.5 CPU-h)
- Inputs: as E2.
- Design: for m_aug in {5, 10, 20, 40} water bodies drawn without replacement from the pool P of each fold (all their pairs;
  labels never used), 3 draws each, fit `TransportQ(K)` on those pairs only and train the augmented base as in E2; B2 and
  B1 as in E2. Pools under 30 pairs fall back to the global bootstrap (qmodel SMALL = 30): disclose. Full pool (about 71 WB
  per fold, leak dict n_P_wb) is the trc variant of E2.
- Command sketch: same wrapper with `--mode poolsize`; draws `rs = default_rng(seed*1000 + d*7 + m_aug)` as in core's
  matched-budget block; output `results/relaunch_r4a2/exploratory/E3_pool_size_expl_{Chla,TSS}.csv` (m_aug, draw-averaged
  cov_wb, iscore, mae_sat, d_iscore_vs_f0 [lo, hi], d_iscore_vs_fullpool [lo, hi]).
- Why: H16 asked how many labelled match-ups are needed for calibration; the result says calibration is not where the
  value lies. The practical question becomes how many radiometric match-up water bodies, without labels, a monitoring team
  needs to train the noise-aware model. This gives Fig 13b and the practical recommendation in the Conclusions.

Not worth running: a noise-level curve of TRC in calibration (TRC_lam already covers inflation and did not help); more
MDN repetitions (B9/B10 already within CI of TRC on Chla); Sen2Cor repeats of E2 (development data; only if budget remains).

## 6. Figures and tables (revised from PAPER_BLUEPRINT s.3-4 for branch C amended)
Directory shorthand as in the blueprint: `A = results/relaunch_r4a2/acolite/analysis/<tag>/`, `Q = .../aquacorr_acolite/analysis/aquacorr/`,
`D = .../dev_sen2cor_v0/analysis/<tag>/`, `X = results/relaunch_r4a2/exploratory/`. 14 main figures; Chla left, TSS right.
| # | Content (finding-led title written at drafting) | Hyp | Data source |
|---|---|---|---|
| F1 | Study area: pair water bodies, scenes, AquaCorr clusters | context | `results/relaunch_pilot_v0/pair_table_v0.csv`; AquaCorr coordinates via `src/relaunch/r4/data.py` |
| F2 | Match-up flow from 78 scenes to analysed pairs, with exclusion reasons | data audit | new `flow_counts.csv` from `results/fullband/acolite_input.csv`, `scene_queue.csv`, `pair_table_v0.csv` |
| F3 | Schematic: roles T, C, P, test, and the two places a transported residual can enter (calibration scores = TRC; training set = f_aug10) | method | none (diagram) |
| F4 | In situ vs ACOLITE spectra; log-residual per band; band correlation; A4 partial Spearman (violated) | A4 | `results/fullband/acolite_input.csv` + `pair_table_v0.csv`; `A/loose_random/a4_T.csv` |
| F5 | Coverage loss split into Delta_pop and Delta_AC by base (f0, f3, f*, MDN), loose and strict; Sen2Cor hatched (development) | H11, H12 | `A/{loose,strict}_random/decomposition_T.csv`, `hypotheses_T.csv`; `D/loose_random/decomposition_T.csv` |
| F6 | Base-model skill and sensitivity to AC: MAE on in situ and satellite input for constant, f3, f0, f_aug10; E2 shift index | mechanism | `A/loose_random/base_errors_T.csv`; `X/E2_noise_law_expl_T.csv` (exploratory panel) |
| F7 | Coverage and width of every method, two columns: clean base f0 and noise-aware f* (shows TRC repairs f0 by widening; on f* all rules coincide, including B1) | H13 | `A/loose_random/summary_T.csv` (cov_wb, width_factor, inf, cov_fin) |
| F8 | Paired interval-score contrasts: TRC - B2 (H14), TRC(f*) - B2(f0) (H14b), TRC - B7..B10 (H15); exploratory rows from E1 marked | H14, H14b, H15 | `A/loose_random/paired_T.csv`, `hypotheses_T.csv`; `X/E1_attribution_expl.csv` |
| F9 | Matched budget: interval score and coverage vs m for TRC_m, B4_m, B4all_m, B11_m, with B2(f*) and B1(f*) as no-satellite-label reference lines | H16 | `A/loose_random/summary_T.csv`, `paired_T.csv`; `X/E1_attribution_expl.csv` |
| F10 | Per-water-body and per-scene coverage distributions (share below 0.70) for B2, B8, TRC on f0 and f* | G3 | `A/loose_random/per_wb_T.csv`, `per_scene_T.csv`, `dist_wb_scene_T.csv` |
| F11 | Coverage by true and predicted tercile and by region | H19 | `A/loose_random/per_tercile_T.csv`, `per_region_T.csv` |
| F12 | Why calibration-side transport fails: d_KS by base, d_KS vs observed gap (Spearman), ablations iid, gauss, lam, oracle, wrongproc | descriptive | `A/loose_random/dks_T.csv`, `dks_vs_gap_T.csv`, `summary_T.csv`, `paired_T.csv` |
| F13 | EXPLORATORY: (a) interval score and Delta_AC vs augmentation noise law and level s; (b) vs number of unlabelled match-up WB | E2, E3 | `X/E2_noise_law_expl_T.csv`, `X/E3_pool_size_expl_T.csv` |
| F14 | Robustness forest of the key contrasts (H11, H14, H14b, B2(f*) - B2(f0)) under loose, strict, region and contributor hold-out, Sen2Cor development, AquaCorr | descriptive | `A/*/hypotheses_T.csv`, `A/loose_region/holdout_T.csv`, `A/loose_contrib/holdout_T.csv`, `D/*/hypotheses_T.csv`, `Q/hypotheses_T.csv`, `X/E1_attribution_expl.csv` |
Scene-level map (blueprint F14, dossier item 9): needed for RSE condition 3 (s.4). If produced, it replaces F12 in the main
text and F12 moves to the Supplement; source: one extra ACOLITE full-scene run plus the frozen f0 and f* models, map of B2(f0)
and B2(f*) width factor. Supplement keeps blueprint S1-S6 plus S7 (full E1 table) and S8 (MDN sub-run).
Tables: T1 data summary (`flow_counts.csv`, `base_errors_T.csv`); T2 methods and what each uses (static); T3 all
preregistered verdicts H11-H19 and H14b, Chla and TSS, loose and strict, with AquaCorr H14b shown as "not computed"
(`A/*/hypotheses_T.csv`, `Q/hypotheses_T.csv`); T4 matched budget with the B2(f*) reference row; T5 robustness and
hold-outs (as blueprint T5).

## 7. Weakness ledger update
| id | new status | reason |
|---|---|---|
| W1 | fixed | full-band f0 beats the constant on satellite input (Chla MAE 0.366 vs 0.598, `acolite_loose.Chla.base.f0.mae_sat`, `.mae_const`); AquaCorr 3-band base stays near the constant (0.406 vs 0.494), disclosed |
| W2 | fixed (implemented), disclosed | whole-vector, scene-distinct kNN law built and ablated; the richer law bought no efficiency (ablations within CI of TRC) |
| W3 | mitigated | on f* TRC does not over-cover (0.887 Chla); on f0 it over-covers by widening (0.932, interval score worse than B2); stated |
| W4 | disclosed | H19 not supported in any arm; low-tercile weakness remains and is stated in 4.6 and 5.4 |
| W5 | mitigated for TRC, open for the new finding | nine papers read for TRC (POSITIONING); training-side residual augmentation needs its own prior-work search (W21) |
| W6 | fixed | B0, B1, B7, B8, B9, B10, oracle, B4_m, B4all_m, B11_m all run; B9/B10 not run under strict (stated) |
| W7 | fixed (descriptive) | region and contributor hold-outs run (R = 5); small groups (for example Europe Chla n_wb 9) stated |
| W8 | fixed | per-WB and per-scene distributions exported (dist_wb_scene_T.csv) |
| W9 | fixed | loose and strict; deviation D-A1 (no CV(B3) filter in strict) disclosed |
| W10 | disclosed | OLCI absent; one sentence in limitations |
| W11 | mitigated | ACOLITE confirmatory, Sen2Cor development, wrongproc ablation; still one confirmatory processor |
| W12 | fixed | two-stage bootstrap, B = 2000, paired draws |
| W13 | fixed, disclosed | ACOLITE analysed once by frozen code (prereg SHA, code hash); D0 and amendments A2-0.10 to 0.12 disclosed; E1-E3 labelled exploratory |
| W14 | disclosed | 63 Chla / 78 TSS labelled WB; wide CIs stated; no equivalence claims |
| W15 | disclosed | log10 width about 1.39 for Chla TRC on f* (`acolite_loose.Chla.fstar.TRC.width`, factor above 10); no claim of narrow intervals |
| W16 | disclosed (A4), mitigated (A1) | A4 violated in both targets; A1 departure measured by Delta_pop, not detected |
| W17 | disclosed | AquaCorr arm read as a misspecified-pool replicate |
| W18 | fixed | 50-trial TPE, pair WB excluded, frozen before A2 |
| W19 | disclosed | Chla stays primary; the TSS H11 result is reported as the replicate and does not lead the title |
| W20 (new) | open until E1 | H14b was added after development and mixes base and calibration; E1 attributes it |
| W21 (new) | open | novelty of training-time noise or residual augmentation in water-colour ML not checked (Crossref/OpenAlex search; read candidate MDN and PNN papers' methods) |
| W22 (new) | disclosed | Proposition 1's diagnostic does not track the gap (negative Spearman); bound reported as uninformative in practice |
| W23 (new) | open (quick fix) | AquaCorr H14b and H11 verdicts read "not supported" with empty estimates: NaN artefact (no f0 / no in situ twin); relabel "not computed" in the ledger and T3 |
| W24 (new) | disclosed | augmentation costs in situ accuracy (Chla in situ MAE 0.266 vs 0.230); E2 quantifies the trade-off |
| W25 (new) | disclosed | on f* the constant-width B1 equals B2 and TRC; the conformal step adds no efficiency there |
| W26 (new) | open | no scene-level product or downstream use (RSE condition 3) |

## 8. Title options (finding-led, RSE style, no em or en dashes; final choice is Shlok's and the professor's)
1. Atmospheric correction residuals improve Sentinel-2 water-quality intervals when used to train the model, not to calibrate it
   (use only if E1 holds and E2 shows the match-up law matters)
2. Paired match-ups show that conformal recalibration does not carry atmospheric correction error into Sentinel-2 water-quality intervals
3. A preregistered paired match-up test of transported-residual conformal intervals for Sentinel-2 chlorophyll-a and suspended matter
4. The base model, not the calibration rule, determines how Sentinel-2 water-quality intervals absorb atmospheric correction error
   (RECOMMENDED: true under every E2 outcome; needs E1 to hold)
If E1 fails, use option 2 or 3.

## 9. Risks a reviewer will raise, and the planned answer
1. "The proposed method failed; what is the contribution?" Answer: the paper is a preregistered test whose negative result
   is informative (a calibration-side fix cannot work when A4 fails, shown by the A4 check and the d_KS analysis), plus the
   paired decomposition and the training-side finding that four of four arms support (H14b).
2. "H14b was added after you saw development data and confounds model and calibration." Answer: it was added before any
   ACOLITE value was analysed (A2-0.11, SHA recorded); E1 separates the base-model effect (B2(f*) minus B2(f0)); it is
   called secondary everywhere.
3. "Noise injection in training is old." Answer: agreed (Bishop 1995 cited); the new element is evidence on paired
   samples that the coverage loss under AC is a base-model property, and E2 shows whether the empirical match-up law or
   only the noise level matters. The W21 search is done before submission and any prior work is cited.
4. "You switched to TSS because Chla failed." Answer: Chla remains primary; its H11 non-result is in the abstract; TSS was
   preregistered as the replicate under identical rules; the title is not TSS-specific.
5. "63 water bodies and 78 scenes are too few; CIs are wide." Answer: paired design on identical samples, two-stage CIs
   that include split, draw and water-body variation, two protocols, region and contributor hold-outs, AquaCorr large-n
   replicate; no equivalence claims are made for Delta_pop or the f* AC term.
6. "One atmospheric correction processor." Answer: Sen2Cor development replicate and the wrong-processor ablation; ACOLITE
   DSF is the processor most used for inland Sentinel-2; other processors are future work, stated.
7. "Intervals more than ten-fold wide are useless." Answer: widths are reported as factors beside the in situ width of
   the same samples; the paper claims calibration, not sharpness; the noise-aware base narrows them relative to the clean
   base on satellite input (`acolite_loose.Chla.fstar.B2.width` vs `acolite_loose.Chla.f0.B2.width`).
8. "Exploratory analyses after unblinding look like fishing." Answer: E1-E3 grids and reading rules were fixed in this
   file before running, they change no preregistered verdict, and they are labelled exploratory in text, figures and
   tables.

## 10. Items to ledger or verify before drafting
- Add to `ledger_core.csv` (or `tables/summary_rse.csv`): `dks_T.csv` (d_ks_mean by base), `dks_vs_gap_T.csv` (Spearman,
  p), `dist_wb_scene_T.csv` (share_below_070), `selection_T.csv` (selected_share), width_factor columns, and the E1-E3 outputs.
- Relabel AquaCorr H11 and H14b as "not computed" (W23).
- Verify: RSE word limit and Supplement rule on the live Guide; JAG scope and Q1 status; whether an RSE transfer offer
  exists; whether MDN-STREAM training (src/models/mdn.py) uses any input noise (a grep for "noise" and "augment" found none).
- Note for Discussion: the clean MDN also shows no detectable AC term (`acolite_loose.Chla.dec.mdn.delta_AC`, R = 5),
  consistent with the base-model reading; state it as descriptive.
