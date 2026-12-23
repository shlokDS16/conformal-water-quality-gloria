# R5 analysis build (2026-12-22)

VERDICT: READY. All five files tested on seen data only; no pass-3 or C2RCC value was read or analysed. Frozen r4a2 code hash re-verified at the end: 254314141a9c...643c53 (unchanged; no file in src/relaunch/r4a2/ edited).

## Files (all under scripts/r5/)
| file | purpose | test |
|---|---|---|
| build_tables.py | builds setN_acolite.csv, setP_acolite.csv, setC_c2rcc.csv and counts.csv in results/relaunch_r4a2/r5_inputs/ | `--test-p12`: passes-1-2 table is byte-identical to results/fullband/acolite_input.csv (332 rows, same sha). Counts path run on it (counts_test.csv: loose Chla 60 WB, TSS 76 WB; strict 34 / 45). |
| run_r5.py | prints / runs the frozen commands per set (loose run, strict run, analyze loose_random, analyze strict_random; no MDN, no region, no contrib, no AquaCorr); asserts the frozen code hash before and after; resumable | `--set C --dry-run` prints the exact commands (paths quoted); hash check returns True |
| contrasts_r5.py | contrasts, 8 primary tests, Holm column, set C on N, repro check | `--validate-r4a2`: PASS (below) |
| xproc_r5.py | secondary 6, cross-processor augmentation (about 130 lines, wrapper only) | identity test PASS, stand-in run executes (below) |
| ledger_r5.py | appends r5 keys to ledger_core.csv (old rows kept byte for byte), writes ledger_r5.csv | no-output run leaves ledger_core.csv sha unchanged (8ba32f85...b728b4c); key logic equals ledger_core.py on the R4A2 acolite dir (844 keys, all present in the old ledger, max diff 2e-12 on one width_factor of 1e4) |

Hash of the five files: results/relaunch_r4a2/r5_code_hash.txt (combined 42c4a0d32c5890c7af8e4978740cc71b03cfccda838439335431f63dc3adaec8). c2rcc_scene.py, run_pipeline_r5.py, r5common.py, dl_one.py, c2rcc_graph.xml (other implementer) are excluded.

## Validation of contrasts_r5.py (step 3)
`py -3.14 scripts/r5/contrasts_r5.py --validate-r4a2` (frozen load / assemble / Boot / diff / one, same seed):
- All 10 contrasts x (iscore, cov_wb, width), both targets (60 rows): est, lo, hi, p_le0 equal to results/relaunch_r4a2/exploratory/E1_attribution_expl.csv (tag loose_random); max abs diff 2.2e-16.
- H14 and H14b equal ledger keys acolite_loose.{Chla,TSS}.hyp.{H14,H14b} (est, lo, hi) to 1e-9. Chla H14b -0.6221 [-1.3582, -0.0539]; TSS H14b -0.8519 [-1.6327, -0.3161].
- The frozen hypotheses_*.csv in the analysis dir is also compared (repro_check.csv in normal mode, any set).
Files: results/relaunch_r4a2/r5_analysis/validate_r4a2_vs_E1.csv, validate_r4a2_vs_ledger.csv.
Pipeline test of the main path (primary / holm / setC_on_N / repro_check) was run with `--test-map N:acolite,C:acolite,P:acolite` on the R4A2 outputs, writing to a throw-away directory (deleted). It shows: P1 and P2 equal H14b, P3 equal B2(f*)-B2(f0) (Chla -0.6038 [-1.3464, -0.0618], TSS -0.8714), Holm p computed, set C restricted to a 30-scene subset runs (Boot on the filtered frame works; scene filter on the assembled rows). Nothing from that test is a result.

## Definitions implemented (primary.csv)
- Tests: P1 = set N, TRC(f*) - B2(f0); P2 = same on set C; P3N = set N, B2(f*) - B2(f0); P3C = set C; each for Chla and TSS (8 tests); metric iscore.
- p = frozen diff() `p_le0` = (1 + #{bootstrap diff >= 0}) / (2000 + 1), the same p that feeds H15 (alternative diff < 0). Same definition for P3.
- Verdict = frozen H14b rule: CI upper < 0 and infinite share of the first method <= 0.5. Added columns: n_wb_test_data (WB in the test rows), n_wb_labelled_counts (from counts.csv, loose), min20_pass; a set/target below 20 WB gets "descriptive only (< 20 WB)".
- Holm-adjusted p (step-down, over the fixed family of 8; a test that cannot be run enters with p = 1) in primary.csv (holm_p_sensitivity) and holm.csv. Verdicts are unchanged by Holm.
- Secondary 7: setC_on_N.csv = H14, H14b (= P2), P3 on set C after filtering the assembled per-sample rows to the scene_id values of setN_acolite.csv, then a fresh Boot (frozen Boot accepts a filtered frame; documented in the script).
- contrasts.csv: all E1 contrasts x 3 metrics for each existing set on tag loose_random (`--tag strict_random` runs the same for strict).

## Secondary 6 (xproc_r5.py): feasible, implemented
Wrapper calls frozen Ctx, plan_folds, build_task, core, fold_bases, TransportQ (inside core) and replaces only task["P"] by the pool of a second table (set P ACOLITE), with the build_task exclusions (pool WB not in test WB, pool scenes not among scenes of test-WB pairs; leakage assert). Bases f0 and f_aug10, no extras (no oracle, matched-budget, wrong-processor rows). Same seeds as run_task, so B2(f0) rows equal those of the plain C2RCC run. Output pickles in the run.py format under results/relaunch_r4a2/<out>/reps/xproc_loose_random/; `summarize` writes xproc_contrasts.csv: f_aug10 B2 - f0 B2, f* B2 - f0 B2, f* TRC - f0 B2, f* TRC - f* B2 (iscore, cov_wb, width).
Tests: (a) identity: test table = pool table = acolite_input.csv, 1 rep, both targets, 10 tasks: 3032 rows (f0, f_aug10 x B2, TRC, B1, B2_ins) equal the frozen run rows exactly (max abs diff 0.0). (b) cross-table stand-in (Sen2Cor test pairs of the 78 scenes, ACOLITE pool): runs, summarize works (dev numbers not reported). Dev dirs deleted except dev_xproc_v0 (stand-in output, safe to delete).
Note: the cross-processor TRC rows (pool of the other processor) also appear; the prereg names only B2 of f_aug10 vs f0, TRC rows are extra and descriptive.

## Command sequence for the lead after extraction
Pre-step: record hashes (r5_code_hash.txt, plus the other implementer's files) in progress.md; keep PREREG_R5 unedited.
```
cd "C:\Users\Shlok\Downloads\Machine learning\Research paper"
py -3.14 scripts/r5/build_tables.py --sets N,P        # pass-3 ACOLITE rows (assert pass 1-2 rows == acolite_input.csv), counts.csv
py -3.14 scripts/r5/build_tables.py --sets C          # needs results/fullband/c2rcc_pixels.csv; re-run N,P first or together; counts.csv merges per set
type results\relaunch_r4a2\r5_inputs\counts.csv       # check min20_pass per set/target (record the cut-off decision before running)
py -3.14 scripts/r5/run_r5.py --set N                 # asserts code hash; loose + strict run + 2 analyze calls
py -3.14 scripts/r5/run_r5.py --set C
py -3.14 scripts/r5/run_r5.py --set P
py -3.14 scripts/r5/contrasts_r5.py                   # primary.csv, holm.csv, contrasts.csv, setC_on_N.csv, repro_check.csv; exits 2 if H14/H14b do not reproduce
py -3.14 scripts/r5/xproc_r5.py run --test-file results/relaunch_r4a2/r5_inputs/setC_c2rcc.csv --pool-file results/relaunch_r4a2/r5_inputs/setP_acolite.csv --out r5_xproc --reps 20 --jobs 6
py -3.14 scripts/r5/xproc_r5.py summarize --out r5_xproc
py -3.14 scripts/r5/ledger_r5.py                      # appends r5.* keys to ledger_core.csv (idempotent)
```
Run time: one plain run per set is of the order of the R4A2 ACOLITE loose run (20 reps x 5 folds x 2 targets).

## Points where the prereg is ambiguous (not resolved by me)
1. c2rcc_pixels.csv format is not fixed anywhere. build_tables.py assumes columns GLORIA_ID, scene_id, n_valid, c2rcc_B1..B6 (optional isodate). If isodate is absent, lag uses the ACOLITE isodate of the same scene (same time basis as set N); the scene-id timestamp differs from isodate by up to 0.52 h, so a lag threshold of 3 h or 24 h can flip a pair depending on this choice. Please confirm.
2. cv_B3 = 0.0 for set C as for ACOLITE (D-A1), so the strict protocol on set C also uses lag <= 3 h and n_valid = 9 only; n_valid for C2RCC is "valid count of 9" under the C2RCC flag rule (s.4), which differs from the ACOLITE water-pixel count; the loose cut n_valid >= 5 then means different things.
3. s.3 "20 labelled WB" is applied to labelled WB with a loose-valid pair (counts.csv, frozen loader incl. positivity of in situ and satellite bands, which drops pairs); also reported: WB present in the test rows. If the two differ near 20, which one governs is not stated (the script uses counts.csv when present).
4. Set C includes the pairs of the 78 scenes: P2 on all 211 scenes is therefore not new data; the prereg labels it P2 (confirmatory) anyway; secondary 7 is the new-sample view.
5. Strict protocol: s.5.5 says counts only below 20 WB, but run_r5.py runs strict for every set (cheap; analysis reports whatever is there). Strict counts are in counts.csv.
6. Set N status filter: orchestrate rule requires scene status done; s.1 says "status not equal to not_found". build_tables.py uses done and prints the non-done pass-3 statuses; scenes failed after retries are excluded.
7. Holm with a test that cannot run (below 20 WB, flagged descriptive only): the script still counts it in the family of 8 with its own p; whether a descriptive-only test should be dropped from the family (family 7) is not stated.
8. Verdict of P3 uses the frozen inf-share rule on B2(f*) (never infinite in practice); the prereg states the rule only generally.
9. Pool for xproc is set P (78 + N ACOLITE); the prereg says "f_aug10 from the set P pool" (used). Whether test pairs whose own scene is also in the pool are excluded follows build_task (yes, by scene).
