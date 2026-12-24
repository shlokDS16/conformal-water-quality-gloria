# relaunch: Sentinel-2 ACOLITE match-up test and preregistered replication (release v2.1.0)

Code, preregistration and derived results for "Atmospheric correction residuals in model training versus
conformal calibration for Sentinel-2 water-quality prediction intervals" (S. K. Goenka, G. Khekare;
manuscript prepared for Remote Sensing of Environment). Date: 2026-12-23. Release v2.0.0 (2026-12-22) held the
confirmatory ACOLITE test; v2.1.0 adds the replication R5 (section "Replication R5" below).

## Content

| Folder or file | Content |
|---|---|
| `preregistration/` | `PREREG_R4_A2.md` (frozen 2026-12-22 before any ACOLITE analysis), `G1_DECISION.md`, `G2_DECISION.md` (exploratory grids E1 to E3), `EXPL_E4_ADDENDUM.md` (grid E4, written before E4 was computed), `R4A2_BUILD.md`, `tuned_params.json`, `code_hash.txt`, `SHA256SUMS.txt`. Check with `sha256sum -c SHA256SUMS.txt`. |
| `scripts/fullband/` | queue of Sentinel-2 scenes, ACOLITE run and extraction of the 3 x 3 pixel window per match-up, ACOLITE input table, orchestration of the confirmatory run. |
| `scripts/relaunch/` | scene extraction and ACOLITE (`scene_acolite.py`), flow counts, site coordinates, scene maps, exploratory analyses E1 to E4, figure scripts (`figs/`), table builders, `check_numbers.py` (manuscript numbers against the ledger), `integrity_scan.py` (text-layer check of the built PDF and DOCX for hidden or replaced characters). |
| `../src/relaunch/` | analysis modules imported by the scripts. `r4a2/` is the frozen confirmatory code (digest in `preregistration/code_hash.txt`). The scripts also import `src/config.py`, `src/conformal`, `src/models` of this repository. |
| `results/ledger_core.csv` | results ledger: one row per quoted number (`key, est, lo, hi, n_reps, verdict, p`), 8,562 keys (3,442 of v2.0.0 plus 5,120 of R5). |
| `results/arms/` | per-arm result CSVs (summary, paired contrasts, hypotheses, decomposition, per-region, per-tercile, selection, d_KS): `acolite_loose_random`, `acolite_strict_random`, `acolite_loose_region`, `acolite_loose_contrib` (ACOLITE, confirmatory) and `aquacorr_acolite` (three-band replicate, aggregated only). |
| `results/exploratory/` | exploratory grids E1 to E4 (post hoc, descriptive). |
| `results/figdata/` | `flow_counts.csv` (pair flow of Table 1 and Fig. 2) and `site_coords.csv`. |
| `results/acolite_pixel_table.csv.gz` | ACOLITE pixel table: 332 match-up pairs of the 78 confirmatory scenes (band medians, flags, geometry, window statistics). |
| `results/acolite_input_332pairs.csv` | the ACOLITE input table read by the frozen loader (`acolite_B1` to `acolite_B6`, `n_valid`, `lag_h`, `scene_id`). |
| `results/pair_table_acolite.csv.gz` | pair table of satellite and in situ spectra (280 pairs with positive values in all bands; GLORIA values and labels, ACOLITE satellite values). |
| `results/pair_table_v0_sen2cor_insitu.csv` | in situ side of the pairs and the Sen2Cor development values; read by the frozen loader (`PAIRS`). |
| `results/confirmatory_scenes_78.csv` | the 78 confirmatory scenes (queue passes 1 and 2) with Sentinel-2 L1C product name and Copernicus product identifier. |
| `results/tuned_params.json`, `results/code_hash.txt` | copies of the frozen tuning and code digest. |

Not included: Sentinel-2 L1C products, ACOLITE output (NetCDF, GeoTIFF), per-sample pickles, logs,
the raw GLORIA files, and any row-level AquaCorr-Global data (cited, not redistributed).

## Reproduce

The scripts were written for the project layout (`results/`, `src/`, `data/processed/` beside `scripts/`);
they locate the project root from their own path. To rerun, place the folders as follows: `relaunch/scripts/*`
to `scripts/`, `src/relaunch` stays in `src/`, `relaunch/results/pair_table_v0_sen2cor_insitu.csv` to
`results/relaunch_pilot_v0/pair_table_v0.csv`, `relaunch/results/acolite_input_332pairs.csv` to
`results/fullband/acolite_input.csv`. Build `data/processed/gloria.parquet` from the raw GLORIA files
(`python -m src.data.build_all`, see the top-level README). Use Python 3.14.3 for the analysis
(ACOLITE ran in Python 3.12, commit dc1aff33) and the commands of `preregistration/R4A2_BUILD.md`, Section 7,
with `FILE` set to `results/fullband/acolite_input.csv`:

```
python -c "from src.relaunch.r4a2.run import main; main()" --input acolite --acolite-file FILE --protocol loose  --scheme random --reps 20 --jobs 6 --out acolite
python -c "from src.relaunch.r4a2.run import main; main()" --input acolite --acolite-file FILE --protocol strict --scheme random --reps 20 --jobs 6 --out acolite
python -c "from src.relaunch.r4a2.run import main; main()" --input acolite --acolite-file FILE --protocol loose  --scheme region  --reps 5 --jobs 6 --out acolite
python -c "from src.relaunch.r4a2.run import main; main()" --input acolite --acolite-file FILE --protocol loose  --scheme contrib --reps 5 --jobs 6 --out acolite
python -c "from src.relaunch.r4a2.analyze import main; main()" --out acolite --tag loose_random --input acolite --protocol loose --acolite-file FILE
python -c "from src.relaunch.r4a2.run import main; main()" --input aquacorr --pool-input acolite --acolite-file FILE --reps 20 --jobs 5 --out aquacorr_acolite
python -c "from src.relaunch.r4a2.analyze import main; main()" --out aquacorr_acolite --tag aquacorr
```

(repeat `analyze` with `--tag strict_random --protocol strict`, and with `--tag loose_region` and `--tag loose_contrib`).
The AquaCorr-Global record must be downloaded from its own record (https://doi.org/10.5281/zenodo.21927415)
for the replicate. Seeds are fixed in the code (seed = 1000 rep + 10 fold + target id). The ACOLITE
extraction needs a Copernicus Data Space account; the scripts read its credentials from the operating-system
keyring (service `cdse`) at run time, and no credential is stored in any file.

## Replication R5 (added in v2.1.0)

A second internal preregistration (`preregistration/PREREG_R5.md`, SHA-256 fca7baea...c7df, frozen before any R5
input was analysed; clarifications `PREREG_R5_A1.md`, 88034c6e...b48eb68d) tests the training-side finding on data not
analysed before, with the frozen code above (digest unchanged): set N, ACOLITE on the 133 pass-3 scenes; set C, C2RCC
(ESA SNAP 14.0.0, `c2rcc.msi`, defaults recorded in `preregistration/R5_C2RCC_BUILD.md`) on all 211 scenes; set P,
the 78 scenes plus set N (secondary). Results, decision first: `preregistration/R5_RESULTS.md`.

| Folder or file | Content |
|---|---|
| `preregistration/PREREG_R5*.md`, `*.sha256`, `R5_ANALYSIS_BUILD.md`, `R5_QA.md`, `R5_C2RCC_BUILD.md`, `r5_code_hash.txt`, `r5_prerun_hashes.txt` | replication preregistration, addendum, build notes, C2RCC QA (satellite against satellite only), hashes of every R5 file recorded before the first analysis call |
| `scripts/r5/` | download and processing controller, C2RCC graph (`c2rcc_graph.xml`) and scene runner, table builder (`build_tables.py`), frozen-command runner (`run_r5.py`), primary tests and Holm column (`contrasts_r5.py`), cross-processor wrapper (`xproc_r5.py`), ledger writer (`ledger_r5.py`), results table (`r5_table.py`) |
| `results/r5/inputs/` | input tables of sets N, P (ACOLITE) and C (C2RCC) in the frozen loader format, and `counts.csv` (water bodies per set, protocol and target) |
| `results/r5/c2rcc_pixel_table.csv` | C2RCC pixel table of the 782 match-up pairs (3 x 3 median Rrs B1 to B6, valid count) |
| `results/r5/replication_scenes_211.csv` | all 211 scenes with L1C product name, product identifier, queue pass and status |
| `results/r5/arms/` | per-set result CSVs of the frozen analysis (loose and strict) |
| `results/r5/analysis/` | `primary.csv` (8 primary tests), `holm.csv`, `contrasts.csv`, `setC_on_N.csv`, `repro_check.csv`, `r5_results_table.md` |
| `results/r5/xproc/xproc_contrasts.csv` | secondary analysis 6 (ACOLITE residual pool, C2RCC test inputs) |
| `results/ledger_r5.csv` | the `r5.*` and `r5_<set>.*` keys (also appended to `results/ledger_core.csv`, now 8,562 keys) |

Commands (after the folder layout of "Reproduce"): `py -3.14 scripts/r5/build_tables.py --sets N,P,C`, then
`run_r5.py --set N|C|P`, `contrasts_r5.py`, `xproc_r5.py run ... && xproc_r5.py summarize --out r5_xproc`,
`ledger_r5.py`, `r5_table.py` (full arguments in `preregistration/R5_ANALYSIS_BUILD.md`). C2RCC needs ESA SNAP
14.0.0 (`gpt`); the downloads use the same keyring credentials as above.

## Manuscript numbers and ledger keys

Every number in the manuscript is tied to a key of `results/ledger_core.csv` by a `% key:` comment in the
LaTeX source; `scripts/relaunch/check_numbers.py` compares each number with `est`, `lo`, `hi` or `n_reps`
at the printed precision. Key families:

| Key prefix | Meaning |
|---|---|
| `acolite_loose.<target>.<model>...`, `acolite_strict.<target>...` | confirmatory arms (loose and strict match-up protocol) for `Chla` and `TSS`: coverage (`cov_wb`), interval score (`iscore`), width, hypotheses H1 to H16, verdicts |
| `aquacorr.<target>...` | three-band AquaCorr-Global replicate |
| `a4.<target>...` | diagnostic of assumption A4 (residual norm and band residuals against the label) |
| `expl.E1` to `expl.E4` | exploratory grids (post hoc) |
| `dev_sen2cor_*` | Sen2Cor development results, shown for transparency, not confirmatory |
| `r5.primary`, `r5.holm`, `r5.contrast`, `r5.setC_on_N`, `r5.xproc`, `r5.counts`, `r5.repro`, `r5_<N|C|P>[_strict].<target>...` | replication R5: primary tests, Holm column, contrasts, secondary analyses, counts, reproduction check, per-set arms |
| `flow:<step>.<column>` | counts from `results/figdata/flow_counts.csv` (scenes, pairs, water bodies per step) |

The digests quoted in Supplementary Table S1 are those of `PREREG_R4_A2.md` (589b4714...), `tuned_params.json`
(07e77fc4...) and `code_hash.txt` (code digest 254314141a9c75c5e414dc86d84229e3179404ae896b2d75f4f7813184643c53).

## Licences

Code: MIT (`../LICENSE`). Derived tables: CC BY 4.0 (they carry GLORIA sample identifiers and values;
GLORIA is CC BY 4.0, https://doi.org/10.1594/PANGAEA.948492). Sentinel-2 data: Copernicus data licence.
AquaCorr-Global: CC BY 4.0, cited and not redistributed.
