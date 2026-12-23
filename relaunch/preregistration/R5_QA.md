# R5_QA: C2RCC against ACOLITE on the same pixels (satellite against satellite only)

Written 2026-12-22 by the R5 C2RCC implementer. No in situ value and no label was read, compared or used; no interval, coverage or error was computed.
Code: scripts/r5/c2rcc_scene.py, scripts/r5/qa_run.py, scripts/r5/qa_compare.py. Raw output: results/r5_qa/ (c2rcc_32TNT.csv, c2rcc_31UCR.csv, qa_compare_out.txt).
Only GLORIA_ID, Latitude, Longitude and scene_id were read from pair_table_v0.csv (site coordinates for pixel selection).

## Setup
- SNAP 14.0.0 (Sentinel Toolboxes installer, optical toolbox with c2rcc.msi), `gpt` heap -Xmx4G, `-q 4 -c 2G`.
- Scenes (both pass 1-2, re-downloaded from CDSE): 32TNT 2020-09-03 (Lake Constance, inland, 42 pairs, 1 cluster) and 31UCR 2017-04-29 (English Channel coast, 7 pairs).
- C2RCC values: median over valid pixels of the 3x3 window (n_valid of 9). ACOLITE values: `Rrs_B*_m3w` (water-pixel median, the column used for acolite_input.csv).
- Variable used: `rrs_B*` written by c2rcc.msi with outputAsRrs=true (rrs_source = rrs_B3 in all rows), so no division by pi was applied.
- Flags found in this version: Rtosa_OOS, Rtosa_OOR, Rhow_OOR, Cloud_risk (all four documented names exist; no substitution). Valid: Rtosa_OOS, Rhow_OOR, Cloud_risk all unset and Rrs B1-B6 finite and > 0. The default validPixelExpression acts inside the operator (invalid pixels are NaN; flag Valid_PE is set on all valid pixels).

## Per-band ratio and rank correlation (C2RCC / ACOLITE, same rows)
| scene | band | n pairs | median C2RCC/ACOLITE | IQR of ratio | Spearman rho | median C2RCC | median ACOLITE |
|---|---|---|---|---|---|---|---|
| 31UCR_2017-04-29T10:56:51 | B1 | 7 | 0.402 | 0.38-0.42 | 0.536 | 0.00358 | 0.00891 |
| 31UCR_2017-04-29T10:56:51 | B2 | 7 | 0.660 | 0.60-0.68 | 0.714 | 0.00527 | 0.00829 |
| 31UCR_2017-04-29T10:56:51 | B3 | 7 | 0.722 | 0.69-0.78 | 0.857 | 0.00707 | 0.00972 |
| 31UCR_2017-04-29T10:56:51 | B4 | 7 | 0.542 | 0.53-0.62 | 0.893 | 0.00191 | 0.00324 |
| 31UCR_2017-04-29T10:56:51 | B5 | 7 | 0.442 | 0.40-0.50 | 0.893 | 0.00123 | 0.00248 |
| 31UCR_2017-04-29T10:56:51 | B6 | 7 | 0.170 | 0.14-0.19 | 0.714 | 0.00033 | 0.00189 |
| 32TNT_2020-09-03T10:15:59 | B1 | 42 | 0.762 | 0.73-0.83 | 0.928 | 0.00657 | 0.00848 |
| 32TNT_2020-09-03T10:15:59 | B2 | 42 | 0.888 | 0.85-0.94 | 0.937 | 0.00915 | 0.01062 |
| 32TNT_2020-09-03T10:15:59 | B3 | 42 | 0.804 | 0.72-0.90 | 0.923 | 0.00910 | 0.01124 |
| 32TNT_2020-09-03T10:15:59 | B4 | 42 | 0.553 | 0.50-0.61 | 0.909 | 0.00158 | 0.00286 |
| 32TNT_2020-09-03T10:15:59 | B5 | 42 | 0.481 | 0.43-0.56 | 0.763 | 0.00096 | 0.00195 |
| 32TNT_2020-09-03T10:15:59 | B6 | 42 | 0.157 | 0.12-0.20 | 0.109 | 0.00026 | 0.00166 |
| all | B1 | 49 | 0.755 | 0.71-0.81 | 0.577 | 0.00619 | 0.00874 |
| all | B2 | 49 | 0.871 | 0.83-0.93 | 0.902 | 0.00869 | 0.01022 |
| all | B3 | 49 | 0.800 | 0.71-0.88 | 0.941 | 0.00876 | 0.01107 |
| all | B4 | 49 | 0.552 | 0.50-0.61 | 0.911 | 0.00160 | 0.00288 |
| all | B5 | 49 | 0.467 | 0.41-0.55 | 0.798 | 0.00098 | 0.00198 |
| all | B6 | 49 | 0.159 | 0.13-0.20 | 0.267 | 0.00027 | 0.00168 |

## n_valid and flags
- C2RCC n_valid of 9: 32TNT 41 rows with 9 and 1 row with 5 (4 pixels Cloud_risk); 31UCR 7 rows with 9. ACOLITE n_valid: 9 in all 49 rows. No row with n_valid = 0. Rtosa_OOS and Rhow_OOR counts are 0 in both scenes; Cloud_risk 4 pixels (one window, 32TNT).
- Merge: 49 of 49 rows matched.

## Units check (required if ratio outside 0.3-3 in B2-B4)
- B2-B4 median ratios 0.55 to 0.89 (pooled: 0.871, 0.800, 0.552), all inside 0.3-3, so no unit problem. A pi factor would give ratios near 0.3 or 3. The variables are rrs_* (Rrs), confirmed in the output.
- Observations (not a defect): C2RCC is lower than ACOLITE at all bands; the gap grows to the red edge (B5 0.47, B6 0.16 pooled), as expected when ACOLITE DSF leaves a positive residual at 704-740 nm over dark water. Rank agreement is high for B2-B4 (pooled rho 0.90-0.94), lower for B1 (0.58) and B6 (0.27; 32TNT 0.11, values near zero).

## Runtime and memory (single scene, per run, laptop)
- 32TNT: 1 gpt run, wall 32 s, peak RAM of the process tree 2.08 GB.
- 31UCR: 1 gpt run, wall 152 s, peak RAM 5.09 GB (JVM -Xmx4G plus python); the guard in the controller (4 GB free RAM) is therefore tight for a heavy scene; the controller runs ACOLITE and C2RCC one after the other, never together.
- SNAP output (NetCDF4-CF subset) is a few hundred MB at most and is deleted after extraction.
