# R5_C2RCC_BUILD (2026-12-22, R5 C2RCC implementer)

VERDICT: READY (bulk run not started; lead starts it after a network check).

## 1. SNAP installation
- Page read: https://step.esa.int/main/download/snap-download/ (SNAP 14.0.0, dated 2026-08-18; page says "All software is published under the GPL-3 license"; LICENSE.txt in the install is GNU GPL v3).
- Installer: https://download.esa.int/step/snap/14.0/installers/esa-snap_sentinel_windows-14.0.0.exe (Sentinel Toolboxes, microwave + optical), 1,121,884,160 bytes (1.04 GB), saved in C:\Users\Shlok\Downloads\snap_installer\ (can be deleted).
- Unattended: `esa-snap_sentinel_windows-14.0.0.exe -q -dir C:\esa-snap` (rc 0, no personal data, no licence dialog). Installed at C:\esa-snap; gpt = C:\esa-snap\bin\gpt.exe. VERSION.txt = 14.0.0.
- gpt.vmoptions: `-Xmx22G` changed to `-Xmx4G`; gpt run with `-q 4 -c 2G`.
- `gpt c2rcc.msi -h` defaults: netSet C2RCC-Nets; salinity 35.0 PSU; temperature 15.0 C; ozone 330 DU; press 1000 hPa; elevation 0 m (fallback when DEM unavailable); demName 'Copernicus 90m Global DEM'; validPixelExpression `B8 > 0 && B8 < 0.1`; outputAsRrs false (set true); useEcmwfAuxData false; thresholdRtosaOOS 0.05; thresholdAcReflecOos 0.1; thresholdCloudTDown865 0.955; TSMfac 1.06, TSMexp 0.942; deriveRwFromPathAndTransmittance false; outputKd true; outputUncertainties true; outputOos false.
- c2rcc_flags names found: Rtosa_OOS, Rtosa_OOR, Rhow_OOR, Cloud_risk, Iop_OOR, Apig/Adet/Agelb/Bpart/Bwit_at_max/min, Rhow_OOS, Kd489_OOR, Kdmin_OOR, Kd489_at_max, Kdmin_at_max, Valid_PE. All three required names exist (no substitute).

## 2. Code (all new under scripts/r5/; src/relaunch/r4a2/ untouched; scripts/fullband untouched)
- scripts/r5/c2rcc_graph.xml: Read -> Resample (B2, Nearest up, First down) -> Subset (WKT site box) -> c2rcc.msi (defaults, outputAsRrs=true, outputKd/outputUncertainties false) -> Write NetCDF4-CF.
- scripts/r5/c2rcc_scene.py: `run_c2rcc(safe, sites_df, work)` returns (status, rows, info); site clusters, 1.5 km box, nearest pixel (<=30 m), 3x3 window as run_scene.py. Columns: GLORIA_ID, scene_id, cluster, snap_version, rrs_source, pix_i/j, dist_m, n_finite, n_valid (of 9), c2rcc_B1..B7 (median Rrs of valid pixels), cv_B3 (NaN), nflag_* per flag, n_flag_bad, status. B8A is not produced by c2rcc.msi (nets use B1-B7). gpt non-zero rc returns a status string starting `gpt_failed`.
- scripts/r5/r5common.py (paths, download copy with Range resume and backoff, guard_r5), build_r5_queue.py, run_pipeline_r5.py (controller), dl_one.py, qa_run.py, qa_compare.py.
- Queue: results/fullband/r5_queue.csv, 211 scenes (127 need_acolite at build time; 126 now, the test scene is done). Columns need_acolite, acolite_done, c2rcc_done, status (fresh/downloading/processing/done/fresh-with-tries/failed), tries.
- Outputs: results/fullband/c2rcc_pixels.csv (C2RCC rows), results/fullband/fullband_pixels.csv (new ACOLITE rows appended, same format), log results/fullband/r5_run_log.txt. For ACOLITE-processed pass-3 scenes the controller also sets the old scene_queue.csv row to done.
- Stop: create results/fullband/STOP_R5 (the old results/fullband/STOP is deliberately left alone, so the old pipeline cannot start by accident).

## 3. Tests
- QA on 2 scenes of passes 1-2: see R5_QA.md (C2RCC/ACOLITE B2-B4 ratios 0.55-0.89, rho 0.90-0.94 pooled; no unit problem; Rrs variable rrs_* used).
- End-to-end controller test on 1 pass-3 scene, 60HVB_2021-11-08T22:06:19 (smallest, 100 MB): ACOLITE rows ok 5/5 (fullband_pixels.csv 416 -> 421 rows), C2RCC rows ok 5/5, all B1-B6 finite, n_valid 9; status done; zip/SAFE/outputs deleted. Only row counts and finiteness were checked; no in situ or label column read.

## 4. Run commands (not started)
```
py -3.14 "C:\Users\Shlok\Downloads\NRDI review paper\tools\jobs.py" start --who R5/lead --name r5-bulk -- py -3.14 "C:\Users\Shlok\Downloads\Machine learning\Research paper\scripts\r5\run_pipeline_r5.py"
```
(check the `--` separator against jobs.py usage; direct form: `py -3.14 scripts\r5\run_pipeline_r5.py`). Resumable: re-running resets in-progress scenes and continues; `--only <scene>` and `--limit-scenes N` available.

## 5. Expected cost
- Per scene: download 0.4 min for 100 MB, 1.5-4 min typical for 550-850 MB (earlier pipeline: 1.4-4.2 min); ACOLITE 2-2.5 min; C2RCC 0.3 min (small) to 2.5 min per scene (QA: 32 s Lake Constance, 152 s coast); expect about 6-9 min per pass-3 scene, about 3-6 min per C2RCC-only scene. Estimate: 126 x ~8 + 78 x ~4.5 = about 22 h wall (download-bound if the link is slow).
- Disk: at most 2 zips (about 1.7 GB) plus one unzipped SAFE (about 1 GB) plus SNAP/ACOLITE output (<1 GB): peak about 4 GB; free 44.9 GB. RAM: gpt tree peak 2.1 GB (inland) to 5.1 GB (coast); the guard needs 4 GB free before each step. Free RAM was 11.6 GB at test time, but if other jobs leave less than about 6 GB, a coastal scene may fail and is retried (3 tries).
- Network: a download tolerates a 60 min outage (resumes with Range) before the scene is re-queued; the loop retries failed scenes in later rounds. Switch to mobile data around 23:00 / VIT drop at 00:15 is survived by this.

## 6. Deviations / notes against PREREG_R5 s.4 (numbered)
1. outputKd and outputUncertainties set false (extra outputs only; no effect on Rrs). Not a parameter in s.4.
2. c2rcc.msi keeps its default demName ('Copernicus 90m Global DEM'), so surface elevation comes from the DEM (needs internet at run time) and the elevation 0 m is only a fallback; s.4 says "elevation 0 m". All other s.4 parameters are the defaults. Decide whether to document this in the paper.
3. Resample upsampling Nearest, downsampling First (SNAP defaults for resampling); flag downsampling First.
4. cv_B3 stored as NaN (run_scene.py does not compute it; acolite_input.csv uses 0.0 by rule D-A1, so the table builder must set cv_B3 = 0.0 as there).
5. B8A is not available from c2rcc.msi; B7 (783 nm) is stored in addition to B1-B6.
6. The C2RCC valid test includes the operator's default validPixelExpression implicitly (invalid pixels are NaN) and the three flags; n_valid is of 9 (QA: one window with 5 because of Cloud_risk).
7. The old STOP file is not used; the R5 controller uses STOP_R5. Old pipeline files (run_pipeline.py, run_scene.py, common.py) unchanged.
8. The controller marks ACOLITE-processed pass-3 scenes done in scene_queue.csv (1 so far: 60HVB_2021-11-08; 126 queued).
