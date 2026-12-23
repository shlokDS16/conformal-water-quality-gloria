# PREREG_R5 addendum A1: clarifications (lead, 2026-12-22, before any R5 input or outcome was analysed)
Base file PREREG_R5.md (SHA fca7baea...c7df) is unchanged. These items answer the ambiguities listed in
R5_ANALYSIS_BUILD.md; none was informed by an R5 value (no set N or C2RCC table had been built when this was written).
1. lag_h for set C is the value the orchestrate_a2.py rule gives for that GLORIA_ID (same function and time basis as for
   ACOLITE); a pair has the same lag under both processors.
2. cv_B3 = 0 for set C as for ACOLITE (deviation D-A1 carried over). n_valid for C2RCC is the s.4 flag-rule count of 9;
   it is not the ACOLITE water-pixel count. The loose cut n_valid >= 5 is applied as written; the difference is disclosed.
3. The s.3 minimum (20 WB) is counted as labelled WB with at least one loose-valid pair after the frozen loader rules
   (positivity of in situ and satellite bands): counts.csv governs.
4. P2 on set C includes the samples of the 78 scenes, whose labels were used in R4A2 (new processor inputs, old labels).
   It stays primary as a second-processor test; secondary 7 (set C on set N scenes) is the new-sample view; the text says so.
5. Strict is run for every set; it is descriptive; below 20 WB only counts are quoted.
6. Set N uses scenes with status done (orchestrate rule); scenes failed after 3 retries are excluded and counted.
7. A primary test that falls below the minimum (descriptive only) leaves the Holm family; the family size is the number
   of runnable primary tests, stated in R5_RESULTS.md.
8. The frozen infinite-share rule (> 0.5 fails) applies to every method in P1-P3, including B2(f*).
9. Secondary 6 pool = set P ACOLITE pairs; test pairs whose scene is in the pool are excluded by build_task (by scene).
