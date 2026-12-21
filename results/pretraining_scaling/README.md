`scaling_table.csv` is transcribed from the table in §7 of `../reports/GATE_B_S1S2_TRACKING_DRIFT_2026-09-29.md`
(same numbers, sorted by training spikes). `ve_all_49M` = variance explained by the final checkpoint on all
49.4 M AL032 spikes; `*_pairs` = cross-day pairs found by pyDANT / UnitMatch on all 12 AL032 sessions when that
network's SLT histogram is added (no ground truth; 95% intervals about ±700 / ±1,000 pairs). `no_slt` = the
trackers without SLT. Per-arm training histories (`ve_val` per cycle) are in each `<arm>/history.json`.
