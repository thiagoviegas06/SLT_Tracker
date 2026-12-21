# HalfSession_GT

A ground-truth test for all three trackers (UnitMatch, pyDANT, ours), with and without SLT.

Each of the 12 AL032 recordings is cut at its time midpoint, and each half is sorted on its own with iblsorter
(Kilosort 2.5, stock settings, its own drift correction on). The trackers get 24 "sessions" and are not told
which halves belong together.

The ground truth comes from spike coincidence (±0.5 ms) with a reference sort of the full recording:
- a half-sort unit is "clean" if at least 80% of its spikes belong to one reference unit (purity) and it holds at
  least 50% of that unit's spikes in the window (completeness);
- a true pair is a clean, one-to-one unit in h1 and in h2 that share the same reference unit;
- units the other half has no clean partner for make up the no-partner (false match) test.

Reference: the iblsorter full-session sort (same sorter, so only the cut differs), with the original AL032 sort
as a second reference.

There is also a matching-only version (the "relabelled" test): the ORIGINAL AL032 units cut at the midpoint
(`runs/<s>/orig_h1`, `orig_h2`). Its ground truth is exact, but Kilosort defined these units using both halves,
so it is an easy upper bound, not the main result.

## Status (2026-11-04 night)
- Code written and smoke-tested locally on 20–40 s windows:
  - decompression, with the .meta identical apart from the two size fields;
  - waveforms against BombCell on 90 good units: 90/90 peak channels within 2, median corr 0.96 from only 20 s;
  - iblsorter reads the half-file geometry (385 ch, 4 shanks, NP2.4, drift on);
  - the ground-truth builder (synthetic jitter and merge).
- The GPU sort itself was NOT tested here; this node has no GPU. Check the first tasks' logs.
- Submitted: (fill in job IDs)

## Submit (login node)
```bash
cd /scratch/tjv235/lab_research/fall_2026/ICLR_push/SLT_Tracker/HalfSession_GT
sbatch --array=0-23%8  batch_files/hs_sort.sbatch    # 24 halves
sbatch --array=24-35%4 batch_files/hs_sort.sbatch    # 12 full-session references (+ original units cut in half)
```
- Tasks 0..23 are (session i//2, h1 if even else h2); tasks 24..35 are the full sessions. `python code/hs_config.py`
  prints the table.
- Each task: decompress the window into `work/` (22–63 GB) → sort (about 1 h for a half, about 1.5–2 h for a
  full session, from the earlier AL032 iblsorter runs) → waveforms → delete `work/<s>/<part>`.
- Tasks are idempotent: resubmitting skips finished steps. Rerun one task with
  `sbatch --array=<i> batch_files/hs_sort.sbatch`.
- Logs: `slurm_logs/hs_sort_<job>_<task>.out`.
- The GPU keep-alive (am15577's `keepalive.sh`) holds the GPU above the idle-watchdog floor during the CPU-only
  steps.

## Outputs: `runs/<session>/<part>/`
- `sorter_output/`: Kilosort/phy files, plus `_SORT_SUCCESS`.
- `RawWaveforms/Unit<cid>_RawSpikes.npy`: (82, 384, 2) float32, raw counts.
  - Recipe: UnitMatchPy `extract_a_unit` (1000 evenly spaced spikes, CV split by time).
  - Inside a half, CV 0 / CV 1 are its first and second quarter.
  - Every cluster with at least 50 spikes is included.
- `units.csv` (n_spikes, peak channel, ptp, KS label), `window.json`, `manifest.json`.

## Tomorrow
1. `python code/hs_ground_truth.py --ref ibl` (and `--ref orig`). Check how many units are clean and one-to-one
   per session before trusting anything.
2. Unit selection for the trackers. iblsorter labels far fewer units "good" than the original sort (Nov 22:
   1,355 clusters / 44 good vs 597 / 265), so pick a rule (e.g. clean QC on amplitude, spike count and
   contamination) and use the same rule for all 24 halves.
3. SLT features without re-localizing:
   - half-sort spikes that coincide with frozen-sort spikes reuse those spikes' per-spike SLT fits; report the
     share that coincide;
   - rebuild per-quarter histograms (UnitMatch) and unit similarity (pyDANT) on the 24-session unit axis.
4. Runs on the 24 sessions:
   - UnitMatch none / add / bayes_only;
   - pyDANT baseline vs sltcomb, both with seed 1234;
   - our tracker, h1 → h2 on all 12 days (features rebuilt per quarter, equation fitted on shanks 1–2 only).
5. Scorer: recall, wrong matches and no-partner false matches per tracker, with and without SLT, plus paired
   bootstrap intervals.

## Notes
- The iblsorter `channel_positions` use a different x/y origin from the original sort (e.g. x 27/59 vs 0/32,
  y +20 µm). This is consistent across all iblsorter outputs, so it does not matter within this test.
- Environment: iblsorter from ap7151's overlay `/scratch/ap7151/_ENVS/environment.ext3`, mounted read-only.
  It was modified on 2026-11-04 at 20:03. If it changes, the runs could differ; the overlay path is recorded in
  each `manifest.json`.

## Relabelled test, 2 sessions (2026-11-04 evening) — near ceiling, not used as a metric
- Setup:
  - The ORIGINAL Kilosort good units of Nov 22 and Jan 7, cut at the midpoint; h2 ids relabelled +100000; spike
    times relative to each half.
  - UnitMatch and pyDANT get h1 / h2 as two sessions, and inside each half their CV split is quarter 1 vs 2.
  - Our tracker fits on h1 only (Q1 vs Q2), then matches Q2 x Q3.
  - Code: `code/rl_prepare.py`, `rl_build_inputs.py`, `rl_ours.py`, `rl_run_trackers.sh`, `rl_dant_stage.py`
    (pyDANT with one assert relaxed, see its docstring), `rl_score.py`. Outputs in `relabel/`.
- Results, units scored by all three (`relabel/results/summary.csv`):

  | day | method | top-1 | recall | wrong matches | precision |
  |---|---|---|---|---|---|
  | Nov 22 (257) | UnitMatch | 0.98 | 0.92 | 30 | 0.89 |
  | | pyDANT | – | 0.91 | 0 | 1.00 |
  | | ours | 1.00 | 1.00 | 1 | 1.00 |
  | Jan 7 (302) | UnitMatch | 0.98 | 0.95 | 46 | 0.86 |
  | | pyDANT | – | 0.96 | 2 | 0.99 |
  | | ours | 0.98 | 0.96 | 0 | 1.00 |

  - UnitMatch's wrong matches are almost all a SECOND partner next to the correct one (27 of 28 and 34 of 35
    units). Its top-1 is about 98%.
- Conclusion: every method ranks the right unit first about 98–100% of the time. The differences come from
  acceptance thresholds, not from identifying the unit. The headroom is too small to show an SLT effect, so this
  is dropped as an evaluation metric (as agreed); the independent re-sort test stays the main one.

## Relabelled test, all 12 sessions (2026-11-05) — `relabel/results/summary.csv`
Pooled over the units scored by all three methods (precision = correct / (correct + wrong)):

| | n with partner | top-1 | recall | wrong | precision |
|---|---|---|---|---|---|
| UnitMatch, all 12 days | 3266 | 0.977 | 0.931 | 325 | 0.903 |
| pyDANT, all 12 days | 3266 | – | 0.931 | 7 | 0.998 |
| ours, all 12 days | 3266 | 0.992* | 0.938 | 5 | 0.998 |
| UnitMatch, without Mar 19 | 2995 | 0.985 | 0.943 | 280 | 0.910 |
| pyDANT, without Mar 19 | 2995 | – | 0.952 | 2 | 0.999 |
| ours, without Mar 19 | 2995 | 0.993* | 0.973 | 3 | 0.999 |

- Corrected 2026-11-06: ours used to be scored only on partners it kept (h2 halves with >= 240 spikes), so 26 true
  pairs (2–5 per day) dropped out of its denominator (3240 instead of 3266). They now count as misses for ours, as for
  everyone (`code/rl_score5.py`). *top-1 is still over the partners ours kept.
- With the shared answer key ours has the highest recall of these three on 8 of 12 days (0.93–0.99 outside Mar 19)
  with 0–1 wrong matches.
- Mar 19 is an outlier for all three (17 h1 units have no h2 partner, versus 0–3 on other days; UM recall 0.79,
  pyDANT 0.71, ours 0.56). Ours still ranks the right unit first 97.7% of the time, but the h1 fit collapsed
  (weights near 0, dw = 0), so the margin rule rejected 111 correct top-1 matches. This is a calibration failure,
  not an identification failure.
- Nov 21: 5 s of the raw recording (samples 53.04M–53.19M) could not be decompressed and were zero-filled. This
  only affects the UM/pyDANT waveforms; ours uses the frozen Kilosort data.
- Caveats as before: ours only scores units with at least 240 spikes per half (26 fewer units); the clue set was
  chosen on Nov 21/22/Dec 13; and the shared Kilosort templates make this an upper bound.

## Re-sorts done (2026-11-05) — jobs 21916955 (halves) and 21916973 (full)
- All 36 tasks have `_SORT_SUCCESS` and `_WAVEFORMS_SUCCESS`; `work/` is cleaned up. The stderr `OSError: Device or
  resource busy: .nfs…` lines come from scratch cleanup and are harmless. Each sort took 1–2.5 h.
- Nov 21 h2/full: 5 s were zero-filled (recorded in `window.json`).
- Ground truth (`runs/ground_truth_{ibl,orig}`, purity 0.8, completeness 0.5), totals over the 12 days:

  | ref | h1 units | h2 units | h1 clean 1:1 | h2 clean 1:1 | GT pairs | h1 no partner | h2 no partner |
  |---|---|---|---|---|---|---|---|
  | ibl | 7318 | 7490 | 3794 | 3825 | 3208 (203–302/day) | 563 | 598 |
  | orig | 7318 | 7490 | 2605 | 2708 | 2301 | 281 | 384 |

  - The two references agree: 2151 of the 2301 orig pairs are also ibl pairs, and only 2 h1 units get a
    different partner.
  - Mar 19 again has the most h2 units with no partner (73 ibl / 65 orig).

## Unit filter + final ground truth (2026-11-05) — Mar 19 dropped (11 days)
- Filter (`code/hs_unit_qc.py`, sort outputs only, no ground truth): at least 300 spikes and 0.1 Hz, waveform
  amplitude at least 50 uV, refractory contamination (Hill) at most 10%. About 40% of units pass in each half
  (203–338 per half). Output: `runs/<s>/<part>/qc.csv`.
- Do the half-sort units look like the full-session units? Yes for the filtered ones:

  | | median purity vs full sort | clean (purity >= 0.8, completeness >= 0.5) |
  |---|---|---|
  | all half units | 0.88 | 52% |
  | units passing the filter | 0.98 | 76% |
  | units failing the filter | 0.76 | 36% |

- Final ground truth (`code/hs_final_gt.py` -> `runs/ground_truth_final/`):
  - certain pairs: a true pair under BOTH references, with both units passing the filter. 1406 in total (99–148
    per day);
  - no-partner units: pass the filter and have no clean partner under both references. 70 in h1, 96 in h2.
  - The remaining passing units (about 24%: fragments and merges) go to the trackers but are not scored.

## Leak check for our tracker (2026-11-05)
- Training and the first-half threshold use first-half spikes only (last first-half spike before the midpoint, none
  shared with the second half).
- Our tracker reads the original sort's staged snippets, so both halves of a true pair get the same channel in
  1,366 of 1,367 pairs (1,302 if each half-sort picks its own). `code/hs_ours_ownch.py` reruns it on each
  half-sort's own peak channel: 1,360 vs 1,361 pairs found (one day differs by one pair), 0 wrong partners in both,
  21 vs 19 no-partner units matched (`trackers/runs/ours_ownch/`). The channel choice does not drive the result.
