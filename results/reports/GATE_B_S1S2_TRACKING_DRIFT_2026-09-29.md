# Gate B, two-session tracking and drift consistency

2026-09-28 → 29. Follows [GATE_A_S1TIME_2026-09-28.md](GATE_A_S1TIME_2026-09-28.md) and [SITE_DESCRIPTOR_LOCALIZATION_CHECKS_2026-09-28.md](SITE_DESCRIPTOR_LOCALIZATION_CHECKS_2026-09-28.md). Plan: [NEXT_MODEL_ACTION.md](../../NEXT_MODEL_ACTION.md). Interactive page with every number below: https://claude.ai/artifact/8pvs2L4dJhrquowyBoSKwF (private; built by `code/export_expB_viewer_data.py`, `code/export_tracking_viewer_data.py`, `code/build_expB_viewer.py`).

**Status:** complete, all six networks × 3 seeds. Searched-selector seed 1's chunk-0 task was cancelled at the 1 h limit on the slow node cs609 (array 18766915, task 0). It was rerun as job 18771985 (8 min, VE 0.788).

## 1. Gate B: codebook learning (Experiment B)

SLURM array 18733774: 6 tasks, 12/12 cycles each, 0 restarts. Dominant-source codebook updates at mother cone 35° and 50°, seeds 1–3; the frozen baseline is `s1time_search_s{1,2,3}`. Provenance (split, dictionary, channel lookup, validation rows, pinned source, cfg) is identical across all nine runs; only `teach` and `cone_deg` differ.

Independent scoring (`code/score_gate_a.py`, 20,000 fresh validation spikes, seed 1; `runs/gate_b_s1time/`):

| Arm | VE, final checkpoint | VE, `best.pt` | Effective atoms | Bank eff. rank (start 2.33) | Updates accepted |
|---|---|---|---|---|---|
| frozen | 0.7875 ± 0.0010 | 0.7878 ± 0.0004 | 15.71 | 2.33 | 0 |
| dominant, cone 35° | 0.7877 ± 0.0011 | 0.7888 ± 0.0012 | 15.40 | 2.18 / 2.43 / 2.47 | 5 / 11 / 12 |
| dominant, cone 50° | 0.7883 ± 0.0002 | 0.7897 ± 0.0007 | 15.64 | 2.67 / 2.78 / 2.74 | 8 / 10 / 8 |

- `best.pt` is chosen on the seed-0 validation rows, so its VE is optimistic; the final checkpoint is the fair comparison. Both learning rules sit within the frozen arm's seed spread.
- **What changes in the bank:** only the five up-first atoms (0–4) move (cosine to their starting atom as low as 0.44 at 35°, ≥ 0.67 at 50°); the eleven trough-first atoms stay ≥ 0.90. At 35° the cone is binding (40–60% of atoms clamped at its edge) and atoms 0, 1, 3 and 4 acquire a sharp pre-peak dip; 1–2 compound atoms appear transiently. At 50° the up-first group separates from the trough-first group (effective rank 2.67–2.78, mean |cos| 0.68–0.70) with no compound atoms. Atom use shifts towards atoms 0–4.
- **Fingerprint** (`diag_descriptor_time.py --arms ...`, 200 spikes per unit, early vs late block): atom-histogram top-1 all 0.55–0.59 (frozen), 0.48–0.53 (35°), 0.53–0.58 (50°). Atom+lag shows no consistent difference.
- **Within-day localization:** dominant-source depth MAD 5.5–6.4 µm in every arm; the per-unit distributions overlap completely across the nine networks.

**Gate B decision: null. Keep the frozen bank.** This replicates the collaborator's exp 41 on AL032 at M=16.

## 2. Two-session tracking, 2019-11-21 → 2019-11-22

User decision (2026-09-28): test tracking on sessions 1–2 only, not all 12.

**Inputs.** Networks: the searched selector (`s1time_search_s*`, frozen session-1 bank) and its matched control (`s1time_deployed_s*`, learned atom and per-atom lag, same data and budget), relocalized over chunks 0–1 of 12. Those chunks cover pooled rows 0..8,228,581, and sessions 1–2 are rows 0..6,446,491 (ksjoin boundaries), so every session-1/2 unit has its complete spike train. Batch file: `batch_files/run_sltnn_s1s2.sbatch`, array 18766915. The submitted feature is the 12-session network `nn4_al032_frozen`, whose parts already existed.

`run_sltnn_al032.py` now loads the pinned NN4 source recorded in each checkpoint's provenance (`vendor/nn4_v4_43c256bc4b42`). The collaborator's live `v4_model.py` and `sltnn/decoder.py` had drifted from it again by 2026-09-28. Smoke test: VE 0.787 on the first 3,000 session-1 spikes, matching Gate A.

**Pipeline** (`DANT/dant_al032/batch_files/run_s1s2_arms.sh`):
- codebook sidecar (`code/write_codebook_sidecar.py`);
- `join_multipole_to_units.py --allow-incomplete`;
- `build_multipole_slt_similarity.py`, which produces the UnitMatch npz;
- `export_wgtsqrt_fisherz.py`, which produces the pyDANT matrix with the validated recipe from `export_dominant_matrices.py`;
- `make_dant_subset.py`, which cuts the inputs to the 544 session-1/2 units (`data/al032_s1s2`; units 0..543 of the frozen axis);
- pyDANT (`run_dant_al032.py`, settings identical to the NN hybrid except `slt_similarity_path`);
- UnitMatch (`run_unitmatch_al032_sltnn.py --days` for the two sessions, `--slt-mode add`; the driver now accepts a leading subset of sessions);
- `eval_s1s2_tracking.py`.

**Scoring.**
- Pairs are session-1/session-2 units in the same pyDANT cluster or UnitMatch unique ID (intermediate tier).
- 95% intervals come from 2,000 resamples of session-1 units.
- ISICorr is the method-neutral check (`kilosort/unitmatch_al032/runs/al032_all12/functional_scores.npz`).
- The AUC compares matched pairs with unmatched same-shank pairs within 100 µm (5,671 candidate pairs).

| Tracker | SLT feature from | Pairs [95% CI] | ISICorr median | ISICorr AUC | pyDANT SLT weight, shanks 0–3 |
|---|---|---|---|---|---|
| pyDANT | none | 123 [107, 139] | 0.962 | 0.943 | – |
| pyDANT | submitted 12-session net | 132 [116, 149] | 0.962 | 0.940 | 0.26 / 0.13 / 0.22 / 0.17 |
| pyDANT | searched selector s1 / s2 / s3 | 131 / 131 / 131 | 0.961 / 0.961 / 0.962 | 0.944 / 0.944 / 0.946 | 0.24 / 0.11 / 0.21 / 0.19 (s1) |
| pyDANT | matched control s1 / s2 / s3 | 122 / 127 / 125 | 0.959 / 0.956 / 0.962 | 0.946 / 0.944 / 0.949 | 0.19 / 0.12 / 0.18 / 0.12 (s1) |
| UnitMatch | none | 140 [123, 158] | 0.950 | 0.909 | – |
| UnitMatch | submitted 12-session net | 156 [140, 172] | 0.955 | 0.921 | – |
| UnitMatch | searched selector s1 / s2 / s3 | 157 / 162 / 161 | 0.953 / 0.950 / 0.951 | 0.919 / 0.911 / 0.914 | – |
| UnitMatch | matched control s1 / s2 / s3 | 160 / 163 / 166 | 0.950 / 0.954 / 0.952 | 0.913 / 0.911 / 0.906 | – |

Reading:
- **The new networks do not improve tracking over the submitted feature.**
  - pyDANT: the searched selector gives 131 pairs for every seed vs 132 (−1, CI [−10, +8] or [−11, +9]).
  - UnitMatch: +1 / +6 / +5 (every CI includes 0). For seed 2, the 12 gained pairs have lower ISICorr (median 0.754) than the 6 lost (0.867).
- **The searched selector is very reproducible across seeds.** Its three pyDANT matrices differ (off-diagonal r 0.9966, mean |diff| 0.028), yet seeds 1 and 2 give the identical 131 pairs and seed 3 differs by one. The control's seeds spread 122–127, echoing Gate A's ~10× cycle-to-cycle stability.
- **Searched selector vs matched control.**
  - pyDANT: a small, consistent lean towards the searched selector (131 ×3 vs 122 / 127 / 125; mean +6.3), inside every arm's interval. pyDANT also gives the searched selector's histogram slightly more weight.
  - UnitMatch: none (mean 160.0 vs 163.0).
- **The SLT feature itself.**
  - UnitMatch: every SLT histogram helps (+16 to +26 pairs over plain UnitMatch, every interval above zero; for the submitted feature, gained pairs have ISICorr 0.968 and lost pairs 0.805).
  - pyDANT: the gain is small (−1 to +9) and never clearly above noise.
- **Over two sessions UnitMatch finds more pairs than pyDANT, but pyDANT's are of higher quality** (AUC 0.94 vs 0.91). The 12-session vanilla pyDANT run links 173 session-1 → session-2 pairs; the two-session runs recover 118–141 of them.
- **Caveats.**
  - A one-day gap is the easiest case: waveform shape carries 70–87% of pyDANT's weight.
  - The new networks were trained on the first 80% of 2019-11-21, so session-1 histograms partly use training spikes; session 2 is unseen.
  - One network trained on 80% of one session reproduces what the 12-session network gives these trackers, which supports a less transductive setup, although it is not an improvement.

## 3. Drift estimation by localizer

**Per-spike depth table:** `code/build_s1s2_spike_depths.py` → `runs/drift_s1s2/{base,nn_*}.npz`. It covers all 6,446,492 good-unit spikes of sessions 1–2 with unit, time, shank and depth from each estimator:
- a waveform ptp² centroid over the same 10 staged slots;
- the Kilosort / IBL `ks/ibl_format/spikes.depths.npy`, aligned row for row (cluster and sample checked);
- each network's dominant source and barycentre.

Evaluation: `code/drift_eval_s1s2.py` → `runs/drift_s1s2/drift_eval.json`, 50 unit splits.

**Within-session drift** (20 s bins; unit-anchored median residuals; Kilosort unit identity as the anchor).
- Every estimator reports a drift trace with SD 0.0–0.4 µm.
- Split-half agreement is weak: r 0.35–0.66 for the centroid and Kilosort, below 0.45 for every network estimate.
- One half's drift explains about 0% of the other half's depth wander.
- **There is no measurable within-session drift in these sessions**, so this test cannot rank localizers here.
- The networks' dominant-source traces are near zero by construction: positions snap to discrete sites, and per-bin medians do not move.

**Day-1 → day-2 offset** per shank, on the 89 pairs linked by *both* vanilla pyDANT and plain UnitMatch (neither uses SLT or these depths): the offset is fit on half the pairs and scored as depth residual RMS on the other half.

| Localizer | Held-out residual RMS (µm) [95% CI] | Offset, shanks 0–3 (µm) |
|---|---|---|
| Kilosort / IBL spike depth | **3.07** [2.49, 3.49] | +2.9 / +4.1 / +5.1 / +4.6 |
| matched control, barycentre (s2 / s3 / s1) | 3.77 / 3.94 / 4.97 | |
| submitted 12-session net, barycentre | 4.33 [3.55, 5.19] | +3.2 / +6.8 / +3.9 / +3.6 |
| matched control, dominant (s3 / s2 / s1) | 4.27 / 4.74 / 5.30 | |
| searched selector, dominant (s1 / s2 / s3) | 4.00 / 4.55 / 6.93 | |
| searched selector, barycentre (s3 / s1 / s2) | 4.70 / 5.24 / 5.32 | |
| submitted 12-session net, dominant | 4.80 [4.05, 5.37] | +2.6 / +4.8 / +4.5 / +3.9 |
| waveform ptp² centroid | 6.30 [5.17, 7.32] | +1.5 / +6.3 / +2.8 / +2.2 |

Reading:
- **Kilosort's own spike depths are the most consistent day-1 → day-2 localizer.** Every network estimate lies between Kilosort and the 10-slot waveform centroid.
- **The searched selector is not better than the matched control and is, if anything, worse.** This is consistent with the within-day finding that higher VE lets the dominant site hop between near-tied sites.
- The shift itself is +2 to +7 µm per shank.
- **Unexplained:** the waveform centroid's 6.3 µm residual contrasts with its 2 µm within-day MAD. Plausible causes are the 10-slot crop and CMR biasing a whole-session median when a unit's footprint sits at the crop edge. This is not checked.

## 4. Reconstruction transfer across months

Chunks 7–8 (2020-02-19 / 2020-03-06) were relocalized by job 18773810: 12 tasks, all clean. VE per chunk (`ve_chunk` in the parts):

| Network | Chunk 0 (2019-11-21) | Chunk 1 | Chunks 7 / 8 (Feb–Mar 2020) |
|---|---|---|---|
| submitted 12-session net | 0.673 | 0.684 | 0.705 / 0.707 |
| searched selector s1–s3 | 0.787–0.788 | 0.795–0.797 | 0.808–0.811 |
| matched control s1–s3 | 0.672–0.695 | 0.682–0.705 | 0.698–0.723 |

- **No loss over three months.** A network trained on 80% of one session reconstructs spikes three months later at VE 0.81.
- **It beats the submitted network by about +0.10** on spikes the submitted network was trained on.
- VE rises slightly in the later chunks for every network, so those spikes are simply easier.

## 5. Long-gap test: 2019-11-21 vs 2020-03-06 (day 106)

Inputs:
- `DANT/dant_al032/data/al032_s1s9`: 279 + 290 units, `make_dant_subset.py --sessions 1 9`;
- `batch_files/run_pair_arms.sh` with `TAG=s1s9`;
- per-test part symlinks in `al032_NN/runs/.../pairs_s1s9/`.

The 12-session vanilla pyDANT run links 42 pairs between these sessions. Its motion between them is **+24 / +14 / +56 / +27 µm** on shanks 0–3.

**Two-session trackers cannot estimate this motion.** Both pyDANT and UnitMatch bootstrap motion from their own uncorrected matches.
- **pyDANT** used 1–3 pairs per shank for drift (against 36 on shank 0 for the one-day gap). It estimated at most about 3 µm and found only 9–16 pairs, sharing 1–2 with the 42.
- **pyDANT crashes:** it failed in its own auto-curation label check (`AutoCuration.py:134`) on the three searched-selector arms. `run_pair_arms.sh` now records such failures and continues.
- **UnitMatch** had too few matches for per-shank correction ("[22 8 5 10] matches per shank … below threshold") and applied one probe-wide shift.

Plain (no motion help):

| Arm | Pairs |
|---|---|
| pyDANT | 9 |
| pyDANT + submitted SLT | 16 |
| pyDANT + control s1 / s2 / s3 | 9 / 11 / 10 |
| UnitMatch | 15 |
| UnitMatch + submitted SLT | 11 |
| UnitMatch + searched s1 / s2 / s3 | 18 / 17 / 15 |
| UnitMatch + control s1 / s2 / s3 | 17 / 17 / 16 |

These are too few pairs to rank, and they mostly measure the motion failure.

**Fixed motion (pyDANT).** Each shank's motion is initialised from the 12-session vanilla estimate: `data/al032_s1s9/motion_pydant12/motion_shank<k>.npy`, `run_dant_shank_stage.py` `{shank}` placeholder, `batch_files/run_fixedmotion_arms.sh`. pyDANT then refines it (final shifts +25 / +28 / +59 / +28 µm). Scored by `runs/s1s9_fm/eval_fm.json`:

| Arm | Pairs [95% CI] | ISICorr median | AUC | Shared with the 42 12-session links |
|---|---|---|---|---|
| vanilla | 25 [16, 35] | 0.905 | 0.807 | 16 |
| + submitted SLT | 28 [19, 38] | 0.917 | 0.811 | 16 |
| + searched s1 / s2 / s3 | 26 / 25 / 25 | 0.833 / 0.830 / 0.830 | 0.77 | 14 / 13 / 13 |
| + control s1 / s2 / s3 | 24 / 27 / 30 | 0.824 / 0.830 / 0.844 | 0.75–0.77 | 14 / 15 / 16 |

- **With the motion supplied, all arms recover 24–30 pairs.** Every SLT difference is within ±6 (every CI includes 0).
- **The new networks do not beat the submitted feature at a 106-day gap either.** Their matched pairs have somewhat lower ISICorr, but with about 25 pairs the medians are unstable.

**Localization under real drift** (`al032_NN/code/drift_eval_s1s2.py --tag s1s9 --ref ref12`, 42 reference pairs, 100 splits; `runs/drift_s1s9/drift_eval_ref12.json`):
- Every localizer recovers the same shift (about +24 / +10 / +61 / +27 µm), close to the 12-session pyDANT motion.
- Held-out residuals are 11.4–16.7 µm with overlapping CIs: Kilosort 12.8, submitted net 11.8–11.9, centroid 13.5, searched 11.9–14.5, control 11.4–16.7.
- At this gap the residual is dominated by unit-to-unit movement differences (non-rigid motion, or reference pairs that are wrong), not by localizer precision. No localizer is better here.

**Figure:** two-session PCA-colour depth rasters, `final_push/figures/drafts_2026-09-29/pca_raster_20191121_vs_20200306/` (Lab and HSV, shanks 0–3; `plot_slt_nn_pca_depth_time_concat.py --sessions`). The drift is directly visible: on shank 2, bands move about +60 µm. Band colours are only partly preserved across 106 days.

## 6. All 12 sessions: relocalization, feature and tracking

**Relocalization.**
- Job 18809245, 48 tasks, all clean, relocalized chunks 2–6 and 9–11 for all six session-1 networks, so each now has all 12 chunks.
- Per-chunk VE over the whole 195 days: searched selector 0.787–0.811, matched control 0.672–0.723, submitted network 0.673–0.707.

**Per-unit histograms over all 49 M spikes.**
- The original join needs more memory than an interactive session has (killed at about 7.7 GB). `DANT/dant_al032/code/join_parts_streaming.py` accumulates part by part (peak 4 GB).
- It **reproduces the submitted network's `pooled_spike_codebook_M16.npz` exactly** (every array; checked with `--verify-against`).
- Outputs: `DANT/dant_al032/runs/multipole_unit_atoms_all12/nnv4_s1time_*/` (histograms, UnitMatch npz, pyDANT Fisher-z matrix, PCA colours).
- All 3,367 units are covered. Session-from-atom is about 0.105 (chance 0.083), the same as the submitted network.

**Cross-session AUC screen** (`al032_NN/code/screen_matrix_cross_session.py`: the screen's own positives, negatives and AUC, scored on the pyDANT matrix; it reproduces the published holdout 0.8996):

| Histogram from | All | Dev | Holdout | 0–30 d | 30–90 d | 90+ d |
|---|---|---|---|---|---|---|
| submitted 12-session net | 0.9007 | 0.8910 | 0.8996 | 0.9248 | 0.9020 | 0.8592 |
| searched selector s1 | 0.9019 | 0.8990 | 0.8959 | 0.9277 | 0.9047 | 0.8554 |
| matched control s2 | 0.9005 | 0.8963 | 0.8928 | 0.9251 | 0.9014 | 0.8575 |

**12-session tracking.**
- pyDANT: staged chains 18819184–89 (`code/settings_al032_slt_s1time_{search_s1,deployed_s2}.json`, identical to the NN hybrid except `slt_similarity_path`).
- UnitMatch: 18819206 (`unitmatch_sltnn/batch_files/run_unitmatch_al032_sltnn_s1time.sbatch`, `--slt-mode add`).
- Scored by `DANT/dant_al032/code/eval_12sess_tracking.py`, which reproduces 7,360 / 7,574 / 6,847 / 8,204 before scoring. Results in `runs/eval_12sess_s1time.json`.

| Arm | Pairs | vs same-tracker submitted | ISICorr median | pyDANT SLT weight, shanks 0–3 |
|---|---|---|---|---|
| pyDANT vanilla | 7,360 | −214 | 0.931 | – |
| pyDANT + submitted | 7,574 | – | 0.930 | 0.19 / 0.19 / 0.17 / 0.12 |
| pyDANT + searched s1 | 7,367 | −207 | 0.930 | 0.14 / 0.10 / 0.14 / 0.05 |
| pyDANT + control s2 | 7,481 | −93 | 0.930 | 0.16 / 0.15 / 0.14 / 0.09 |
| UnitMatch (shankfix) | 6,847 | −1,357 | 0.915 | – |
| UnitMatch + submitted | 8,204 | – | 0.918 | – |
| UnitMatch + searched s1 | 8,501 | +297 | 0.915 | – |
| UnitMatch + control s2 | 7,363 | −841 | 0.923 | – |

**Session matrices** (`plot_session_matrices_arm.py` / `plot_session_matrices_diff.py`, `DANT/dant_al032/plots/`), matched pairs over the 66 session pairs:

| Contrast | Δ pairs | Session pairs up / down |
|---|---|---|
| pyDANT searched − submitted | −207 | 11 / 49 |
| pyDANT control − submitted | −93 | 16 / 44 |
| pyDANT searched − control | −114 | 21 / 37 |
| pyDANT searched − vanilla | +7 | 27 / 28 |
| UnitMatch submitted − plain | +1,384 | 66 / 0 |
| **UnitMatch searched − plain** | **+1,384** | **66 / 0** |
| UnitMatch control − plain | +557 | 62 / 2 |
| UnitMatch searched − control | +827 | 66 / 0 (ISICorr lower in 56) |

The UnitMatch session matrices count matches by intermediate unique IDs; `eval_12sess_tracking.py` counts pairs with MatchProb > 0.5. Both conventions are the project's, and they can disagree: searched − submitted is 0 by UIDs and +297 by MatchProb.

Reading:
- **UnitMatch:** a network trained on 80% of one 33-minute session gives **the same gain over plain UnitMatch as the network trained on all 12 sessions** (+1,384; every session pair up). This is an inductive version of the SLT-helps-UnitMatch result.
  - Still to do: a match-quality check. The searched arm's extra pairs have slightly lower ISICorr than the ones it drops relative to the submitted arm (0.838 vs 0.852). Same-session merges have not been counted.
- **pyDANT:** the same feature recovers almost none of the submitted feature's gain (+7 over vanilla), and pyDANT weights it lower. The losses sit in the session-1 row and the 2020-06-03 column (`plots/session_matrices_s1time_search_s1_minus_nn_hybrid.png`).
  - Untested hypothesis: session-1 histograms are partly built from training spikes.
- **Screen:** equal to the submitted feature within ±0.004 at every gap.

**Figures:** 12-session HSV PCA-colour rasters for the submitted, searched s1 and control s2 networks in `final_push/figures/drafts_2026-09-29/pca_raster_12sess_hsv/`. Each network has its own PCA, so hues are comparable within a figure only.

## 7. Training-data scaling (done 2026-09-30)

Same searched selector, budget (12 × 4,000 steps from a 2 M-spike cache) and seed. Each arm has its own codebook, re-extracted from its fit block. Splits come from `al032_NN/code/make_multisession_split_al032.py`, which reproduces the session-1 split exactly. Training: `al032_NN/batch_files/train_nn4_scale.sbatch` (job 18834727 tasks 0–3; job 18881237 task 4 = the 50/20/30 arm). Relocalized over all 12 sessions, histograms by `build_scale_features.sh`, scored as in §6 (`eval_12sess_tracking.py` → `DANT/dant_al032/runs/eval_12sess_scale.json`; screen → `runs/screen_cross_session_scale.json`, `al032_NN/runs/split_compare/screen_502030.json`).

| Arm | Fit block | Fit spikes | Codebook rank | VE, all 49 M | Screen holdout / 90+ d | pyDANT pairs | UnitMatch pairs (MatchProb) |
|---|---|---|---|---|---|---|---|
| no SLT | – | – | – | – | – | 7,360 | 6,847 |
| submitted 12-session net | random 2 M of all | – | 2.18 | 0.693 | 0.8996 / 0.859 | **7,574** | 8,204 |
| control s2 (learned, s1) | 80% of s1 | 2.7 M | 2.33 | 0.688 | 0.8928 / 0.858 | 7,481 | 7,363 |
| `s1time_search_s1` | 80% of s1 | 2.7 M | 2.33 | 0.803 | 0.8959 / 0.855 | 7,367 | 8,501 |
| `scale_s1to3_search_s1` | 80% of s1–3 | 8.1 M | 2.30 | 0.803 | **0.9030** / 0.866 | 7,374 | 7,558 |
| `scale_s1to6_search_s1` | 80% of s1–6 | 18.2 M | 2.17 | 0.804 | 0.9013 / **0.869** | 7,363 | 8,539 |
| `scale_s1to9_search_s1` | 30% of s1–9 | 11.1 M | 2.17 | 0.803 | 0.8940 / 0.859 | 7,432 | 8,280 |
| `scale_s1to12_search_s1` | 30% of s1–12 | 14.7 M | 2.20 | 0.791 | 0.9010 / 0.862 | 7,350 | 8,415 |
| `scale_s1to12_502030_search_s1` | 50% of s1–12 | 24.6 M | 2.15 | 0.802 | 0.8972 / 0.859 | 7,421 | **8,689** |

95% intervals over tracks are about ±700 (pyDANT) and ±1,000 (UnitMatch) pairs.

- **Reconstruction does not scale with data.** VE is 0.802–0.804 for every arm except `s1to12` (0.791), whose final checkpoint dipped (cycle-12 ve_val 0.790 vs 0.801 at cycle 11). The 50/20/30 arm has no such dip.
- **pyDANT: no split recovers the submitted feature's gain.** Every searched-selector arm sits at vanilla (7,350–7,432). §8 shows why: not drift, not run conditions, but a lower LDA weight on a feature that overlaps more with waveform.
- **UnitMatch: every arm beats plain UnitMatch** (+711 to +1,842), non-monotone in data; `s1to3` is the low outlier, the 50/20/30 arm the highest (+485 over the submitted feature; gained pairs ISICorr 0.851 vs lost 0.842).
- **The screen does not predict either tracker** (fourth time): `s1to3`/`s1to6` lead the screen, yet `s1to3` is the worst UnitMatch arm and both are at vanilla in pyDANT.
- Figures: `DANT/dant_al032/plots/session_matrices_scale_{all7,dant,um}.png`, `scale_summary.png`, `scale_diff_vs_submitted.png`, `scale_by_gap.png` (`code/plot_session_matrices_scale.py`, `code/plot_scale_comparison.py`).

### 7b. Learned-selector twins of the scaling arms (2026-10-01)

Same splits, codebooks, budget and seed as the §7 arms; only the selector differs (learned atom, per-atom lag, min_sep 0; `train_nn4_scale.sbatch SELECTOR=deployed`, job 18955273). Validation VE at cycle 12:

| Split | Learned selector | Searched selector | Δ |
|---|---|---|---|
| s1to3 (80%) | 0.697 | 0.795 | −0.098 |
| s1to6 (80%) | 0.682 | 0.800 | −0.118 |
| s1to9 (30%) | 0.702 | 0.800 | −0.098 |
| s1to12 (30%) | 0.699 | 0.790 | −0.091 |
| s1to12 (50/20/30) | 0.718 | 0.802 | −0.084 |

12-session tracking not yet run (wired: `eval_12sess_tracking.py` arms "deployed <t>").

## What this changes

- **Keep the frozen M=16 bank and the searched selector for reconstruction.** Neither change improves tracking or localization, so the submitted SLT feature stays the tracker feature.
- **Localization needs its own objective** (continuous sites, a spatial posterior, or unit-level pooling), and every comparison must include Kilosort's spike depths, not only the waveform centroid.
- **The long-gap test (§5) did not show a fingerprint gain either,** once motion was supplied. Two-session trackers need external motion at long gaps.
- **Done since** (§6): all 12 sessions relocalized, and 12-session tracking run for searched s1 and control s2. The session-1 feature equals the submitted one for UnitMatch but not for pyDANT.
- **Done since** (§7–8): the training-data scaling arms (no gain in VE or pyDANT; UnitMatch up but noisy), and the pyDANT-gap diagnosis.
- **Next:** the match-quality check of the UnitMatch gains (same-session merges), and the second animal (AL031, `al031_NN/AL031_PLAN.md`).

## 8. Why pyDANT gains less from the new networks (2026-09-30)

Question: is the pyDANT gap (submitted 7,574 pairs vs 7,350–7,432 for every searched-selector net) a difference in how drift or the run was computed?

- **Drift is identical.** Every 12-session arm's `motion_constant` matches the submitted run to ≤3.5e-6 µm on all four shanks; `locations` are identical; `waveforms_corrected` differ by ≤0.001 µV (unseeded float noise). Motion uses Waveform + AutoCorr only, so the SLT matrix cannot change it.
- **Settings are identical** apart from `slt_similarity_path`. The one procedural difference was seeding: the submitted run was seed 1234 / n_jobs 1, the new arms unseeded / n_jobs 8.
- **Seed-swap test** (`DANT/dant_al032/batch_files/run_seed_swap_test.sh`, runs `seedswap_*`):
  - submitted matrix run unseeded → 7,574 pairs, the identical pair set, identical SLT weights;
  - the s1to12_502030 matrix run seed 1234 / n_jobs 1 → 7,421 pairs, the identical pair set, identical weights.
  - Run conditions have no effect on clustering.
- **The difference is the feature's weight.** pyDANT's LDA gives the SLT feature less weight on every shank, most on shanks 1 and 3:

  | arm | shank 0 | shank 1 | shank 2 | shank 3 |
  |---|---|---|---|---|
  | submitted | 0.188 | 0.194 | 0.172 | 0.115 |
  | control s2 (learned selector, s1) | 0.160 | 0.146 | 0.137 | 0.087 |
  | s1time / s1to6 / s1to12_502030 (searched) | 0.140–0.151 | 0.098–0.118 | 0.138–0.144 | 0.049–0.058 |

- **The feature is not worse or rescaled.** On pyDANT's candidate pairs (426,127 same-shank cross-session pairs within 100 µm; positives = vanilla pyDANT's 7,356 pairs):

  | matrix | mean | sd | Spearman with waveform sim. | AUC | AUC within waveform deciles |
  |---|---|---|---|---|---|
  | submitted | 1.94 | 0.56 | 0.21 | 0.910 | 0.821 |
  | control s2 | 1.99 | 0.57 | 0.23 | 0.910 | 0.813 |
  | s1time | 2.07 | 0.57 | 0.27 | 0.918 | 0.826 |
  | s1to6 | 2.04 | 0.57 | 0.28 | 0.923 | 0.828 |
  | s1to12_502030 | 2.03 | 0.56 | 0.27 | 0.918 | 0.824 |

- **Reading.** The searched-selector histograms are at least as discriminative, but more correlated with the waveform feature (0.27 vs 0.21). pyDANT fits the feature weights jointly (LDA on its own provisional clusters), so a more redundant feature earns less weight and adds fewer pairs. UnitMatch adds the SLT score as a separate naive-Bayes likelihood and does not penalise redundancy the same way, which fits the searched nets doing as well or better there. This is the leading explanation, not a proof; the positives are vanilla pyDANT's, which favour waveform.

## 9. Comparison page (2026-09-30)

https://claude.ai/artifact/Tmx1uPXurvMWeooufKrYQY (shared with the organization). Built by `al032_NN/code/export_split_compare_data.py --animal {AL032,AL031}` and `build_split_compare_page.py` from `split_compare_template.html`. Sections: overview table, training-split grid with per-tenth VE, VE of every network on one split's blocks, codebooks (one 4×4 panel per network, matched atoms), atom usage, any session pair (pairs by network, A-vs-B gained/lost with ISICorr, clickable Δ matrix), cross-session screen. A mouse toggle switches between AL032 and AL031; each animal has its own reference network (AL032: submitted; AL031: `a31_all13_502030`).
