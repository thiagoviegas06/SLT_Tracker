# AL036: download, then the half-session ground-truth tests

```bash
# 2026-11-09: AL036 raw data + pyKilosort output from the UCL Research Data Repository
# (doi 10.5522/04/24411841, CC BY-NC-SA 4.0). 16 sessions, 520 GB, about 4 h at ~38 MB/s.
# Data lands flat in /scratch/tjv235/AL036/AL036_<date>/ (.cbin/.ch/.meta, stimIDs, stimTimes, ks/).
# Per session: resumable download -> md5 check -> extract -> delete the .tar. Re-running skips finished sessions.
bash /scratch/tjv235/lab_research/fall_2026/ICLR_push/SLT_Tracker/AL036_GT/code/al036_download.sh \
  > /scratch/tjv235/lab_research/fall_2026/ICLR_push/SLT_Tracker/AL036_GT/logs/download.log 2>&1
# only some sessions (index 0-15 in date order, see code/al036_files.txt):
#   bash .../code/al036_download.sh 0 1 2
```

## Notes
- **Started 2026-11-09:** running in the background from a Claude session. Progress is in `logs/download.log`.
- **Done marker:** a session is complete when `/scratch/tjv235/AL036/AL036_<date>/.download_ok` exists.
- **Raw format:** the raw data is mtscomp-compressed `.cbin` and needs decompressing to `.bin` before sorting, as was done for AL032.
- **Next step:** the half-session pipeline, the same as AL032 (`../HalfSession_GT`): cut each session at its midpoint, re-sort the halves, build the answer key and the tracker inputs.
- **Clean held-out animal:** our tracker design, our SLT network and DeepUnitMatch's held-out model (`m6_2`) have never seen AL036.

# AL036 half-session tests: sorting (GPU, submit from the login node)

```bash
# 2026-11-09: same tests as AL032 (code = copy of HalfSession_GT via AL031_GT, config code/hs_config.py:
# ANIMAL AL036, 16 sessions, 4 shanks, raw from /scratch/tjv235/AL036).
cd /scratch/tjv235/lab_research/fall_2026/ICLR_push/SLT_Tracker/AL036_GT
sbatch --array=0-31%8  batch_files/hs_sort.sbatch    # 32 halves (16 sessions x h1/h2)
sbatch --array=32-47%4 batch_files/hs_sort.sbatch    # 16 full-session references (+ original units cut in half)
# logs: slurm_logs/a36_sort_<job>_<task>.out ; task table: python code/hs_config.py
```

## Notes on the sorting job
- **Steps per task:** decompress (30–75 GB in `work/`), then sort (1–2.5 h each on AL032), then extract waveforms, then clean up.
- **Re-running:** finished steps are skipped, so a failed task can be resubmitted alone with `sbatch --array=<i> batch_files/hs_sort.sbatch`.
- **Checked locally:** all 16 raw files open, their sample counts match the `.meta`, and each has its `ks/` folder. The GPU sort itself was not tested here (no GPU).

## Extra work AL036 needs (unlike AL032 and AL031)
- **No staged spikes or SLT fits:** AL036 has no staged spikes and no SLT network fits yet. Our tracker and the SLT inputs need both, so after sorting:
  - stage the original sort's spikes;
  - run the SLT network on them. The AL032 network applied cross-animal makes a clean SLT test.
- **DeepUnitMatch:** use `model_m6_2`, which never saw AL032 or AL036.

# 2026-11-13: after the sorts (all 48 done) -- see ../HANDOFF_2026-11-13.md section 3
Order: `../../al036_NN/batch_files/stage_ksfrozen_waveforms_al036.sbatch` -> `run_sltnn_al036.sbatch` ->
`batch_files/a36_prep.sbatch` -> `a36_trackers.sbatch` + `a36_rl_prep.sbatch` -> `a36_v1.sbatch` + `a36_rl_trackers.sbatch`.
2020-02-19 is left out of both tests (shank 0 only that day, a different channel layout).
