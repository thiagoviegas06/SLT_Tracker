# A self-supervised spike model as a foundation for tracking neurons across days

Deep Learning, Fall 2026, Project 3.

**Team:** Thiago Viegas (tjv235) and Anushk Pandey (ap7151). Thiago Viegas worked on the development of the neural
network and the evaluation pipeline alongside Anushk Pandey.

**Repository:** https://github.com/thiagoviegas06/SLT_Tracker · **Report:** `report/report.pdf` (source `report/report.tex`).

## Research question

Chronic Neuropixels probes record the same neurons for months, but each day is spike-sorted on its own. The same cell
therefore gets a new label every day, and tracking it means matching units across days.

Hand-built similarity scores (UnitMatch) and learned similarity networks (DeepUnitMatch) already exist. **We ask whether
a network pretrained only to reconstruct spikes, with no identity labels, gives a per-unit representation that:**

1. improves existing trackers;
2. transfers frozen to a new animal and to new probe types;
3. supports a small matcher trained only on labels that come free within a single day.

## Main results (all reproducible from `results/` with one command)

| | AL032 (pretraining animal) | AL036 (held-out animal) |
|---|---|---|
| Variance explained by the frozen network, median over chunks | 0.804 | 0.802 |
| UnitMatch recall, without → with SLT | 90.9 → 96.5% | 94.1 → 98.2% |
| DeepUnitMatch (held-out model) recall, without → with SLT | 84.3 → 98.8% | 86.6 → 99.2% |
| pyDANT recall, without → with SLT | 78.7 → 83.8% | 74.0 → 82.2% |
| **SLT_Tracker v1 (ours)** recall · wrong partners | **99.7% · 1** | **99.4% · 0** |

- Adding the SLT fingerprint raises recall in **30 of 30** tracker × test combinations (3 trackers × 10 ground-truth
  tests).
- More pretraining data (2.7 M → 24.6 M spikes) does **not** raise reconstruction quality (variance explained ≈ 0.80
  throughout).
- **Failure case:** across simulated days, every footprint-based matcher degrades when the probe offset is half a
  40 µm row pair. Ours falls from 88% to 64% recall, DeepUnitMatch + SLT from 76% to 9%.
- **Limitation:** on the re-sort tests our tracker is at the ceiling with or without its SLT clue, so those tests cannot
  measure what SLT adds to it.

## Repository map

| Folder | What it holds | Runs without cluster data? |
|---|---|---|
| `scripts/make_figures.py` | Rebuilds every figure (`figures/`) and table (`tables/`) of the report from `results/` | **yes** (seconds, laptop) |
| `notebooks/results_walkthrough.ipynb` | Executed notebook: every number quoted in the report, recomputed and shown | **yes** |
| `results/` | Saved scorer outputs (CSV/JSON), training histories, run logs; see the table below | n/a |
| `slt_network/` | The SLT network: model (`vendor/`, NN4, developed with lab colleague Akshat), training, codebook extraction, inference, per-unit histogram; `checkpoint/` has the deployed weights | needs staged spikes |
| `tracker_v1/` | Our tracker's library (`f_track/`: noise-scaled clues, non-negative logistic score, DREDge motion, acceptance rules) and its math (`docs/`) | needs staged spikes |
| `baselines/` | UnitMatch replication; UnitMatch, pyDANT and DeepUnitMatch with the SLT score hooked in (`pydant/slt_branch.patch`) | needs sorted data |
| `ground_truth_tests/` | The half-session re-sort test and relabelled test for AL032 and AL036 (answer key, unit QC, tracker runs, scorers); the extra datasets; the chronic MEArec cross-day scorer | needs raw data |
| `common/` | Shared loaders for the frozen Kilosort spikes | n/a |
| `data/PATHS.md` | Every dataset and intermediate file, where it is, and which checkpoint produced which result | n/a |
| `PROVENANCE.md` | Source path and hash of every copied file | n/a |

## Quickstart (figures and numbers, no cluster needed)

```bash
pip install -r requirements-figures.txt
python scripts/make_figures.py                        # writes figures/fig1..fig5 (.png, .pdf) and tables/*.csv|md
jupyter nbconvert --to notebook --execute --inplace notebooks/results_walkthrough.ipynb
```

| Figure | Shows | Built from |
|---|---|---|
| `fig1_slt_gain_resort` | Recall without vs with SLT, 4 trackers, AL032 and AL036 | `results/al0{32,36}_resort/summary.csv` |
| `fig2_slt_gain_ten_tests` | SLT recall gain, 3 published trackers × 10 tests | `results/scorecard/v1_summary.json` |
| `fig3_pretraining_and_scaling` | (a) validation curves of 6 networks; (b) tracking pairs vs training spikes | `results/pretraining_scaling/` |
| `fig4_transfer` | Variance explained of the frozen network on 4 datasets | `results/transfer_*_logs/` |
| `fig5_failure_offset_phase` | Cross-day recall vs probe-offset phase (chronic MEArec, 66 day pairs) | `results/chronic_mearec_al032_trains/by_offset_phase.csv` |
| `fig6_comparison_matrix` | Recall and accuracy of all 7 methods on all 10 ground-truth tests (heatmaps) | `results/scorecard/v1_summary.json` |
| `fig7_architecture` | Method overview: SLT pretraining and the two ways the frozen fingerprint is used | the 16 learned atoms in `slt_network/checkpoint/codebook_*/codebook.npz` (other glyphs are illustrations) |
| `fig8_codebook` | The 16 atoms and their share of AL032 spikes; real fingerprints of three units; same-unit vs other-unit similarity | `results/slt_fingerprints_al032/pooled_spike_codebook_M16.npz` |

## Full pipeline (NYU HPC; data in `data/PATHS.md`)

The pipeline code is kept byte-identical to the version that produced the results. It reads absolute cluster paths;
`*_config.py` at the top of each test folder holds them. Order for one animal (AL036 shown; AL032 is the same under
`ground_truth_tests/al032/`):

1. **Re-sort the halves:** `ground_truth_tests/al036/batch_files/hs_sort.sbatch` (iblsorter / Kilosort 2.5, GPU). It
   cuts each session at its midpoint, sorts each half alone, and sorts the full session as the reference.
2. **Answer key:** `hs_ground_truth.py --ref ibl|orig` → `hs_unit_qc.py` → `hs_final_gt.py`. This uses spike
   coincidence ±0.5 ms against two full-session references, purity ≥ 0.8, completeness ≥ 0.5, and unit QC
   (≥ 300 spikes, ≥ 0.1 Hz, ≥ 50 µV, refractory contamination ≤ 10%).
3. **SLT features:** `slt_network/batch_files/stage_ksfrozen_waveforms_al036.sbatch` → `run_sltnn_al036.sbatch`
   (frozen network) → `slt_network/code/make_ksjoin_al036.py` → per-unit 16-bin atom histograms
   (`join_parts_streaming.py`).
4. **Trackers:** `ground_truth_tests/al036/batch_files/a36_trackers.sbatch` runs UnitMatch, pyDANT and DeepUnitMatch,
   each with and without SLT. `a36_v1.sbatch` runs our tracker (`code/al_frag.py`).
5. **Score:** `code/hs_score.py` (re-sort) and `code/rl_score5.py` (relabelled) write `trackers/results/summary.csv`.

Network training: `slt_network/batch_files/train_nn4_scale.sbatch` (task 4 = the deployed 50/20/30 network).

## Models and hyperparameters

**SLT network** (`scale_s1to12_502030_search_s1`; NN4 / `V4Net`, developed with lab colleague Akshat):

- Input: 10-channel × 90-sample spike snippet (300–6000 Hz band-pass, common median reference).
- Output: up to R = 4 sources per spike, each with a spatial site (one of 512), a temporal atom (one of M = 16), a lag
  (±45 samples) and a non-negative amplitude.
- Transformer encoder: d_model 128, 4 heads, 1 layer, d_ff 256. The atom and lag are found by exhaustive search on
  the residual.
- Objective: reconstruction only, with no identity labels.
- Data: 50% of the spikes of all 12 AL032 sessions for training, 20% validation, 30% test, split by time with a gap.
- Optimisation: 12 cycles × 4,000 steps, batch 256, Adam lr 3e-4, seed 1, 2 M-spike cache. About 1.2 h on one A100 80 GB.
- Codebook: 16 atoms from spherical k-means on 200,000 spikes, frozen during training.

**SLT_Tracker v1:**

- Seven clues per unit: waveform shape, SLT atom histogram, depth, x, log amplitude, width, log rate.
- Each clue difference is scaled by the unit's own half-to-half noise.
- Score: logistic regression with non-negative weights (L-BFGS-B, class-balanced loss, L2 = 1/(2N)), refit per
  recording. Labels come from the first quarter vs the second quarter of the early half: same unit = positive,
  other units on the shank = negative.
- Motion: rigid per-shank DREDge.
- Acceptance: mutual best match, a margin of 1 log-odds over the best non-fragment runner-up, and a range rule at
  target 0.2.
- The rules were tuned only on the simulated and extra-motion data, then run once on AL032 and once on AL036.

**Baselines:** UnitMatchPy 3.6.1 (SLT added as a 7th score through its `extra_scores` hook); pyDANT at commit
7412405 plus `baselines/pydant/slt_branch.patch`; DeepUnitMatch held-out checkpoint `m6_2` (never saw AL032 or AL036).

## Evaluation protocol

- **Re-sort test (main):** the two halves of each recording are sorted independently and presented to every tracker
  as two unrelated sessions. Known pairs come from the answer key above: AL032 1,367 pairs over 11 sessions, AL036 830
  over 15. Units passing QC with no clean partner form the no-partner set (142 and 77); matching one counts as an error.
- **Relabelled test (upper bound):** the original Kilosort units cut in half.
- **Splits:**
  - The network is trained on AL032 (time split) and never sees AL036.
  - Our tracker fits on each recording's first half only.
  - Its rules were chosen on simulated data.
  - DeepUnitMatch uses a held-out checkpoint.
- **Cross-day:** `ground_truth_tests/chronic_mearec/code/mcs_track12.py` scores all trackers on 66 day pairs of a
  12-day simulation with exact identity.

## Compute

- NYU HPC (Torch).
- Network training: 1 × A100 80 GB, about 1.2 h per network (6 networks in the scaling study).
- Re-sorts: 1–2.5 h GPU per half or full session (AL032: 36 sorts, AL036: 48).
- Inference of the frozen network: CPU, about 6–8 min per 1/8 of AL036 (4.1 M spikes per chunk).
- Trackers: CPU nodes, minutes per session.

## Acknowledgments

- **External code:**
  - The NN4 network was developed together with lab colleague Akshat: his base code is in `slt_network/vendor/`,
    and our adaptations (data pipeline, training, codebook, inference and per-unit fingerprints) are in `slt_network/code/`.
  - UnitMatch/UnitMatchPy and DeepUnitMatch (van Beest et al.).
  - pyDANT (github.com/jiumao2/pyDANT).
  - SpikeInterface (DREDge motion estimation).
  - iblsorter / Kilosort 2.5.
- **Data:** AL032, AL031 and AL036 are the chronic recordings of van Beest et al. (2024); AL036 was downloaded from the
  UCL Research Data Repository (doi:10.5522/04/24411841, CC BY-NC-SA 4.0). MEArec and extra-motion recordings: Anushk Pandey.
  The tracker outputs on AL036 are shared for educational, non-commercial use only, in line with that licence.
- **LLM use:** Claude (Anthropic), used through Claude Code, was a coding assistant throughout the project. It helped
  write analysis, tracking and scoring code, assembled this repository, and wrote `scripts/make_figures.py` and the
  walkthrough notebook. The authors checked the code and the results.

## References

- van Beest, E. H., Bimbard, C., et al. (2024). Tracking neurons across days with high-density probes. *Nature Methods*.
- Steinmetz, N. A., et al. (2021). Neuropixels 2.0: a miniaturized high-density probe for stable, long-term brain
  recordings. *Science*. (Introduces Kilosort 2.5, the sorter used for the re-sorts.)
- Windolf, C., et al. (2023). DREDge: robust motion correction for high-density extracellular recordings across species.
  *bioRxiv*.
- Buccino, A. P., & Einevoll, G. T. (2021). MEArec: a fast and customizable testbench simulator for ground-truth
  extracellular spiking activity. *Neuroinformatics*.
- Laquitaine, S., et al. (2025). Spike sorting biases and information loss in a detailed cortical model. *bioRxiv*,
  doi:10.1101/2024.12.04.626805.
- Chen, T., Kornblith, S., Norouzi, M., & Hinton, G. (2020). A simple framework for contrastive learning of visual
  representations. *ICML*.
