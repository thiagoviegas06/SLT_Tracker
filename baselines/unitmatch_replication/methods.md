# UnitMatch replication: what we are doing and why we use BombCell

## Goal

Reproduce the day-to-day unit-tracking results of:

> van Beest, Bimbard et al., **"Tracking neurons across days with high-density probes"**,
> *Nature Methods* 21, 2224–2237 (2024). https://doi.org/10.1038/s41592-024-02440-1

on the five chronic-recording mice released with the paper's software demo
(figshare `10.6084/m9.figshare.24305758.v1`): **AL032, AV008, CB016, EB019, JF067**,
two consecutive recording days each.

We run the Python port (`UnitMatchPy`) from the authors' repo at
`/scratch/tjv235/lab_research/fall_2026/ICLR_push/kilosort/UnitMatch`, following
`UnitMatchPy/Demo Notebooks/UMPy_example.ipynb`.

### A caveat on "replication"

The paper anonymises its animals as *Mouse ID 1–25* and never prints per-mouse unit or
match counts in the text — the per-mouse panels (Extended Data Fig. 2c,d) carry no
numbers. The Data Availability statement says the figshare demo covers IDs 1–5, so our
five mice are almost certainly those, but **the name-to-ID mapping is not published.**
We therefore cannot check any individual mouse against the paper. What we *can* check is
the aggregate distribution against the paper's reported summary statistics.

---

## Why BombCell, and why this matters

### The pipeline has two curation stages, not one

1. **Kilosort 2.5** does the spike sorting and emits clusters, each labelled `good` or
   `mua` by its own template-matching heuristics.
2. **BombCell** then re-scores *those same clusters* on ~12 quality metrics and re-labels
   them. It is not a different spike sorter — same clusters, same spike times. It only
   changes **which clusters count as well-isolated single units.**

BombCell classifies each cluster into one of four types:

| type | meaning | criteria (thresholds shipped with the dataset) |
|---|---|---|
| `NOISE` | not a neuron | peak/trough count, waveform duration, spatial decay slope, baseline flatness |
| `NON-SOMATIC` | axonal/dendritic, not a soma | `isSomatic` flag |
| `MUA` | real but not well isolated | % spikes missing, spike count, refractory-period violations, presence ratio, raw amplitude, SNR |
| `GOOD` | well-isolated single unit | passes everything above |

### UnitMatch only ever sees the "good" units

UnitMatch's default is `GoodUnitsOnly = 1`. So the choice of curation decides the entire
input set. The paper is explicit that it used BombCell: `DefaultParametersUnitMatch.m`
recommends it, and `MATLAB/DataPreparation/ExtractKilosortData.m:635-638` **overwrites**
whatever labels are present with BombCell's verdict:

```matlab
Good_IDtmp(qMetricclusterID(unitType ~= 1)) = 0; % MUA
Good_IDtmp(qMetricclusterID(unitType == 1)) = 1; % Good
Good_IDtmp(qMetricclusterID(unitType == 0)) = 0; % MUA
```

The paper reports that BombCell retained **25.2 ± 10.2%** (mean ± s.d., n = 1,350
sessions) of Kilosort's units.

### The trap in this dataset

The figshare release ships BombCell's **metrics** and **thresholds**, but not its
**labels**:

| file | present? | contents |
|---|---|---|
| `templates._bc_qMetrics.parquet` | yes | per-cluster quality metrics |
| `_bc_parameters._bc_qMetrics.parquet` | yes | the exact thresholds the paper used |
| `cluster_bc_unitType.tsv` | **no** | BombCell labels — missing |
| `cluster_group.tsv` | yes | **byte-identical to `cluster_KSLabel.tsv`** |

`UnitMatchPy.utils.paths_from_KS` prefers `cluster_bc_unitType.tsv` and silently falls
back to `cluster_group.tsv` with no warning. Since that file here is just a copy of the
Kilosort labels, **our first run selected Kilosort-good units, not BombCell-good units.**

That is not a cosmetic difference. It roughly doubles the input set (~40% retention
instead of ~25%), and the two sets only partly overlap:

| session | Kilosort-good | BombCell-good | shared |
|---|---|---|---|
| AL032 2019-11-21 | 278 | 275 | 221 |
| CB016 2021-09-29 | 308 | 198 | 142 |
| JF067 2022-02-14 | 100 | 61 | 46 |

The extra Kilosort-good units are disproportionately noise, non-somatic, and poorly
isolated clusters — exactly the units expected to match least reliably. This likely
explains why our first run's within-day "unexpected non-match" rate (8.9%) came out
roughly double the paper's (4.2%).

---

## What we do about it

`code/make_bombcell_labels.py` reconstructs the missing labels by reapplying
`bombcell`'s `bc.qm.getQualityUnitType` logic to the shipped metrics, using the shipped
thresholds. No thresholds are invented — they come from
`_bc_parameters._bc_qMetrics.parquet`, whose `ephysMetaFile` field still points at the
paper's own raw recordings (e.g. `AL032_2019-11-21_stripe192-natIm_g0_t0.imec0.ap.meta`),
confirming these are the paper's own BombCell settings.

**Validation of the reconstruction:** it yields **28.7 ± 10.6%** retention across our 10
sessions, against the paper's reported **25.2 ± 10.2%** over 1,350 sessions. Agreement at
that level is strong evidence the classification is faithful.

Two deliberate choices:

- **Labels are written to a parallel directory** (`bombcell_labels/`), never into the
  downloaded dataset. `run_unitmatch.py --bombcell-labels` feeds them in via
  `paths_from_KS(custom_bombcell_paths=...)`.
- **Non-somatic units are excluded.** The paper's MATLAB keeps only `unitType == 1`, but
  `UnitMatchPy.utils.get_good_units:315` keeps both `GOOD` *and* `NON-SOMA GOOD` — a
  divergence between the Python port and the paper. We write non-somatic units as
  `NON-SOMA MUA` so the Python loader selects exactly `unitType == 1`. Pass
  `--include-non-somatic` to follow the Python port's behaviour instead.

---

## Everything else is already in parity

Audited `code/run_unitmatch.py` against both `UMPy_example.ipynb` and the paper's
`DefaultParametersUnitMatch.m`. The run script is a near-verbatim transcription of the
notebook, and all defaults agree:

| MATLAB (paper) | Python | |
|---|---|---|
| `ProbabilityThreshold = 0.5` | `match_threshold = 0.5` | ✓ |
| `spikeWidth = 82` (Kilosort 2) | auto-detected 82 | ✓ |
| `NewPeakLoc = floor(82/2) = 41` | `peak_loc = 41` | ✓ |
| `waveidx = 34:56` (1-based) | `arange(33,56)` (0-based) | ✓ same window |
| `Scores2Include` — 6 scores | all 6 present in `UM Scores.npz` | ✓ |
| `GoodUnitsOnly = 1` | `good_units_only=True` | ✓ |
| `UseDatadrivenProbThrs = 0` | default `False` | ✓ |
| `removeoverMerges = 1` + ISI thresholds | identical values | ✓ |
| `AssignUniqueID = 1` | `assign_unique_id` called | ✓ |
| `ApplyExistingBayesModel = 0` | kernels fit fresh each run | ✓ |
| `min_angledist = 0.1` | `min_angle_dist = 0.1` | ✓ |
| one drift-correction pass | `extract_metric_scores(niter=2)` | ✓ |

One caveat we cannot close: the paper's analyses were run in **MATLAB**. Neither the
paper nor the repo states that the MATLAB and Python implementations give identical
results, so residual differences may be implementation, not method.

---

## Metrics we compare against

From the paper's Results and Extended Data:

| quantity | paper | source |
|---|---|---|
| units matched across consecutive days | **42 ± 19%** (median ± m.a.d., n = 339 day-pairs) | Results, "Performance metrics" |
| — denominator | matched units ÷ units in the session with **fewer** units | Ext. Data Fig. 2b |
| BombCell retention | 25.2 ± 10.2% (n = 1,350 sessions) | Results |
| within-day unexpected matches | 0.2 ± 0.1% | Ext. Data Fig. 2a |
| within-day unexpected non-matches | 4.2 ± 0.8% | Ext. Data Fig. 2a |
| across-day Kilosort/UnitMatch disagreement | 29.5 ± 16.4% | Ext. Data Fig. 2c |
| acute-recording control | 1.9 ± 3.7% | Results |
| ISI-correlation AUC | 0.88 ± 0.01 across days vs 0.94 ± 0.01 within | Fig. 4 |

Note the paper's 42% is over 339 day-pairs across 25 mice; we have 5 day-pairs. Close
agreement in the spread is therefore partly coincidental and should not be over-read.

---

## Layout

```
code/make_bombcell_labels.py   reconstruct BombCell labels -> bombcell_labels/
code/run_unitmatch.py          UnitMatch driver (--bombcell-labels to use them)
batch_files/run_unitmatch.sbatch   slurm wrapper; BC= to fall back to Kilosort labels
bombcell_labels/<MOUSE>/<date>/cluster_bc_unitType.tsv
runs/<mouse>_chronic/          original run  (Kilosort labels — superseded)
runs/<mouse>_chronic_bc/       corrected run (BombCell labels)
```

## Results: original (Kilosort) vs corrected (BombCell) vs paper

Per mouse, two consecutive days, match threshold 0.5, `intermediate` UniqueID tier.
"% tracked" = shared UniqueIDs ÷ units in the session with fewer units (Ext. Data Fig. 2b).

| mouse | KS units | KS tracked | KS % | BC units | BC tracked | BC % |
|---|---|---|---|---|---|---|
| AL032 | 278+270 | 124 | 45.9 | 275+259 | 113 | 43.6 |
| AV008 | 64+48 | 11 | 22.9 | 54+42 | 10 | 23.8 |
| CB016 | 355+308 | 89 | 28.9 | 268+198 | 25 | **12.6** |
| EB019 | 40+46 | 25 | 62.5 | 32+27 | 19 | 70.4 |
| JF067 | 100+75 | 35 | 46.7 | 61+48 | 19 | 39.6 |

Aggregate, against the paper's reported values:

| metric | ours (Kilosort) | ours (BombCell) | paper |
|---|---|---|---|
| unit retention | 37.4 ± 9.4% | **28.7 ± 10.6%** | **25.2 ± 10.2%** |
| % tracked across days (median ± m.a.d.) | 45.9 ± 16.6% | **39.6 ± 15.8%** | **42 ± 19%** |
| unexpected within-day matches | 0.08 ± 0.03% | 0.04 ± 0.01% | 0.2 ± 0.1% |
| unexpected within-day non-matches | 8.9 ± 2.1% | **6.8 ± 0.4%** | **4.2 ± 0.8%** |

Reading: switching to BombCell moved retention and the within-day non-match rate toward
the paper, and tightened the spread (m.a.d. 2.1 → 0.4). The headline tracking rate stayed
within the paper's interval both before and after — which is the point about the original
agreement being partly coincidental: the right answer emerged from the wrong input set.

**CB016 is an outlier and needs investigation.** It drops 28.9% → 12.6%, far more than any
other mouse. It is also the mouse with by far the most non-somatic units (147 and 172 of
744/699 clusters). Since we exclude non-somatic units to match the paper's MATLAB, and the
Python port would have kept them, CB016 is the mouse most sensitive to that choice. Worth
re-running it with `--include-non-somatic` to quantify the effect before drawing
conclusions.

## Still open

- Compare against the `Chronic/` concatenated Kilosort sort shipped alongside each mouse,
  to reproduce the 29.5% across-day disagreement figure.
- Pin down whether our within-day "unexpected non-match" proxy (cross-validated
  self-match rate) is definitionally the same as the paper's, which split each recording
  in half and compared against Kilosort's labels on 10 recordings.
- Functional validation (ISI-correlation and population-coupling AUCs) needs spike trains
  and stimulus data we have not yet touched.
