# How the SLT feature enters pyDANT and UnitMatch

Written 2026-10-01 from the code that runs today (not from the older design notes in
`DANT/dant_al032/slt_dant_implementation.md`, which date from the tensor-SLT era).
BioRender schematics (drafts, 2026-10-01):
- UnitMatch path, **v4 (2026-10-02, current)**: https://app.biorender.com/illustrations/2b13557664b8876fbc0680a7?slideId=2962d83d-bf1b-a6a4-76e4-cb15096f75d3
  (v1, 2026-10-01: https://app.biorender.com/illustrations/bcaadde44f5d2eed230493f3?slideId=f3b63f23-b0eb-b152-ba11-16ea178dc47d)
- pyDANT path: https://app.biorender.com/illustrations/57653a4a543dcd19244f87cf?slideId=c7c7a951-bbe3-eac0-1360-c7b49d13672d

**One-line version.** Both trackers get the same per-unit atom histogram. pyDANT turns it into a
fifth similarity matrix whose weight its own LDA learns, and can down-weight it to near zero.
UnitMatch adds it as a seventh score with a fixed 1/7 share of the total score, plus its own
naive-Bayes likelihood, so it always counts.

## Shared front end

1. **Per spike**: the network explains each spike as up to R = 4 sources (site, one of 16
   temporal atoms, lag, amplitude).
2. **Per unit**: `DANT/dant_al032/code/join_parts_streaming.py` builds `hist_weighted`, an
   amplitude-weighted 16-bin atom histogram. Each spike casts one vote, split over its sources
   by amplitude share. Position and lag are dropped, so the feature is drift-invariant.
   The join also stores the same histogram for each unit's first and second half of spikes in
   time (CV halves).
3. **Pair similarity**: the Bhattacharyya coefficient (BC) of the square-rooted, normalised
   histograms ("weighted_sqrt_cosine", the gate-4 winner).

## pyDANT

| Step | Where | What |
|---|---|---|
| Matrix | `DANT/dant_al032/code/export_wgtsqrt_fisherz.py` (recipe `al032_NN/code/export_dominant_matrices.fisher_matrix`) | full-data BC → arctanh, cap 6, so it sits on the same scale as pyDANT's correlation features; re-validated against the submitted matrix before writing |
| Load | `DANT/pyDANT/pyDANT/IterativeClustering.py`, `'SLT'` branch (our ~45-line addition) | `clustering.features = [Waveform, AutoCorr, SLT]`, path `clustering.slt_similarity_path`; NaN → 0, symmetrised, diagonal inf, capped; subset to each shank's units on AL032 |
| Use | same file, `iterativeClustering` | 10 iterations of: weighted sum of the 3 features (start 1/3 each) → distance 1/(1 + tanh(s)) → HDBSCAN (max cluster size = n sessions) → LDA on "same cluster vs not" over nearby pairs (≤ 100 µm after motion) → new weights. Final threshold from the LDA |
| Not used | `motionEstimation.features = [Waveform, AutoCorr]` | SLT never moves the motion estimate |

Consequence: SLT counts only as much as the LDA lets it. It got about 0.11–0.16 weight in the
tensor era. The searched-selector histograms get 20–50% less weight than the submitted one
because they correlate more with the waveform feature (report
`al032_NN/reports/GATE_B_S1S2_TRACKING_DRIFT_2026-09-29.md` §8). That is the working
explanation for "no pyDANT gain" on both animals.

## UnitMatch

| Step | Where | What |
|---|---|---|
| Score | `DANT/unitmatch_sltnn/code/run_unitmatch_al032_sltnn.py`, `build_slt_score` | cross-validated: row i uses unit i's first half, column j unit j's second half, so the diagonal is a held-out self-match (UnitMatch's `get_threshold` needs this). BC → Hellinger √(1 − BC) → UnitMatch's own `metric_functions.re_scale`, which spreads the BC values (all squashed near 1) across the 0.01 kernel bins |
| Hook | UnitMatch's upstream `overlord.extract_metric_scores(extra_scores=)` (also used by DeepUnitMatch) | UnitMatch code unmodified |
| `--slt-mode add` (used for every reported arm) | | SLT joins the six built-in scores (amplitude, spatial decay, centroid, centroid distance, waveform, trajectory). It enters the **total score** (plain normalised sum, so 1/7), hence the candidate pairs, the expected match count and prior, and the pairs **drift correction** is estimated from (2 iterations). It then gets its own match / non-match **naive-Bayes kernel** (`get_parameter_kernels`) |
| `--slt-mode bayes_only` | | built-in scores alone set labels, prior and drift; SLT is only an extra likelihood |
| `--slt-mode none` | | reproduces plain UnitMatch (`unitmatch_shankfix`) exactly; fidelity control |

Consequence: UnitMatch cannot learn to ignore SLT. Every network tested adds pairs, on both
animals, and gained pairs have higher ISI correlation than lost ones.

## Side by side

| | pyDANT | UnitMatch |
|---|---|---|
| Similarity | full-data BC → Fisher z, cap 6 | cross-validated halves → Hellinger → `re_scale` |
| Weight | learned by LDA each iteration, can shrink to ~0 | fixed 1/7 of total score + own likelihood |
| Affects motion / drift | no | indirectly (helps choose the drift-estimation pairs) |
| Tracker code changed | yes (`'SLT'` branch in `IterativeClustering.py`) | no (`extra_scores` hook) |

So "SLT helps UnitMatch and not pyDANT" is partly a statement about how each tracker folds in
a feature, not only about the feature. For the standalone tracker (`slt_tracker/PLAN.md`),
UnitMatch's cross-validated self-match and per-feature likelihood is the closer template.

## Why the two halves (and what panels 2–3 should say)

The halves are **not** part of a cross-session comparison as such: unit i on day 1 vs unit j
on day 5 needs one histogram each. They exist for the **diagonal**. UnitMatch has no labels, so
`metric_functions.get_threshold` makes its own from within-session structure: a unit's first
half vs its second half is a known match (diagonal); two nearby units of the same session are
known non-matches (off-diagonal, same session). Cross-session pairs are masked out of that
step. The threshold where the two distributions separate sets the candidate pairs, the prior
and the drift-correction pairs. Without the split the diagonal would be BC = 1 by construction.
Every built-in score (BombCell's two CV-half waveforms) follows the same rule, so SLT does too.

Off the diagonal, i's first half vs j's second half is only a convention: a subsample that
keeps cross-session scores at the same noise level as the self-matches the threshold was
learned on. Using full histograms there would make the diagonal noisier than the pairs it is
applied to and miscalibrate the threshold.

Panel text (2026-10-02):
- **Panel 2:** "Split each unit's spikes into two halves in time → two histograms per unit."
- **Panel 3:** score matrix with the **diagonal highlighted** as "self-match: same unit, held-out
  half → known match, sets the threshold", and one off-diagonal cross-session cell as "unit i
  (day 1) vs unit j (day 5): one half each (cross-validation convention)".

## The UnitMatch schematic (BioRender v4, 2026-10-02)

Five panels: spike decomposition → per-unit histogram from each half of the spikes in time →
cross-validated score (BC = Σ√(p·q) → Hellinger √(1 − BC) → `re_scale`; heatmap with the
diagonal labelled as the self-match that sets the threshold, and one cross-session cell
labelled "one half each (cross-validation convention)") → UnitMatch (six built-in scores +
SLT; branch A total score → threshold from diagonal vs same-session neighbours → drift
correction ×2, branch B naive Bayes) → output (P > 0.5, units linked across days).

Fixed relative to v1 (via v2–v3): the halves are explained by their role (above); "trajectory"
added (six built-in scores); panel 1 caption replaced by "spike on 10 probe channels / each
spike = up to 4 sources (site, atom, lag, amplitude)"; panel 3 states the BC formula and what
`re_scale` does. v3 had dropped the drift-correction box; v4 restores it.

Left to fix in the editor:
- panel 4 branch A: the box after the "threshold / candidate pairs" arrow repeats
  "threshold (from diagonal vs same-session neighbours)"; it should read "candidate pairs",
  with the threshold wording only on the arrow;
- panel 2 has "first half / second half" under the histograms but not the caption "Split
  each unit's spikes into two halves in time → two histograms per unit".

## The pyDANT schematic (BioRender draft v1)

Panels: spike decomposition → one full-data histogram → BC → Fisher z (cap 6) → SLT matrix →
pyDANT (top: motion from Waveform + AutoCorr only, SLT crossed out → nearby pairs ≤ 100 µm;
bottom: Waveform + AutoCorr + SLT → weighted sum → distance → HDBSCAN → LDA → new weights,
×10, with a small learned-SLT-weight bar) → clusters linked across days. Defects to fix:
- the distance box reads "1 + tanh(s)"; it is **1 / (1 + tanh(s))**;
- panel 1 caption "~ representative extracellular spike 10 probe channels" is garbled;
- panel 5 omits that the final match threshold comes from the last LDA.
