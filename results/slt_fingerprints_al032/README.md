# Per-unit SLT fingerprints, AL032 (deployed network)

Output of `slt_network/code/join_parts_streaming.py` for the deployed network `scale_s1to12_502030_search_s1`, run on
all 49.4 M spikes of the 3,367 Kilosort-good AL032 units in the 12 sessions (R = 4 sources, exponential footprint,
16 frozen atoms).

`pooled_spike_codebook_M16.npz` keys used by `scripts/make_figures.py` (`fig8_codebook`):

| key | shape | meaning |
|---|---|---|
| `omega` | 16 × 90 | the 16 atoms (identical to the shipped codebook) |
| `hist_weighted` | 3367 × 16 | fingerprint: each spike casts one vote, split over its sources by amplitude share |
| `hist_weighted_cv` | 3367 × 2 × 16 | the same, separately for the two halves of each unit's spikes |
| `session_id` | 3367 | session index 0–11 |
| `n_spikes` | 3367 | spikes per unit |
