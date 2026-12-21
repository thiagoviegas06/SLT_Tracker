# SLT inside UnitMatch and pyDANT: the math

Nov 2, 2026 · @Thiago

## Purpose, data and notation

SLT enters both trackers as the same per-unit object: a 16-bin atom-usage histogram, compared between units by the Bhattacharyya coefficient. This document writes out the math of that feature, of UnitMatch and pyDANT themselves, and of exactly where the feature is inserted into each.

**Data.** AL032, Neuropixels 2.0, 4 shanks × 96 contacts (2 columns 32 µm apart, 48 rows at 15 µm pitch). 12 sessions spanning days 0–195, 3,367 Kilosort-good units, 49,371,491 spikes. AL031 (single shank, 13 sessions, 929 units) is the cross-animal check. Every tracker runs per shank; a spike never spans shanks.

| Symbol | Meaning |
| --- | --- |
| s, s′ | sessions (recording days) |
| i, j | units (Kilosort clusters); i ∈ s means unit i was recorded in session s |
| n | a spike; n ∈ i means spike n belongs to unit i |
| C | contacts of one shank (96) |
| T | samples per waveform window |
| x\_n ∈ ℝ^{C×T} | the band-passed, CMR-referenced snippet of spike n |
| M = 16 | number of temporal atoms in the SLT codebook |
| R = 4 | maximum number of sources per spike |
| K = 512 | number of spatial sites in the SLT spatial dictionary |
| h\_i ∈ Δ^{M−1} | the SLT atom histogram of unit i (a probability vector) |
| h\_i^{(1)}, h\_i^{(2)} | the same histogram built from the first / second half of unit i's spikes in time (CV halves) |
| S^{(f)}\_{ij} | a similarity matrix for feature f between units i and j |
| BC, H | Bhattacharyya coefficient and Hellinger distance |

## 1. The SLT per-spike model

SLT explains each spike as a sum of up to R = 4 sources. Each source is a spatial footprint (one of K = 512 sites) times a time-shifted temporal atom (one of M = 16), with a non-negative amplitude. The network used for tracking is NN4 (`V4Net`) with the searched selector.

**Input.** A 10-channel × 90-sample snippet x\_n per spike (300–6000 Hz band-pass, global-median CMR, trough at sample 44). C below means those 10 channels.

**Forward model.** For spike n with sources r = 1 … R:

```latex
\hat{x}_n(c,t) \;=\; \sum_{r=1}^{R} a_{nr}\, g_{k_{nr}}(c)\, \psi_{q_{nr}}\!\left(t-\tau_{nr}\right),\qquad a_{nr}\ge 0
```

| Symbol | Meaning |
| --- | --- |
| k\_{nr} ∈ {1 … 512} | spatial site of source r (predicted by the network) |
| g\_k(c) | spatial footprint of site k on contact c: an L2-normalised exponential kernel exp(−d(c, p\_k)/λ\_k), p\_k the site position, λ\_k its decay length (0.5–77 µm) |
| q\_{nr} ∈ {1 … 16} | temporal atom index |
| ψ\_q(t) | atom q: a 90-sample waveform aligned at the trough (sample 44), unit norm |
| τ\_{nr} ∈ {−45 … 45} | lag in samples, one shared lag per source (1-sample grid) |
| a\_{nr} | amplitude, from non-negative least squares |

**Codebook.** The 16 atoms are extracted once and frozen. On 200,000 fit-block spikes: align on the peak channel, split by polarity (11 trough-first, 5 up-first), run spherical k-means within each family, and keep every atom within a 35° cone of its family's mean shape. Effective rank 2.33; only 11 of the 16 atoms are ever selected on AL032.

**Greedy searched selection.** Sources are added one at a time to the residual. With e\_n^{(0)} = x\_n and the site k\_r taken from the network:

```latex
(q_r,\tau_r) \;=\; \arg\min_{q\in\{1..16\},\;\tau\in\{-45..45\}}\; \min_{a\ge 0}\; \big\| e_n^{(r-1)} - a\, g_{k_r}\otimes S_{\tau}\psi_q \big\|_2^2
```

```latex
\mathbf{a}_n \;=\; \arg\min_{\mathbf{a}\ge 0}\; \Big\| x_n - \sum_{s\le r} a_s\, g_{k_s}\otimes S_{\tau_s}\psi_{q_s}\Big\|_2^2,\qquad e_n^{(r)} = x_n-\hat x_n^{(r)}
```

S\_τ shifts the atom by τ samples. After each new source all amplitudes are refitted. Two sources of one spike must be separated by min\_sep = 4 (the files disagree on whether this is µm or a site count). The old ("deployed") selector instead let the network predict the atom and a separate lag per atom.

**Training objective and score.** The network is trained to minimise reconstruction error. It is scored by the variance explained (VE) on held-out spikes:

```latex
\mathrm{VE} \;=\; 1-\frac{\sum_n \| x_n-\hat x_n\|_2^2}{\sum_n \|x_n\|_2^2}
```

Searched selector: VE 0.788 ± 0.001 on session-1 validation and 0.787–0.811 over all 12 sessions, against 0.687 for the deployed selector. Training used 2019-11-21 only (first 80% of the recording). The spatial dictionary was fitted on all 12 sessions, so the model is transductive in space.

**What the trackers get.** For every spike, the tuple (k\_{nr}, q\_{nr}, τ\_{nr}, a\_{nr}) for r ≤ 4. The tracker feature uses only the atom index q and the amplitude a. Site, position and lag are dropped, so the feature does not move when the probe drifts.

## 2. The SLT unit feature

Each unit becomes a probability vector over the 16 atoms. Two units are compared by the Bhattacharyya coefficient of their vectors. Both trackers receive this same object; they differ only in the final transform.

**Step 1 — amplitude-share vote.** Each spike casts exactly one vote, split over its active sources in proportion to amplitude:

```latex
w_{nr} \;=\; \frac{a_{nr}}{\sum_{r'} a_{nr'}},\qquad \sum_r w_{nr}=1
```

**Step 2 — unit histogram.** Sum the votes per atom over all spikes of unit i, then normalise:

```latex
c_i[q] \;=\; \sum_{n\in i}\sum_{r=1}^{R} w_{nr}\,\mathbb{1}[q_{nr}=q],\qquad h_i[q] \;=\; \frac{c_i[q]}{\sum_{q'} c_i[q']}
```

The total mass equals the spike count to within 8.5e-05. Pseudocount 0 in every deployed run.

**Step 3 — CV halves.** Unit i's spikes are ordered in time and split at the middle: half 1 = first ⌊N\_i/2⌋ spikes, half 2 = the rest. The same formula gives h\_i^{(1)} and h\_i^{(2)}.

**Step 4 — square-root embedding.** √h\_i is a unit vector in ℝ^16, so a dot product of two embeddings is the Bhattacharyya coefficient:

```latex
\mathrm{BC}(h_i,h_j) \;=\; \big\langle \sqrt{h_i},\sqrt{h_j}\big\rangle \;=\; \sum_{q=1}^{16}\sqrt{h_i[q]\,h_j[q]} \;\in [0,1]
```

The code calls this `weighted_sqrt_cosine`. It won the within-session gate against plain cosine and against one-hot (dominant-source) histograms. Its distance form is the Hellinger distance:

```latex
H(h_i,h_j) \;=\; \sqrt{1-\mathrm{BC}(h_i,h_j)}
```

**Step 5a — pyDANT form (full data, Fisher z).**

```latex
S^{\mathrm{SLT}}_{ij} \;=\; \operatorname{artanh}\!\Big(\min\big\{\mathrm{BC}(h_i,h_j),\,\tanh 6\big\}\Big),\qquad S^{\mathrm{SLT}}_{ii} = +\infty
```

The cap at 6 matches pyDANT's own features (tanh 6 ≈ 0.999988). This is `SLT_similarity_matrix_wgtsqrt_fisherz.npy`.

**Step 5b — UnitMatch form (cross-validated, rescaled).** Row i uses unit i's first half; column j uses unit j's second half:

```latex
\mathrm{BC}^{\mathrm{cv}}_{ij} \;=\; \big\langle \sqrt{h_i^{(1)}},\sqrt{h_j^{(2)}}\big\rangle,\qquad H^{\mathrm{cv}}_{ij}=\sqrt{1-\mathrm{BC}^{\mathrm{cv}}_{ij}},\qquad \mathrm{SLT}_{ij} \;=\; \rho\!\left(H^{\mathrm{cv}}\right)_{ij}
```

ρ is UnitMatch's `re_scale` (Section 3). The diagonal is then a genuine held-out self-match, which UnitMatch's threshold step needs. The Hellinger step spreads the values: raw BC has diagonal median 0.9995 and off-diagonal median 0.94, so without it nearly every pair would fall into the top one or two of UnitMatch's 0.01-wide bins.

**Properties that matter later.**

- **Drift-invariant:** no position or lag enters, so neither tracker's drift correction touches it.
- **Cannot say "different":** BC ≥ 0 always, and none of 5.19 M cross-session pairs is negative after Fisher z (12.4% are for Waveform). The feature can raise a pair's similarity, but cannot veto it.
- **Sparse units look similar to everything** at pseudocount 0: Fisher z 1.81 in the bottom spike-count decile vs 1.54 in the top.
- **Discrimination:** held-out cross-session AUC 0.8996 (positives from vanilla pyDANT links); within-unit across-session median BC 0.9957 vs 0.8904 for same-session, same-shank rivals.

## 3. UnitMatch: the formulas

UnitMatch scores every unit pair on six waveform-derived similarities, sums them into a total score, and uses that score to create its own pseudo-labels. A naive-Bayes classifier then gives P(match). All pairs are cross-validated: row i uses unit i's first half, column j uses unit j's second half, so the diagonal (i, i) is a true held-out self-match. Source: UnitMatchPy upstream @ `95b6fed` (`overlord.py`, `metric_functions.py`, `param_functions.py`, `bayes_functions.py`), unmodified.

**Inputs.** For every unit i and CV half v ∈ {1, 2}: the BombCell mean waveform W\_i^{(v)} ∈ ℝ^{T×C}, T = 82 samples, C = 384 contacts at positions p\_c. Spike window waveidx = samples 33–55, peak sample t\* = 41. Defaults: max\_dist 100 µm, neighbour\_dist 50 µm, channel\_radius 150 µm, bin width 0.01, smoothing window 9, match threshold 0.5.

### 3.1 Per unit-half parameters

**Spatial decay.** Over contacts c within 150 µm of the peak contact m\_i, with d\_c the distance to m\_i, fit an exponential to the peak-sample amplitude:

```latex
|W_i(t^*,c)| \approx p_1\,e^{-p_2 d_c},\qquad \text{decay\_fit}_i = p_2,\qquad \text{decay}_i=\operatorname{mean}_c \frac{|W_i(t^*,c)|}{d_c},\qquad d_{10,i} = \min\!\Big(\frac{\ln 10}{p_2},\,150\Big)
```

**Centroid** (amplitude-weighted, contacts within d\_{10} of m\_i, footprint f\_c = max\_t |W\_i(t, c)|):

```latex
\mu_i \;=\; \frac{\sum_c f_c\,p_c}{\sum_c f_c}
```

**Weighted average waveform and amplitude.** With weights ω\_c = (d\_{10} − ‖p\_c − μ\_i‖)/d\_{10}:

```latex
\bar w_i(t) = \frac{\sum_c \omega_c\,W_i(t,c)}{\sum_c \omega_c},\qquad A_i = \bar w_i(t^*)\ \ \text{(after aligning the halves by cross-correlation and the peak to } t^*)
```

**Per-time-point centroid (the trajectory).** For every t where |w̄\_i(t)| > 0.25 |A\_i|, then Gaussian-smoothed in time (σ = 1 sample):

```latex
\mu_i(t) \;=\; \frac{\sum_c |W_i(t,c)|\,p_c}{\sum_c |W_i(t,c)|}
```

Every position comparison is also done with the x coordinate mirrored, and the smaller distance is kept (written min\_flip).

### 3.2 The rescaling map ρ

Every distance-like matrix D becomes a similarity in \[0, 1\]:

```latex
\rho(D)_{ij} \;=\; \operatorname{clip}_{[0,1]}\!\left(\frac{Q_{0.99}(D)-D_{ij}}{Q_{0.99}(D)-\min D}\right)
```

Q\_{0.99} is the 99th percentile over all pairs. The most similar pair maps to 1; everything beyond the 99th-percentile distance maps to 0.

### 3.3 The six scores

| Score | Formula (i = half 1, j = half 2) |
| --- | --- |
| amp\_score | ρ(√D), D\_ij = \|A\_i − A\_j\| / mean(\|A\_i\|, \|A\_j\|) |
| spatial\_decay\_score | the same with decay\_i in place of A\_i |
| waveform\_score | ½(corr + mse). corr = artanh r\_ij min-max scaled between its 0.5th and 99.5th percentiles; r\_ij = Pearson r of w̄\_i and w̄\_j over waveidx. mse = ρ(√MSE) of the min-max-normalised w̄ |
| centroid\_dist | clip(1 − (d\_ij − d\_min)/(100 − d\_min)), d\_ij = min\_flip ‖μ\_i(t\*) − μ\_j(t\*)‖ |
| centroid\_overlord\_score | ½(recentered + var). recentered = ρ(min\_flip mean\_t ‖(μ\_i(t) − μ\_i) − (μ\_j(t) − μ\_j)‖); var = ρ(√ min\_flip Var\_t ‖μ\_i(t) − μ\_j(t)‖) |
| trajectory\_score | ½(angle + dist). Step length δ\_i(t) = ‖μ\_i(t+1) − μ\_i(t)‖; direction θ\_i(t) = Σ over axis pairs arctan(\|Δa\|/\|Δb\|), counted where δ ≥ 0.1. angle = ρ(min\_flip Σ\_t \|θ\_i − θ\_j\|), dist = ρ(√ min\_flip Σ\_t \|δ\_i − δ\_j\|) |

Amplitude, decay and waveform scores are fixed. The three position scores are recomputed after drift correction.

### 3.4 Total score and pseudo-labels

```latex
T_{ij} \;=\; \frac{\Sigma_{ij}-\min\Sigma}{\max\Sigma-\min\Sigma},\qquad \Sigma_{ij} \;=\; \sum_{f\in\mathcal F} S^{f}_{ij}
```

With the six built-in scores, each one carries a fixed 1/6 share of T.

**Threshold from the self-matches.** Keep same-session pairs whose centroids are < 50 µm apart. H\_d is the histogram of the diagonal T\_ii (unit vs its own other half); H\_nd is the histogram of the off-diagonal pairs (same-session neighbours, i.e. known different units). Both use 0.01 bins and are smoothed.

```latex
\theta \;=\; \min\{\,b \;:\; H_d(b) > H_{nd}(b),\ b>0.6\,\}
```

On the first pass (before drift correction), cross-session pairs score lower than same-session ones. So θ is lowered by the gap between the mean below-θ score of same-session pairs (μ\_w) and of cross-session pairs (μ\_a), if μ\_a < μ\_w:

```latex
\theta \leftarrow \theta-|\mu_w-\mu_a|
```

**Expected matches and labels.** P is the set of pairs whose centroids are < 100 µm apart:

```latex
n_{\mathrm{exp}} \;=\; \#\{(i,j)\in\mathcal P: T_{ij}>\theta\},\qquad \theta' = Q_{\,1-n_{\mathrm{exp}}/|\mathcal P|}\big(T|_{\mathcal P}\big),\qquad L_{ij}=\mathbb 1[T_{ij}>\theta']
```

L is UnitMatch's pseudo-label ("candidate pair"). It is used as the training label of the classifier below.

### 3.5 Drift correction

With niter = 2, the first pass's candidate pairs drive one correction. For consecutive sessions s → s+1, take the candidate pairs across them and keep each unit's best pair by T. The shift is the median centroid difference, applied cumulatively:

```latex
\Delta_{s\to s+1} \;=\; \operatorname{median}_{(i,j)}\big(\bar\mu_i-\bar\mu_j\big),\qquad \mu_j \leftarrow \mu_j+\Delta_{s\to s+1}\quad (j\in s+1)
```

μ̄ averages the two CV halves. The shift is computed per shank when each shank has ≥ 15 pairs, and is added to every μ\_j and μ\_j(t) of session s+1. The position scores are then recomputed and T, θ, n\_exp and L are rebuilt.

### 3.6 Naive Bayes

For each score f and class ℓ ∈ {0, 1}, the kernel is the histogram of S^f over pairs with L = ℓ (100 bins, smoothed with window 9, normalised). The smallest non-zero value is added to every bin ("add one"):

```latex
K_{f,\ell}(b) \;\propto\; \operatorname{smooth}_9\Big(\#\{(i,j): L_{ij}=\ell,\ S^f_{ij}\in b\}\Big) + \epsilon_{f,\ell}
```

Prior and posterior, with N = number of units (prior as set in our runner):

```latex
\pi_1=\frac{n_{\mathrm{exp}}}{N^2},\quad \pi_0=1-\pi_1,\qquad P(\text{match}\mid S_{ij}) \;=\; \frac{\pi_1\prod_f K_{f,1}\big(b(S^f_{ij})\big)}{\sum_{\ell\in\{0,1\}}\pi_\ell\prod_f K_{f,\ell}\big(b(S^f_{ij})\big)}
```

b(·) is the nearest of the 100 bin centres.

### 3.7 From probabilities to tracked units

- **Link:** P > 0.5 in both directions (i→j and j→i, i.e. both CV orderings), after an ISI check.
- **Unique IDs:** links are visited in descending mean P and merged into groups.
  - **Liberal:** merge on any link.
  - **Conservative:** merge only if every unit of one group links to every unit of the other.
  - **Intermediate** (this project's convention): a middle rule.
- **Counts:** "pairs" = cross-session pairs with P > 0.5 (6,847 for the shank-fixed baseline). "UIDs" = groups. The two counts can disagree on deltas.

## 4. SLT inside UnitMatch

SLT enters UnitMatch as a seventh score matrix through the upstream `extra_scores` hook. UnitMatch's code is not modified. The runner is `DANT/unitmatch_sltnn/code/run_unitmatch_al032_sltnn.py`; the score is `build_slt_score` there, i.e. Section 2, Step 5b:

```latex
S^{\mathrm{SLT}}_{ij} \;=\; \rho\Big(\sqrt{1-\langle \sqrt{h_i^{(1)}},\sqrt{h_j^{(2)}}\rangle}\Big)
```

Like amp\_score, it is computed once and is not touched by drift correction. Three modes decide where it enters.

### 4.1 `--slt-mode add` (every reported UnitMatch + SLT arm)

SLT joins the feature set before anything else is computed, F = {6 built-in} ∪ {SLT}:

```latex
\Sigma^{\mathrm{add}}_{ij} \;=\; \sum_{f=1}^{6} S^f_{ij} \;+\; S^{\mathrm{SLT}}_{ij},\qquad T^{\mathrm{add}} = \operatorname{minmax}\big(\Sigma^{\mathrm{add}}\big)
```

So SLT carries a fixed 1/7 share of T. Through T it changes every downstream step:

1. the threshold θ and the expected count n\_exp (Section 3.4);
2. the pseudo-labels L, which are the classifier's training labels;
3. the pairs used for drift correction (Section 3.5);
4. the prior π\_1 = n\_exp / N²;
5. the likelihood, as a seventh factor:

```latex
P(\text{match}\mid S_{ij}) \;=\; \frac{\pi_1\,K_{\mathrm{SLT},1}\!\big(S^{\mathrm{SLT}}_{ij}\big)\prod_{f=1}^{6}K_{f,1}(S^f_{ij})}{\sum_{\ell}\pi_\ell\,K_{\mathrm{SLT},\ell}\!\big(S^{\mathrm{SLT}}_{ij}\big)\prod_{f=1}^{6}K_{f,\ell}(S^f_{ij})}
```

### 4.2 `--slt-mode bayes_only`

T, θ, n\_exp, L, the prior and drift are computed from the six built-in scores alone, exactly as plain UnitMatch. SLT only adds the factor K\_{SLT,ℓ} to the likelihood. This isolates what the feature adds to the classifier without letting it choose its own labels or prior.

### 4.3 `--slt-mode none`

No SLT. Reproduces the shank-fixed UnitMatch run exactly (fidelity control).

### 4.4 Why `add` inflates pair counts: the prior

In `add` mode, a feature that slightly raises S for non-matching pairs raises T for many pairs. More pairs clear θ, so n\_exp rises, and with it the prior π\_1:

```latex
\frac{P(\text{match})}{P(\text{no match})} \;=\; \underbrace{\frac{\pi_1}{\pi_0}}_{\text{grows with } n_{\mathrm{exp}}}\;\prod_f \frac{K_{f,1}(S^f)}{K_{f,0}(S^f)}
```

A larger prior lifts every posterior. Pairs that sat just under 0.5 cross it: km35's added pairs have median P 0.43 with the SLT codebook and 0.57 with km35. Across all 16 codebook arms of L4/L5, the final pair count follows n\_exp with r = 0.96 (about 0.5 pairs per expected match). So in `add` mode, **more UnitMatch pairs is not evidence of a better feature.** UnitMatch also cannot learn to ignore SLT: its 1/7 share is fixed.

### 4.5 Earlier route: SLT as UnitMatch's position (September)

Before the histogram, SLT replaced UnitMatch's own centroid. For every unit, μ\_i ← the median SLT position of its spikes. The trajectory μ\_i(t) was shifted by the same offset:

```latex
\mu_i(t) \leftarrow \mu_i(t) + \big(\mu^{\mathrm{SLT}}_i - \mu_i(t^*)\big)
```

This changes centroid\_dist and the 100 µm candidate gate; centroid\_var, the recentered score and the trajectory are unchanged by construction. Result: 502 → 506 multi-session UIDs (best of 19 localizer variants: 516), with about 7% fewer cross-session pairs. Treated as a null.

## 5. pyDANT: the formulas

pyDANT has three stages:

1. It turns each feature into a Fisher-z similarity matrix.
2. It alternates density clustering (HDBSCAN) with linear discriminant analysis (LDA), which re-weights the features.
3. It estimates probe motion from the matched pairs and corrects the waveforms, repeating until the match count stops rising.

The last clustering defines the matches. Source: pyDANT v1.1.4 (`7412405`), files `IterativeClustering.py`, `MotionEstimation.py`, `ComputeWaveformFeatures.py`, `AutoCuration.py`. Run per shank. Settings used: features \[Waveform, AutoCorr\], max\_distance 100 µm, n\_iter 10, 2 motion templates, constant motion per session (no linear term).

### 5.1 Feature similarities (all on the Fisher-z scale, cap 6)

With z(r) = artanh(clip(r, −tanh 6, tanh 6)):

**Waveform.** U\_i is unit i's motion-corrected mean waveform on the 38 contacts nearest its peak contact (same shank), flattened, for each of 2 motion templates m. The template maximum is kept and the matrix symmetrised by elementwise max:

```latex
S^{\mathrm{W}}_{ij} \;=\; \max_{m}\, \max\Big\{ z\big(\operatorname{corr}(U^{(m)}_i,U^{(m)}_j)\big),\; z\big(\operatorname{corr}(U^{(m)}_j,U^{(m)}_i)\big)\Big\}
```

**AutoCorr.** a\_i = unit i's autocorrelogram over ±300 ms in 1 ms bins, Gaussian-smoothed (σ = 5 ms) on each side of zero lag, scaled to max 1:

```latex
S^{\mathrm{AC}}_{ij} \;=\; z\big(\operatorname{corr}(a_i,a_j)\big),\qquad S^{f}_{ii}=+\infty
```

ISI and PETH features exist but are not used here.

### 5.2 Candidate pairs

Only pairs whose motion-corrected depths are close enter the LDA. With y\_i the unit's depth and m\_s(y) the motion of session s:

```latex
\mathcal P \;=\; \big\{(i,j),\ i<j \;:\; \big|\,(y_i - m_{s_i}(y_i)) - (y_j - m_{s_j}(y_j))\,\big| \le 100\ \mu\text{m}\big\}
```

### 5.3 Iterative HDBSCAN + LDA

Start with equal weights β\_f = 1/F. Then, for iterations t = 1 … 10:

```latex
S_{ij} \;=\; \sum_f \beta_f\, S^f_{ij},\qquad D_{ij} \;=\; \frac{1}{1+\tanh S_{ij}},\qquad D_{ii}=0
```

1. **HDBSCAN** on the precomputed distance D, with min\_samples = 1, min\_cluster\_size = 2 and **max\_cluster\_size = number of sessions** (12). Label each candidate pair y\_ij = 1 if both units land in the same cluster.
2. **LDA.** Fit a linear discriminant on the feature vectors s\_ij = (S^f\_ij)\_f over pairs in P, with labels y\_ij. The coefficient vector is γ, the intercept γ\_0.
3. **Re-weight:**

```latex
\beta_f \;\leftarrow\; \frac{\gamma_f}{\sum_{f'}\gamma_{f'}}
```

4. Stop early if the weights change by less than 1e-8 in total.

**Final threshold.** LDA calls a pair a match when γ·s + γ\_0 > 0. In weight units this is:

```latex
\sum_f \beta_f S^f_{ij} \;>\; \vartheta,\qquad \vartheta \;=\; -\frac{\gamma_0}{\sum_f\gamma_f}
```

(the code writes it as γ\_0/(−γ\_1)·β\_1, which is the same number).

### 5.4 Motion estimation

Take pairs that are in one HDBSCAN cluster, have S > ϑ and come from different sessions. With Δy\_k = y\_{j} − y\_{i} for pair k between sessions s\_i, s\_j, fit one constant m\_s per session by least squares, centred to mean zero:

```latex
\hat m \;=\; \arg\min_{m}\; \sum_k \Big(\big(m_{s_j}-m_{s_i}\big)-\Delta y_k\Big)^2,\qquad \sum_s m_s = 0
```

A 95% CI comes from 100 bootstrap resamples of the pairs. (With linear\_correction on, m\_s(y) = 0.001·b\_s·y + c\_s; not used here.)

**Waveform correction.** Each unit's waveform is re-estimated at its motion-corrected position by Kriging interpolation over the contacts, for each of 2 motion templates spanning the motion range. The loop re-clusters with the corrected waveforms and stops when the match count drops (up to 15 rounds).

### 5.5 Curation and output

1. **One unit per session per cluster.** While two units of one session share a cluster, the one with the lower mean similarity to the rest is removed.
2. **Auto-split.** Within each cluster, keep the edges with S > ϑ and split into connected components.
3. **Drop singletons.**

Matched pairs = all unit pairs inside a final cluster (7,360 cross-session pairs for vanilla AL032).

## 6. SLT inside pyDANT

SLT enters pyDANT as a precomputed third feature in the final clustering only. Its weight is learned by pyDANT's own LDA, and motion estimation never sees it.

**Loading.** A \~45-line `'SLT'` branch in `IterativeClustering.py` (`_loadPrecomputedSimilarity`) reads `clustering.slt_similarity_path`, the matrix of Section 2, Step 5a, on the global 3,367-unit axis. It then applies pyDANT's own conventions:

```latex
S^{\mathrm{SLT}} \leftarrow \big[S^{\mathrm{SLT}}\big]_{\text{shank}},\quad \mathrm{NaN}\to 0,\quad S^{\mathrm{SLT}}\leftarrow \tfrac12\big(S^{\mathrm{SLT}}+S^{\mathrm{SLT}\top}\big),\quad S^{\mathrm{SLT}}_{ii}=+\infty,\quad S^{\mathrm{SLT}}\leftarrow\min(S^{\mathrm{SLT}},6)
```

The first step subsets the matrix to the shank's units with `original_unit_indices.npy`.

**Where it acts.** Settings `clustering.features = [Waveform, AutoCorr, SLT]` (`settings_al032_slt_nn.json`) and `motionEstimation.features = [Waveform, AutoCorr]`. So:

```latex
S_{ij} \;=\; \beta_{\mathrm W}\,S^{\mathrm W}_{ij} \;+\; \beta_{\mathrm{AC}}\,S^{\mathrm{AC}}_{ij} \;+\; \beta_{\mathrm{SLT}}\,S^{\mathrm{SLT}}_{ij},\qquad \beta^{(0)} = \big(\tfrac13,\tfrac13,\tfrac13\big)
```

That S then feeds HDBSCAN through D = 1/(1 + tanh S), the LDA re-weighting, the threshold ϑ and curation (Sections 5.3–5.5). The motion m\_s and the waveform correction are those of the vanilla run, because motion is estimated from Waveform + AutoCorr only. Pairs move only through clustering.

**The learned weight.** After 10 iterations, β\_SLT = γ\_SLT / Σγ:

| Feature arm | β\_SLT on shanks 0 / 1 / 2 / 3 |
| --- | --- |
| Tensor-era histogram (hybrid) | 0.159 / 0.145 / 0.163 / 0.111 |
| Submitted NN4 histogram | 0.188 / 0.194 / 0.172 / 0.115 |
| Searched-selector s1 histogram | 0.140–0.151 / 0.098–0.118 / 0.138–0.144 / 0.049–0.058 |
| SLT + AutoCorr only (no Waveform) | 0.865 / 0.967 / 0.849 / 0.886 |

LDA's γ is Σ\_w⁻¹(μ\_1 − μ\_0), with Σ\_w the within-class covariance of the feature vectors. A feature correlated with Waveform shares its discriminative direction, so its own γ shrinks. The searched-selector histogram correlates more with waveform similarity (Spearman 0.27–0.28 vs 0.21) and gets 20–50% less weight, despite a slightly higher AUC alone (0.918–0.923 vs 0.910). Once Waveform is removed, SLT takes nearly all the weight.

**Several SLT inputs at once (10-12).** Features named `SLT_<tag>` are loaded the same way from `clustering.slt_similarity_paths`, each with its own β:

```latex
S_{ij} \;=\; \beta_{\mathrm W}S^{\mathrm W}_{ij}+\beta_{\mathrm{AC}}S^{\mathrm{AC}}_{ij}+\sum_{g\in\{\text{atom},\,\text{lag},\,\text{cfg}\}}\beta_g S^{g}_{ij}
```

LDA then gave atom and cfg negative weights (a lag-minus-atom contrast). No combination beat the single atom histogram (7,503–7,554 vs 7,574 pairs).

**Results on AL032 (12 sessions, 66 session pairs).**

| Arm | Features in clustering | Cross-session pairs |
| --- | --- | --- |
| Vanilla pyDANT | W, AC | 7,360 |
| Hybrid, tensor histogram | W, AC, SLT | 7,466 |
| **Submitted: NN4 histogram** | W, AC, SLT | **7,574** (+214) |
| Atom + lag descriptor | W, AC, SLT | 7,554 |
| Searched-selector s1 | W, AC, SLT | 7,367 |
| SLT + AutoCorr only | AC, SLT | 3,164 |
| SLT only | SLT | 2,817 |

Noise level: about ±180 pairs (bootstrap over tracks). The +214 is just above it. The SLT-only arms keep a core that UnitMatch agrees with on \~69% of pairs, but recall only 25–31% of vanilla's pairs: SLT alone is high-precision and low-recall.

## 7. Side by side: why SLT helps UnitMatch and not pyDANT

The same histogram adds 1,000+ pairs in UnitMatch and \~200 or none in pyDANT. The main reason is mechanical: UnitMatch gives it a fixed share and a prior that grows with it, while pyDANT learns a weight that shrinks when it repeats Waveform.

|  | UnitMatch + SLT (`add`) | pyDANT + SLT |
| --- | --- | --- |
| Feature form | ρ(Hellinger) of CV halves, in \[0, 1\] | artanh(BC), full data, cap 6 |
| Weight | fixed: 1/7 of T | learned: β\_SLT = γ\_SLT/Σγ, 0.05–0.19 |
| Enters labels? | yes: L = 1\[T > θ′\] | yes: HDBSCAN on D = 1/(1 + tanh S) |
| Enters prior / threshold? | yes: n\_exp, π\_1, θ | yes: ϑ = −γ\_0/Σγ |
| Enters drift? | yes: candidate pairs for Δ | no: motion from W + AC only |
| Can be switched off by the model? | no | yes, LDA can drive β to 0 |
| Redundancy with Waveform | ignored (naive Bayes assumes independence) | penalised through Σ\_w⁻¹ |

**Results.**

| Dataset | Tracker | Without SLT | With SLT |
| --- | --- | --- | --- |
| AL032, 12 sessions | UnitMatch (pairs, P > 0.5) | 6,847 | 8,204 (`add`), 8,760 (`bayes_only`); +1,384 by UIDs |
| AL032, 12 sessions | pyDANT | 7,360 | 7,574 (submitted), 7,367 (searched) |
| AL032, 11-21 → 11-22 | UnitMatch | 140 | 156 |
| AL032, 11-21 → 11-22 | pyDANT | 123 | 132 |
| AL031, single shank | UnitMatch | 1,149 | 1,415–1,678 |
| AL031, single shank | pyDANT | 1,315 | 1,273–1,331 |

**Reading.**

1. **UnitMatch counts follow its prior.** Pair count vs n\_exp: r = 0.96 over 16 codebook arms (Section 4.4). Codebooks that differ by \~1,300 pairs differ by ≤ 0.01 in feature-only AUC.
2. **pyDANT discounts redundancy.** SLT carries part of the information already in Waveform, so LDA gives it a small β, and a more waveform-like histogram gets less.
3. **Neither count is accuracy.** There is no ground truth. Quality checks so far:
   - ISI correlation of gained vs lost pairs (0.968 vs 0.805 in the two-session UnitMatch test, but 0.754 vs 0.867 in another seed comparison);
   - agreement with the other tracker.
4. **Fair next test (not run):** UnitMatch `bayes_only` for every arm, scored against trusted pairs (the 356 pairs both trackers agree on, E2) instead of raw counts.

Of the submitted result's +1,003 pairs over UnitMatch, 789 (79%) come from using pyDANT and 214 (21%) from adding SLT.

## Sources

All paths under `/scratch/tjv235/lab_research/fall_2026/ICLR_push/`.

| What | Where |
| --- | --- |
| UnitMatch code (upstream, unmodified) | `kilosort/UnitMatch/UnitMatchPy/UnitMatchPy/{overlord,metric_functions,param_functions,bayes_functions,assign_unique_id,default_params}.py` |
| UnitMatch + SLT runner, `build_slt_score`, modes | `DANT/unitmatch_sltnn/code/run_unitmatch_al032_sltnn.py` |
| pyDANT code with the SLT branch | `DANT/pyDANT/pyDANT/{IterativeClustering,MotionEstimation,ComputeWaveformFeatures,AutoCuration}.py` |
| pyDANT settings with SLT | `DANT/dant_al032/code/settings_al032_slt_nn.json` |
| Histogram votes and CV halves | `DANT/dant_al032/code/join_parts_streaming.py`, `join_multipole_to_units.py` |
| BC, embeddings, Fisher z | `DANT/dant_al032/code/build_multipole_slt_similarity.py`, `export_wgtsqrt_fisherz.py` |
| SLT model and searched selector | `al032_NN/SEARCHED_SELECTOR_METHOD.md` |
| Integration write-ups | `al032_NN/SLT_TRACKER_INTEGRATION.md`, `al032_NN/SLT_UNITMATCH_EXPLAINER.md`, `DANT/dant_al032/slt_dant_implementation.md` |
| Results | `MASTER.md`, `NEXT_MODEL_ACTION.md`, `al032_NN/reports/GATE_B_S1S2_TRACKING_DRIFT_2026-09-29.md`, `final_push/unitmatch-pydent-slt-comparison/README.md`, `new_localization/reports/L_EXPERIMENTS_SUMMARY_2026-10-28.md` |
