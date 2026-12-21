# Cross-day tracking: formula sheet

Nov 2, 2026 · @Thiago

Every formula here comes with what each symbol means, one sentence in plain words, and a small worked example.

## 1. How to read this sheet

A handful of symbols appear everywhere; the rest are defined right under the formula that uses them.

| Symbol | Meaning |
| --- | --- |
| unit | one neuron as Kilosort sorted it on one recording day |
| i, j or u, v | two units being compared |
| first half, second half | a unit's spikes split in two by time (early and late) |
| S | a similarity score: bigger means more alike |
| d | a distance: smaller means more alike |
| N | number of units |
| µm | micrometre (thousandth of a millimetre) |

**One idea used by all three trackers.** A unit's first half and second half are, for sure, the same neuron. Comparing them shows how much a neuron differs from itself when nothing has changed. Every method uses this as its yardstick for "same" versus "different".

## 2. The SLT feature (used by UnitMatch and pyDANT)

The SLT network breaks each spike into up to 4 pieces ("sources"). Each piece uses one of 16 stored waveform shapes ("atoms") and has a size (amplitude).

### 2.1 Each spike's vote

```latex
\text{vote}_r = \frac{a_r}{a_1 + a_2 + \dots + a_R}
```

- a\_r = amplitude of piece r of this spike; R = number of pieces (at most 4).
- **In words:** every spike gets exactly one vote, shared among its pieces by size.
- **Example:** two pieces with amplitudes 30 and 10 give votes 0.75 and 0.25.

### 2.2 A unit's fingerprint (histogram)

```latex
p_i(k) = \frac{\text{votes for atom } k \text{ from unit } i}{\text{number of spikes of unit } i} \qquad k = 1, 2, \dots, 16
```

- **In words:** the share of unit i's spikes that look like atom k. The 16 shares add up to 1.
- Position and timing are thrown away, so the fingerprint does not change when the probe drifts.

### 2.3 Overlap between two fingerprints (Bhattacharyya coefficient)

```latex
\text{BC}(i, j) = \sum_{k=1}^{16} \sqrt{p_i(k) \times p_j(k)}
```

- **In words:** 1 if the two fingerprints are identical, 0 if the units never use the same atom.
- **Example:** p\_i = (0.5, 0.5, 0) and p\_j = (0.5, 0, 0.5) share only atom 1, so BC = √(0.5 × 0.5) = 0.5.

### 2.4 Turning overlap into a distance (Hellinger distance)

```latex
d_H(i, j) = \sqrt{1 - \text{BC}(i, j)}
```

- **In words:** 0 for identical fingerprints, 1 for completely different ones.
- **Why:** most BC values sit between 0.94 and 1, so this spreads them out. UnitMatch uses this form.

### 2.5 Stretching values near 1 (Fisher z)

```latex
z = \text{artanh}(\text{BC}) = \frac{1}{2} \ln\!\left(\frac{1 + \text{BC}}{1 - \text{BC}}\right) \qquad \text{(capped at 6)}
```

- **In words:** it makes small differences close to 1 visible. pyDANT puts all of its features on this scale.
- **Example:** BC = 0.99 gives z = 2.65; BC = 0.999 gives z = 3.80.

## 3. UnitMatch

UnitMatch compares every pair of units with 6 built-in scores (amplitude, spatial decay, waveform shape, centroid distance, centroid path, trajectory). We add SLT as a 7th. Each score compares unit i's first half with unit j's second half.

### 3.1 Turning a distance into a 0-to-1 score

```latex
\text{score} = \frac{d_{99} - d}{d_{99} - d_{\min}} \qquad \text{(then kept between 0 and 1)}
```

- d = this pair's distance; d\_min = smallest distance of any pair; d\_99 = the distance that 99% of pairs are below.
- **In words:** the closest pair scores 1; anything as far as the farthest 1% scores 0.

### 3.2 Total score

```latex
T = \text{score}_1 + \text{score}_2 + \dots + \text{score}_7 \qquad \text{(then rescaled so the lowest pair is 0 and the highest is 1)}
```

- **In words:** all 7 scores count equally, so SLT always makes up 1/7 of T.

### 3.3 How many matches to expect

- **Threshold θ:** the value of T above which a unit's own halves (sure matches) outnumber its close same-day neighbours (sure non-matches).
- **Expected matches:**

```latex
n_{\text{exp}} = \text{number of pairs closer than } 100\ \mu\text{m with } T > \theta
```

- **Prior** (chance that a random pair is a match, before looking at the scores):

```latex
\pi = \frac{n_{\text{exp}}}{N^2}
```

### 3.4 Match probability (naive Bayes)

```latex
P(\text{match}) = \frac{\pi \times L_1 \times L_2 \times \dots \times L_7}{\pi \times L_1 \times \dots \times L_7 \;+\; (1 - \pi) \times M_1 \times \dots \times M_7}
```

- L\_f = how common this pair's value of score f is among likely matches; M\_f = the same among likely non-matches. Both come from histograms, using the pairs above θ as "likely matches".
- Two units are linked if P(match) > 0.5.
- **In words:** start from the prior, then multiply in the evidence from each score.
- **Why the prior matters:** if the scores make a pair 50 times more likely to be a match, P = 4.8% when π = 1/1000 but P = 9.1% when π = 1/500. Doubling the prior nearly doubles every probability. Adding SLT raises n\_exp, hence π, hence the number of pairs above 0.5.

### 3.5 Drift correction

```latex
\text{shift}_{\text{day A} \to \text{day B}} = \text{median}\big(\text{position on day A} - \text{position on day B}\big) \quad \text{over the likely matches}
```

- **In words:** move day B's units by the typical offset of the pairs that already look like matches, then recompute the position scores (done twice).

## 4. pyDANT

pyDANT groups units into clusters (one cluster = one neuron across days) and learns how much to trust each feature.

### 4.1 One similarity per feature

```latex
S_{\text{W}} = \text{artanh}(\text{waveform correlation}) \qquad S_{\text{AC}} = \text{artanh}(\text{autocorrelogram correlation}) \qquad S_{\text{SLT}} = \text{artanh}(\text{BC})
```

- All three are on the Fisher z scale of section 2.5, so they can be added together.

### 4.2 Combined similarity

```latex
S = \beta_{\text{W}} S_{\text{W}} + \beta_{\text{AC}} S_{\text{AC}} + \beta_{\text{SLT}} S_{\text{SLT}} \qquad \beta_{\text{W}} + \beta_{\text{AC}} + \beta_{\text{SLT}} = 1
```

- β = the weight (trust) given to each feature; all start at 1/3.

### 4.3 Distance used for clustering

```latex
D = \frac{1}{1 + \tanh(S)}
```

- **In words:** more similar pairs get a smaller distance. Very similar pairs approach 0.5; unrelated pairs (S near 0) sit near 1.
- HDBSCAN then groups close units, with at most one unit per day in a cluster.

### 4.4 Learning the weights (LDA)

```latex
\beta_f = \frac{\gamma_f}{\gamma_{\text{W}} + \gamma_{\text{AC}} + \gamma_{\text{SLT}}}
```

- γ\_f = how strongly feature f separates "same cluster" from "different cluster" pairs (pairs within 100 µm), found by linear discriminant analysis.
- Steps 4.2 → 4.3 → 4.4 repeat 10 times.
- **In words:** features that tell matches apart get more weight; a feature that only repeats another one gets little.
- **Example (submitted run):** waveform 0.79–0.87, autocorrelogram about 0, SLT 0.12–0.19.

### 4.5 Final match rule

```latex
\text{match if } S > \vartheta, \qquad \vartheta = \frac{-\gamma_0}{\gamma_{\text{W}} + \gamma_{\text{AC}} + \gamma_{\text{SLT}}}
```

- γ\_0 = the LDA's offset; ϑ is the LDA's decision boundary written in units of S.

### 4.6 Probe motion

```latex
\text{choose day shifts } m_1, m_2, \dots \text{ to make } \sum_{\text{matched pairs}} \big( (m_{\text{B}} - m_{\text{A}}) - \Delta y \big)^2 \text{ as small as possible}
```

- Δy = depth difference of a matched pair between day A and day B; m = how far the probe moved on each day.
- **In words:** find one shift per day that best explains the depth changes of the matched units. Only waveform and autocorrelogram are used here, never SLT.

## 5. Our tracker

Each half of each unit gets a few "clues": waveform shape, depth, side-to-side position x, firing rate, and (for good units) the SLT lag or (for all units) the waveform's spatial decay.

### 5.1 How different are two halves, in units of a neuron's own noise?

For a number clue (depth, x, log firing rate, …):

```latex
z = \left( \frac{\text{difference between the two halves}}{\sigma} \right)^2
```

For the waveform shape:

```latex
z = \frac{1 - \cos(\text{shape}_a, \text{shape}_b)}{\text{typical } 1 - \cos \text{ between a unit's own two halves}}
```

- σ = how much a unit typically differs from itself between its two halves (depth: 1.4 µm, x: 1.1 µm).
- **In words:** z = 1 means "as different as a neuron is from itself"; bigger z means less likely the same neuron.
- **Example:** two units 7 µm apart in depth: z = (7 / 1.4)² = 25.

### 5.2 The score

```latex
S = b - (w_1 z_1 + w_2 z_2 + \dots + w_K z_K), \qquad \text{every } w \ge 0
```

```latex
P(\text{same neuron}) = \frac{1}{1 + e^{-S}}
```

- b and the weights w are learned by logistic regression: a unit's own halves are examples of "same", other units on the same day are examples of "different". No tracker labels are used.
- w ≥ 0 means a bigger difference can only lower the score.
- **Example:** S = 5 means 99.3% likely the same neuron; S = 0 means 50%.

### 5.3 Self-score

```latex
s(u) = S(\text{first half of } u,\ \text{second half of } u)
```

- **In words:** how alike unit u is to itself. Typical values are 6 to 6.2.

### 5.4 The three acceptance rules (all must hold)

Unit u on day A is matched to unit v on day B only if:

1. **Mutual best:** v is u's best candidate, and u is v's best candidate.
2. **Clear winner:**

```latex
S(u, v) - S(u, \text{runner-up}) \ge 1
```

3. **Close to its own halves:**

```latex
S(u, v) \ge \min\big(s(u),\, s(v)\big) - \delta
```

- δ = how much worse than its own halves a true partner may look after a day's change.
- **Example (unit 427):** self-scores 6.42 and 6.07, δ = 2.25, so the bar is 6.07 − 2.25 = 3.82. Its best candidate scores 5.06 ≥ 3.82, and the runner-up scores 2.90, a margin of 2.15 ≥ 1. Accepted.

### 5.5 Choosing δ

```latex
\text{false-match rate}(\delta) = \frac{\text{units that still accept a match when their true partner is removed}}{\text{all units}}
```

```latex
\delta^* = \text{the largest } \delta \text{ with false-match rate} \le 5\%
```

- The partner is removed two ways: within a day (delete each unit's own second half) and across days (shift day B's depths around the shank). δ\* is the stricter of the two.
- **Values:** across days δ = 2–2.5; within a day δ = 1.

### 5.6 Motion correction

```latex
\text{corrected depth} = \text{depth on day B} - \big(\text{motion}_{\text{B}}(\text{depth}) - \text{motion}_{\text{A}}(\text{depth})\big)
```

- motion(depth) = how far the tissue at that depth moved, measured by DREDge from all spikes on the shank.
- **In words:** the deep end and the top can move by different amounts (by Dec 13, +44 µm deep and +5 µm top), so the shift depends on depth.

## 6. How results are measured

There is no ground truth across days, so results are compared against the two trackers and against controls built from the data.

### 6.1 Recall against the trackers' shared pairs

```latex
\text{recall} = \frac{\text{pairs we match that both trackers also match}}{\text{all pairs both trackers match}}
```

### 6.2 Backed share

```latex
\text{backed share} = \frac{\text{our matches that at least one tracker also makes}}{\text{all our matches}}
```

### 6.3 Ranking quality (AUC)

```latex
\text{AUC} = \text{chance that a true partner scores higher than the best wrong candidate}
```

- "True partner" here means a pair both trackers agree on. 1 = always ranked first, 0.5 = a coin flip.

### 6.4 Is a difference real? (paired bootstrap)

1. Draw the units again at random, with replacement, 2,000 times.
2. Each time, compute the difference between the two methods on the same drawn units.
3. The 95% interval runs from the 2.5th to the 97.5th percentile of those 2,000 differences.

- **In words:** if the interval does not include 0, the difference is unlikely to be luck.
- **Example:** +28 \[11, 45\] extra matches means the gain was between 11 and 45 in 95% of the redraws.
