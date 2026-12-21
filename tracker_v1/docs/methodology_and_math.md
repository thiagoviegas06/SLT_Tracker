# Our cross-day unit tracker: methodology and math

Nov 2, 2026 · @Thiago

## 1. Problem, ground rules and notation

The tracker decides, for two recording days A and B, which Kilosort unit on day B is the same neuron as each unit on day A, or that none is. It learns its score from free labels inside each day, corrects probe motion with DREDge, and accepts a match only under rules calibrated to a 5% false-match rate. UnitMatch and pyDANT are used only to evaluate it.

&#91;embedded content: tracker pipeline · fit within a day, match across days\]

The top row is trained once; the bottom row runs for every shank and session pair with that frozen equation. Only δ\* is set per shank and pair.

**Ground rules (set by you).**

- Kilosort units and their outputs are used freely; within a day, Kilosort identity is taken as correct.
- UnitMatch and pyDANT links never enter fitting or calibration: evaluation only.
- Single shank: every feature, correction and threshold uses one shank's 96 contacts. No other-shank reference.
- No spike-level Kilosort identity losses. Unit-level half labels are allowed.

**Data and split.** AL032, sessions 0 = 2019-11-21, 1 = 11-22, 3 = 12-13, 4 = 2020-01-07 (session 2 = 12-03 is used only by DREDge). Kilosort good + MUA units with ≥ 240 spikes.

| Role | Shanks | Sessions |
| --- | --- | --- |
| Fit the equation (within-day halves) | 1, 2 | 0, 1, 3 |
| Select clue sets (label-free) | 1, 2 | all 4 |
| Test (evaluation against trackers) | 0, 3 | all 4 |

Session pairs: "near" = 0→1 (1 day) and 3→4 (25 days); "stretch" = 0→3, 0→4, 1→3, 1→4, across the early-December change.

| Symbol | Meaning |
| --- | --- |
| u, v | units; u ∈ A, v ∈ B on the same shank |
| uᵉ, uˡ | the early and late half of unit u's spikes (split at the middle spike in time) |
| φ\_k(·) | clue k of a unit-half (Section 2) |
| z\_k(·,·) | noise-scaled distance of clue k between two unit-halves (Section 3) |
| S(·,·) | the learned score, in log-odds (Section 4) |
| s\_u = S(uᵉ, uˡ) | unit u's self-score: its two halves against each other |
| δ | slack of the own-range rule (Sections 6–7) |

Across days the comparison is always **day A's late half against day B's early half**, the two halves closest in time.

## 2. Unit-half descriptors (the clues)

Each unit-half gets a short list of clues. Each clue is reproducible between a unit's own halves and differs between units. Per half, 100 random spikes are used (20 for full-shank positions). Spikes are 300–6000 Hz band-passed and CMR-referenced; T\_ref = 44 is the trough sample.

**Waveform shape.**

- **raw:** the unit's template-peak channel c\_u (one fixed channel per unit, no per-spike choice). Each spike's trace on c\_u is shifted so its trough sits at T\_ref (search ±6 samples), then normalised to unit length. The clue is the mean over the half:

```latex
\phi_{\mathrm{raw}}(u^h) \;=\; \frac{1}{100}\sum_{n\in u^h} \frac{\tilde x_n}{\|\tilde x_n\|_2}\ \in\mathbb R^{90}
```

- **shape (l1sc):** the mean 16-dimensional code of the same traces under the smooth sparse autoencoder `l1_smooth_compact` (L2 study; encoder 90→64→16, ReLU + L1).

**Position (own10u).** The 20 spikes per half are re-read on all 96 contacts. The peak contact of unit u comes from its pooled mean over both halves (max ptp within ±6 samples); the 10 contacts nearest it form the set N\_u. Each half's mean waveform M (contacts × time) gives a ptp²-weighted centroid:

```latex
\big(x(u^h),\,y(u^h)\big) \;=\; \frac{\sum_{c\in N_u} \mathrm{ptp}_c^2\,(x_c,\,y_c)}{\sum_{c\in N_u}\mathrm{ptp}_c^2},\qquad \mathrm{ptp}_c = \max_t M_{u^h}(c,t)-\min_t M_{u^h}(c,t)
```

Half-to-half noise: depth 1.35 µm, x ≈ 1.1 µm. Kilosort's own 10-channel set gives the same result to ≈ 0.01 top-1, so there is no channel-set leak.

**Scalars.** With m\_{u^h}(t) the half's mean trace on c\_u in µV, N\_{u^h} its spike count and T\_{u^h} its duration:

```latex
\mathrm{lamp}=\log \mathrm{ptp}(m_{u^h}),\qquad \mathrm{width} = \arg\max_{0\le\tau<40}\big(-\operatorname{sgn} m(T_{\mathrm{ref}})\,m(T_{\mathrm{ref}}+\tau)\big),\qquad \mathrm{lrate}=\log\frac{N_{u^h}}{\max(T_{u^h},1\,\mathrm s)}
```

width = trough-to-following-peak time, in samples.

**SLT lag (good units only).** From the NN4 SLT decomposition of each spike (sources r with lag τ\_r and amplitude a\_r; dominant source r\* = argmax a\_r):

```latex
\mathrm{lag\_dom}(u^h) = \operatorname{median}_{n\in u^h}\ \tau_{n r^*},\qquad \mathrm{lag\_spr}(u^h) = \operatorname{median}_{n\in u^h}\sqrt{\frac{\sum_r a_{nr}(\tau_{nr}-\bar\tau_n)^2}{\sum_r a_{nr}}},\quad \bar\tau_n=\frac{\sum_r a_{nr}\tau_{nr}}{\sum_r a_{nr}}
```

lag\_dom is the timing of the dominant atom; lag\_spr is the delay between sources within a spike. Halves reliability 11 (between-unit SD / within-unit noise), correlation 0.98.

**Waveform spatial decay (every unit, F3.10).** Fit over contacts with ptp\_c ≥ 10% of the peak, d\_c = distance from the peak contact, weights ptp\_c:

```latex
\log \mathrm{ptp}_c \;\approx\; a - \frac{d_c}{\lambda},\qquad \phi_{\mathrm{wdec}} = \log\lambda
```

Median λ is 35–38 µm; halves correlation 0.96–0.98.

**Clues tested and dropped.**

- **Contact delay (dly\_r, dly\_y):** fit Δt\_c = k\_r·d\_c + k\_y·Δy\_c to the trough times of the half-mean waveform. It got weight 0 in every fit.
- **SLT decay (dec\_lam, dec\_z):** log decay length and distance from the probe of the dominant source's site. It hurt across days.

## 3. Noise-scaled pair features

Every clue difference is measured in units of how much a unit differs from itself between its two halves. A z of about 1 means "as different as a unit's own halves".

**Raw differences** between two unit-halves a and b:

```latex
D_k(a,b) \;=\; \begin{cases} 1-\dfrac{\langle\phi_k(a),\phi_k(b)\rangle}{\|\phi_k(a)\|\,\|\phi_k(b)\|} & k\in\{\text{raw},\text{shape}\} \\[2ex] \phi_k(a)-\phi_k(b) & \text{scalar clues} \end{cases}
```

**Noise scales** come from the within-day same-unit pairs (uᵉ, uˡ) of the fit set (train shanks 1–2, sessions 0/1/3):

```latex
\sigma_k \;=\; \begin{cases} \operatorname{median}_u D_k(u^e,u^l) & \text{shape clues} \\ 1.4826\cdot \operatorname{MAD}_u\big(D_k(u^e,u^l)\big) & \text{scalar clues}\end{cases}
```

**Scaled distances**, capped at 400:

```latex
z_k(a,b) \;=\; \min\!\left\{400,\ \begin{cases} D_k(a,b)/\sigma_k & \text{shape} \\ \big(D_k(a,b)/\sigma_k\big)^2 & \text{scalar}\end{cases}\right\}
```

So every z\_k is a squared standardised distance (for shapes, 1 − cos already behaves like a squared distance). Scales are computed once from the full feature set and shared by every clue subset and every shank. Typical values: depth σ ≈ 1.4 µm, x ≈ 1.1 µm, amplitude ≈ 5%, rate ≈ 10%.

**Cross-day pairs** use day A's late half and day B's early half after the motion correction of Section 5: z\_k(uˡ, Ĥvᵉ), where Ĥ is the correction applied to B's clues.

## 4. Learning the score from free labels

The score is one logistic regression with non-negative weights. It is trained only on within-day pairs and pooled over train shanks 1–2 and sessions 0/1/3; no cross-day pair ever enters the fit.

**Labels.** For each fit session and train shank, with units u, w on that shank:

```latex
y(u^e,w^l) \;=\; \mathbb 1[u=w]
```

That gives 683 positives and 78,816 negatives (every other unit on the same shank and day).

**Score.** For a clue set K with weights w\_k ≥ 0 and intercept b:

```latex
S(a,b) \;=\; b-\sum_{k\in\mathcal K} w_k\, z_k(a,b),\qquad w_k\ge 0
```

S is a log-odds of "same unit" (balanced classes). Larger distances can only lower it, never raise it.

**Objective.** A class-balanced logistic loss with a light L2 penalty, solved by L-BFGS-B with bounds w ≥ 0:

```latex
\min_{w\ge 0,\,b}\ \frac1N\sum_{i=1}^{N}\omega_{y_i}\Big[y_i\log\!\big(1+e^{-S_i}\big)+(1-y_i)\log\!\big(1+e^{S_i}\big)\Big]+\frac{1}{2N}\|w\|_2^2,\qquad \omega_1=\frac{1}{2\bar y},\ \ \omega_0=\frac{1}{2(1-\bar y)}
```

**Why non-negative.** The unconstrained fit gave raw shape and width negative weights (they are collinear with l1sc), which let some different-unit pairs score 33–42 against a true-pair maximum of about 7. With w ≥ 0, the worst wrong within-day pair scores 6.7 vs a same-unit maximum of 6.9.

**Fitted equations.**

| Matcher | Equation |
| --- | --- |
| Current (F2.4) | S = 6.92 − (0.72 z\_shape + 0.034 z\_depth + 0.020 z\_x + 0.024 z\_amp + 0.014 z\_rate); raw and width get 0 |
| Candidate for good units (F3.2 sweep) | S = 16.3 − (1.57 z\_raw + 0.35 z\_depth + 0.34 z\_x + 0.03 z\_rate + 0.09 z\_lag\_dom + 0.16 z\_lag\_spr) |

Candidate for all units (F3.10): the current clues plus z\_wdec, weight 0.011, other weights unchanged.

**Self-score.** Each unit's own halves give its personal reference:

```latex
s_u \;=\; S(u^e,u^l)
```

Within a day, s\_u has median 6.0–6.2 and is the best in its row for 94–100% of units. The best other unit has median −1.2 to +0.5; all other pairs −20 to −25.

## 5. Motion correction

Depth is corrected with non-rigid DREDge computed per shank from every Kilosort spike, with no unit labels. The other clue offsets are then re-estimated from confident matches with depth held fixed.

**DREDge.** spikeinterface `dredge_ap` on each shank separately. Input: every Kilosort spike of sessions 0–4 (12-03 included), its Kilosort depth and amplitude, sessions concatenated in time, 10 s bins, every pair of bins registered. Settings: max displacement 100 µm, non-rigid windows with step = scale = 150 µm. The output is a displacement field d(t, y). Per session s the motion profile is the median over that session's bins:

```latex
m_s(y) \;=\; \operatorname{median}_{t\in s}\ d(t,y)
```

**Depth offset of each day-B unit**, evaluated at its own depth:

```latex
\Delta y_v \;=\; m_B(y_v)-m_A(y_v),\qquad \hat y_v \;=\; y_v-\Delta y_v
```

Why non-rigid: between 11-22 and 12-03 the deep part of the shank moved about +40 µm and the top about +5 µm. A rigid shift is wrong for one end or the other. 150 µm windows were chosen over 100/75 µm because finer windows fail in the sparse top of the shank (−40 to −108 µm jumps).

**Other offsets (x, log amp, width, log rate).** Up to 3 rounds. Score all pairs with depth corrected; take mutual-best pairs with S > 0; set each offset to the median difference:

```latex
o_k \;=\; \operatorname{median}_{(u,v)\in \mathcal M_{>0}}\big(\phi_k(v^e)-\phi_k(u^l)\big),\qquad \hat\phi_k(v^e)=\phi_k(v^e)-o_k
```

Shape clues are centred: B's fingerprints are moved by (mean of A's units − mean of B's units) per shank.

## 6. Acceptance rules

Ranking alone always gives every unit a partner, so acceptance needs its own rules. A day-A unit u takes its best candidate only if three conditions all hold.

With S\_{uv} = S(uˡ, Ĥvᵉ) over the day-B units v on the same shank:

```latex
v^*(u)=\arg\max_v S_{uv},\qquad S^{(2)}_u = \text{second-largest } S_{uv}
```

1. **Mutual best:** u is also v\*'s best candidate.

```latex
\arg\max_{u'} S_{u'v^*} = u
```

2. **Margin:** the winner beats the runner-up by at least m = 1 log-odds unit.

```latex
S_{uv^*}-S^{(2)}_u \;\ge\; 1
```

3. **Own range (your rule):** the partner must sit about as close as each unit's own other half, within a slack δ.

```latex
S_{uv^*} \;\ge\; \min(s_u,\,s_{v^*})-\delta
```

**What each rule does** (one day apart, partner removed from day B):

- **Mutual best** handles "partner gone, neighbours present": false accepts 34% → 4.1%.
- **Own range** handles "many partners gone": within-day false with every partner removed 42% → 8–13%.
- **Margin alone** does little.

Together they keep 0.80–0.89 of consensus pairs at 1.4% false, against 0.44 for a single global cut at the same rate. The **loose rule** (mutual + margin, no δ) is reported only as a reference: 53–59% of units whose partner is gone still take a match.

**The drop.** The quantity δ has to cover is how far a pair falls below the smaller self-score:

```latex
\mathrm{drop}(u,v) \;=\; \min(s_u,s_v)-S_{uv}
```

For consensus pairs its median is 0.79 one day apart (136 pairs) and 3.46 across the stretch (45 pairs). At δ = 2.25, 83% / 33% of true partners pass while 4.6% / 4.9% of units take a fake match.

## 7. Calibrating δ with two no-partner controls

δ is set per shank and session pair so that no more than 5% of units accept a match when their true partner cannot be present. Two controls give two values, and the stricter one is used.

**The needed slack.** For each unit u, the smallest δ at which it would be accepted:

```latex
\delta^{\mathrm{need}}_u \;=\; \begin{cases} \min(s_u,s_{v^*})-S_{uv^*} & \text{if mutual and margin}\ge 1 \\ +\infty & \text{otherwise}\end{cases}
```

The acceptance rate at slack δ is the share of units with δ^need ≤ δ.

**Control 1: cross-day, circular depth shift.** After the correction, day B's depths are shifted around the shank's own span \[2880, 3585\] µm (L = 705 µm) by D ∈ {150, 200, 250, 300, 350} µm:

```latex
\hat y_v^{\,(D)} \;=\; y_{\mathrm{lo}}+\big((\hat y_v-y_{\mathrm{lo}}+D)\bmod L\big)
```

Shapes, x, amplitude, rate and unit density stay real, but no partner sits nearby. Pairs whose true corrected depth difference is < 50 µm are also removed, so clue sets without depth are judged fairly.

```latex
\delta_{\mathrm{cross}} \;=\; \max\Big\{\delta\in\mathcal G:\ \tfrac{1}{|U|}\textstyle\sum_{u,D}\mathbb 1\big[\delta^{\mathrm{need},(D)}_u\le\delta\big]\le 0.05\Big\}
```

U counts every (unit, shift) case; the grid G runs from −3 to 60 in steps of 0.25.

**Control 2: within-day, own half removed.** Within each day, compare every early half with every late half, but delete each unit's own late half (Kilosort identity). Any accepted match is then false. δ\_within is the largest δ with ≤ 5% acceptance.

**Operating point:**

```latex
\delta^* \;=\; \min\big(\delta_{\mathrm{cross}},\ \delta_{\mathrm{within}}\big)
```

Why two: the cross-day control alone was too lenient. Uncapped, it gave δ 20–34 for the current clues, at a within-day all-partners-removed false rate of 10–14%. In practice δ\_within binds. Within a day the circular-shift null reads about half the true false rate (δ = 2: 2.5–3.9% vs 7.5–9.9%). With the earlier capped grid, δ\* ≈ 2–2.5 for every session pair whatever the gap. On held-out test shanks the within-day false rate at δ\* is 3.8–5.7% across the later runs (5–8% in the first sweep).

## 8. Variants tested

One pooled equation remains the best way to learn the score. The variants differ in which clues enter, and in which units and days each equation is fitted on. Acceptance is always mutual + margin 1 + δ\*, with both controls computed for that equation and that shank.

**Clue-subset sweep (F3.2–F3.4).** 10 clue groups → every non-empty subset:

```latex
\mathcal K \subseteq \{\text{shape, raw, width, depth, x, amp, rate, delay, lag, decay}\},\qquad 2^{10}-1 = 1023 \text{ subsets}
```

- Each subset is refit (Section 4) with the shared noise scales.
- Ranking is label-free, on train shanks only, by raw cross-day match count at the fixed 5% controls. The first sweep ranked by closed triangles instead.
- Sets that differ only by a clue with weight < 0.01 are merged.

**Per-shank weights.** Each shank fits its own equation (and its own scales) on its own halves of sessions 0/1/3:

```latex
S^{(k)}(a,b) = b^{(k)}-\sum_j w^{(k)}_j z_j(a,b)
```

Shank 1 has only 31–44 good units a day, so the weights are noisy. Never better than pooled; dropped.

**Chain.** Per shank and per day d, an equation S\_d fitted on day d's halves only; pair a → b uses S\_a.

**Chain+.** As chain, but S\_d also learns from the previous step's confident matches. For each accepted pair (u ∈ d−1, v ∈ d) matched with S\_{d−1}:

```latex
\text{positives } \{z(u^l,\hat v^e)\},\qquad \text{negatives } \{z(u^l,\hat v'^e): v'\in d,\ v'\neq v\}
```

These are added to day d's half labels before fitting. Chain+ helps only weaker clue sets, and its extra matches are mostly MUA.

**Self-training (F2.12).** Refit the pooled equation on halves plus confident cross-day matches, 3 rounds. Null: the weights rescale by 1.2–1.7× and converge after one round. Confident matches are the easy ones, so they teach nothing about hard cross-day pairs.

## 9. Evaluation math

There is no ground truth across days, so every number below is a label-free control, a count, or agreement with the trackers (which disagree with each other across the stretch). All are evaluation only. Let M\_{AB} be the set of accepted matches for session pair (A, B) on a shank.

**Counts.**

- **Matches:** Σ over the 6 session pairs of |M\_{AB}| (good–good, or all units).
- **Neurons in ≥ 2 sessions:** connected components of the match graph over the 4 sessions with ≥ 2 units. A component holding two units of one day is "merged".
- **Through all 4 sessions:** chains u\_0 → u\_1 → u\_3 → u\_4 built from consecutive-session matches. "Consistent" = no direct link (0→3, 0→4, 1→4) contradicts the chain.

**False-match controls.**

```latex
\mathrm{FMR}_{\mathrm{within}} \;=\; \frac{1}{|U|}\sum_{u}\mathbb 1\big[u \text{ accepts any match with every own half removed}\big]
```

This is reported on days and shanks the equation never saw.

**Agreement with the trackers.** C\_{AB} = consensus pairs (one-to-one links both pyDANT and UnitMatch make, good units). T\_{AB} = links of either tracker.

```latex
\text{recall} = \frac{|M_{AB}\cap C_{AB}|}{|C_{AB}|},\qquad \text{backed share} = \frac{|M_{AB}\cap T_{AB}|}{|M_{AB}|}
```

**Ranking AUC.** For each consensus pair (u, v), compare the partner's score against the best wrong candidate:

```latex
\mathrm{AUC} \;=\; P\Big(S_{uv} > \max_{v'\ne v} S_{uv'}\Big)
```

This is estimated over consensus pairs.

**Triangle closure** (used early, then dropped as a selection rule because consistent errors also close). Over triples a < b < c:

```latex
\text{closure} = \frac{\#\{u: M_{ab}(u)=v,\ M_{bc}(v)=w,\ M_{ac}(u)=w\}}{\#\{u: M_{ab}(u),\,M_{bc}(M_{ab}(u)),\,M_{ac}(u)\ \text{all defined}\}}
```

**Spike-timing checks (F2.13), kept out of the model so they stay independent.**

- ISICorr: correlation of log-spaced ISI histograms between the two units.
- refPopCorr: correlation of each unit's 10 ms spike-count correlations with a reference population matched across days.
- Each is reported as an AUC against non-matching same-shank pairs.

**Paired bootstrap (F3.3, F3.7).** B = 2000 resamples. Units are drawn with replacement inside each block (session pair × shank for cross-day; session × shank within day; shank for chains), and the same draw is applied to every arm. For any metric Θ:

```latex
\Delta^{(b)} = \Theta_{\text{arm 1}}\big(\mathcal U^{(b)}\big)-\Theta_{\text{arm 2}}\big(\mathcal U^{(b)}\big),\qquad \mathrm{CI}_{95} = \big[Q_{0.025}(\Delta^{(b)}),\ Q_{0.975}(\Delta^{(b)})\big]
```

Caveat: one unit appears in several session pairs and resampling ignores that, so the intervals are somewhat narrow.

## 10. Current results and candidate defaults (as of 2026-11-02)

Two candidate defaults beat today's matcher at the same 5% controls; neither is switched yet. For good units: raw, depth, x, rate, SLT lag in one pooled equation. For all units: today's clues plus the waveform decay.

**Counts, test shanks 0/3, good units, strict rule** (trackers counted on the same units):

| Method | Matches | Neurons in ≥ 2 sessions | Through all 4 sessions |
| --- | --- | --- | --- |
| raw, depth, x, rate, lag (pooled) | 274 | 153 | 14 |
| Current matcher (shape, raw, depth, x, amp, rate) | 236 | 150 | 8 |
| pyDANT | 331 | 187 | 22 |
| UnitMatch | 367 | 121 | 37 |

Across the stretch the trackers agree on only 34% of pyDANT's links and 19% of UnitMatch's, so the tracker counts are a thin reference there.

**Paired differences (95% CI).**

| Comparison | Scope | Result |
| --- | --- | --- |
| raw, depth, x, rate, lag vs current (pooled) | test 0/3, good | stretch matches +28 \[11, 45\]; consensus recall +0.10 near / +0.16 stretch; within-day false unchanged within CI |
| same | all 4 shanks, per-shank δ | +49 \[22, 78\] matches; recall near +0.11 |
| current + waveform decay vs current | test 0/3, good + MUA | +25 \[12, 37\] matches; good–good +13 \[5, 21\]; 4-session chains +4 \[1, 8\]; within-day false 4.6% (+0.7 pt) |
| same | all 4 shanks | +59 \[41, 77\]; good–good +34 \[23, 47\] |
| chain+ vs pooled, current clues | all 4 shanks, good + MUA | +62 \[25, 99\]; stretch +74 \[47, 104\]; within-day false 3.8% → 4.9% |
| chain+ vs pooled, current clues | test 0/3, good + MUA | stretch +33 \[13, 53\] (mostly MUA); good–good −17 \[−34, 0\] |

**Earlier milestones.**

- **One day apart (F2.9):** 101 of 167 good units matched, 93% tracker-backed. We make 89% of pyDANT's links; UnitMatch makes 70% of them.
- **Spike timing (F2.13):** across the stretch our matches have the highest ISI AUC (0.90–0.95 vs 0.85–0.91 for the trackers). pyDANT is best on refPopCorr.
- **What does not work:**
  - per-shank weights;
  - self-training;
  - contact delay;
  - SLT decay;
  - automatic δ from the drop distribution (too loose: 4–9).

**Proposed next tests (awaiting your go-ahead):**

1. ISI check of the matches the candidates add or remove.
2. SLT lag for MUA (relocalize MUA spikes) so one default covers every unit.
3. A cross-day training signal that includes hard pairs.
4. Chaining through all sessions with 12-03 included.

## 11. Toward an end-to-end learnable tracker (F4 design, not built)

The goal is to learn the features, the score and the no-partner decision jointly, without cross-day labels. Each piece below replaces a hand-made part of Sections 2–7.

**Encoder.** f\_θ maps a unit-chunk (its spikes or SLT decompositions) to an embedding e and an uncertainty κ (e.g. von Mises–Fisher). It replaces the clues and the shared noise scales.

**Within-day InfoNCE.** Positives are two time chunks of the same unit (unit-level labels, allowed by the Kilosort-label rule); negatives are the other units on the shank that day:

```latex
\mathcal L_{\mathrm{NCE}} \;=\; -\sum_u \log \frac{\exp\!\big(\langle e_u^{(1)},e_u^{(2)}\rangle/\tau\big)}{\sum_{w\in\text{shank}}\exp\!\big(\langle e_u^{(1)},e_w^{(2)}\rangle/\tau\big)}
```

**Fake-day augmentations.** One chunk passes through a random transform g that mimics a day change: shift and non-rigid stretch along the probe, amplitude scaling, noise, channel dropout, width change. Sizes are calibrated from DREDge and confident one-day matches. Then e\_u^{(2)} = f\_θ(g(chunk)).

**Sinkhorn assignment with a dustbin.** The pair scores S\_{uv} are augmented with a learned "no partner" row and column of score α, then normalised:

```latex
P \;=\; \operatorname{Sinkhorn}\!\left(\exp\begin{bmatrix} S & \alpha\mathbf 1 \\ \alpha\mathbf 1^\top & \alpha\end{bmatrix}\right)
```

Rows and columns are scaled to sum to 1 (the dustbin to the number of units). This replaces mutual best, margin and δ.

**No-partner control as a loss.** When the partner is removed (within-day own half deleted, or day B circularly depth-shifted), the dustbin should win:

```latex
\mathcal L_{\mathrm{null}} \;=\; -\sum_u \log P_{u,\varnothing}
```

**Cycle consistency across sessions.** Soft assignments around a loop of sessions should return each unit to itself:

```latex
\mathcal L_{\mathrm{cyc}} \;=\; \big\| P_{A\to B}\,P_{B\to C}\,P_{C\to A}-I\big\|_F^2
```

This is the only cross-day signal that reaches hard pairs without labels.

**Staged path.** Each step is compared against the current best with the same strict counts and bootstrap.

1. Learned encoder inside today's pipeline.
2. Sinkhorn with a dustbin.
3. Cycle consistency (12-03 included).
4. Spikes as input, optionally joint with the SLT localization.

ISI and population correlation stay out of the model.

## Sources

All under `/scratch/tjv235/lab_research/fall_2026/ICLR_push/new_localization/`.

| Part | Report (`reports/`) | Code (`code/`) |
| --- | --- | --- |
| Status and direction | `F_TRACK_STATUS_2026-11-02.md` | — |
| Clues, z, halves model | `F2_PROXY_MATCHER_2026-10-28.md` | `f12_crossday.py`, `f21_proxy.py`, `f22_fullshank.py`, `f23_overmatch.py` |
| Acceptance rules | same | `f24_selfrange.py` |
| DREDge correction | `F27_DREDGE_2026-10-28.md`, `F28_DREDGE_DEFAULT_2026-10-28.md` | `f27_dredge.py`, `f28_dredge_tune.py` |
| δ controls | `F211_NULLDELTA_2026-10-29.md`, `F32_CLUE_SWEEP_2026-11-02.md` | `f211_nulldelta.py`, `f32_sweep.py` |
| SLT lag, delay, decay | `F31_TIMING_CLUES_2026-11-01.md` | `f31_timing.py` |
| Clue sweep, bootstrap, counts | `F32_CLUE_SWEEP_2026-11-02.md` | `f32_sweep.py`, `f33_bootstrap.py`, `f34_counts.py`, `f35_loose.py` |
| Per-shank, chain, chain+ | `F36_PERSHANK_CHAIN_2026-11-02.md`, `F39_CHAIN_SWEEP_2026-11-02.md` | `f36_pershank.py`, `f37_bootstrap_shank.py`, `f38_fullpool.py`, `f39_chain_sweep.py` |
| Waveform decay | `F310_WAVEFORM_DECAY_2026-11-02.md` | `f310_wdecay.py` |
| Spike-timing checks | `F213_FUNCTIONAL_2026-10-29.md` | `f213_functional.py` |
| End-to-end design | `F4_BRAINSTORM_END_TO_END_2026-11-02.md`, `F3_BRAINSTORM_ROBUST_MATCHER_2026-10-29.md` | — |
