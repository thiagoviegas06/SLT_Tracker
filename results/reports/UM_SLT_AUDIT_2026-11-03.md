# UnitMatch + SLT audit: score distribution, variance, and whether added matches are real (2026-11-03)

Evaluation only, nothing retrained. Code: `Unitmatch_SLT/code/um_slt_audit.py`, `um_slt_audit_extra.py`, `um_slt_audit_plots.py`.
Outputs: `Unitmatch_SLT/results/um_slt_audit/` (audit.json, extra.json, fig1–fig4 PNGs). Submitted SLT run (`al032_all12_sltnn_add`) vs
UnitMatch shankfix; cross-day pairs = symmetrised MatchProb > 0.5, same shank (8,204 vs 6,847, as published).

## A. Distribution of the SLT score UnitMatch sees (CV halves, Hellinger, re_scale)
- Medians: same unit (own halves) 0.96, cross-day UnitMatch matches 0.87, nearby (< 50 µm) unmatched 0.60;
  same-day nearby other units 0.61 (same shape as cross-day unmatched).
- AUC same-unit vs same-day nearby: SLT 0.992 (best with centroid distance 0.993). AUC cross-day match vs nearby
  non-match: SLT 0.905 = waveform 0.905, below centroid overlap 0.931 and trajectory 0.918.
- So the self-matches UnitMatch uses for its threshold sit well above real cross-day matches (drift of the fingerprint
  across days). Correlation with the waveform score on nearby cross-day pairs r = 0.54.

## B. Variance
- Self score rises with spike count (Spearman 0.74): median 0.91 under 1k spikes vs 0.98 over 30k; units under ~1k
  spikes overlap the cross-day-match range.
- Across 24 SLT add-mode runs (codebooks, seeds, training scales): median per-pair SD 0.027 (matched), 0.047
  (unmatched), vs a 0.25 matched-minus-unmatched gap (ratio 0.11). Retrain seed (native s1 vs s2): r 0.97 / 0.99.
- Match stability: 6,847 baseline pairs, 5,357 present in all 24 SLT runs; 3,877 non-baseline pairs appear in at least
  one run, 1,864 in ≥ 12, 543 in all 24.

## C. Are the added matches real? (functional scores never used for matching: ISI-histogram corr, refPopCorr)
- Kept 6,237 / gained 1,967 / lost 610. Medians ISI corr: kept 0.92, gained 0.90, lost 0.74, nearest non-match 0.75.
  refPopCorr: kept 0.80, gained 0.69, lost 0.54, nearest non-match 0.56.
- Mixture fit (session-gap matched; kept = real, each unit's best unmatched < 50 µm partner = not real):
  gained real share ISI 0.81 [0.77, 0.86], refPop 0.58 [0.52, 0.62]; lost real share 0 by both.
  → ~1,130–1,600 real gains, ~370–840 false gains, ~610 false matches removed.
- By stability across the 24 SLT runs: gains in 1–8 runs 0.51 / 0.32 real; 9–16 runs 0.68 / 0.43; 17–24 runs
  (n = 1,130) 0.99 / 0.72. By gap: no trend (ISI 0.78 / 0.83 / 0.86 for gap 1–2 / 3–5 / 6–11).
- Gained pairs were borderline without SLT (median baseline prob 0.31 → 0.67) and have high SLT (0.90 vs kept 0.88).
- bayes_only (SLT as likelihood only, prior fixed): gained 2,224, real share 0.79 / 0.52; lost 311.
- Within-day different-unit matches (should not happen except KS splits): 272 → 365 (add), 421 (bayes_only).
- One-to-one conflicts (unit has > 1 partner in the other session): gained 51% vs kept 42%.

## Caveats
- "Real" = as functionally similar as kept pairs; kept pairs are not ground truth, and nearest non-matches may hold
  some true matches. refPopCorr uses the old UnitMatch run's matches as reference units (not SLT-dependent).
- ISI gives the high estimate, refPop the low; refPop decays with drift in the population, so it is stricter.
- AL032 only, one submitted run for C.
