"""Relabelled test, our tracker: fit on the FIRST half only, predict the matches into the second half.

Per day, the frozen-sort spikes are split at the recording midpoint into two virtual sessions (h2 cluster ids
relabelled + 100000). F2.1's unit_table builds per-unit features for each virtual session; its own early/late
split by spike count then gives quarters (Q1/Q2 inside h1, Q3/Q4 inside h2).
  fit      : non-negative logistic regression on h1 only (Q1 vs Q2: same unit = positive, other units on the same
             shank = negative), all shanks, clue set 'current' (shape, raw, width, depth, x, amp, rate)
  delta    : min(within-day own-half-removed null on h1, circular-depth null of the h1 x h2 block), 5% target
  match    : per shank, h1 late quarter (Q2) x h2 early quarter (Q3), label-free offset refinement (F27.refine,
             no DREDge: same day), mutual best + margin 1 + own-range delta (self scores from each half's quarters)
Differences from the production matcher: ptp^2 centroid positions (F2.1) instead of the own10u re-read, no DREDge,
good units only (same population as UnitMatch / pyDANT), no SLT clues.
usage: python rl_ours.py 2019-11-22 2020-01-07  -> relabel/results/ours_<day>.csv, ours_summary.json
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import hs_config as C  # noqa: E402

NL = "/scratch/tjv235/lab_research/fall_2026/ICLR_push/new_localization"
ROOT = "/scratch/tjv235/lab_research/fall_2026/ICLR_push"
os.chdir(NL)
sys.path.insert(0, "code")
sys.path.insert(0, f"{ROOT}/kilosort/ks_localization/code")
import f21_proxy as F21  # noqa: E402
from f21_proxy import FEATS, half, raw_dist, unit_table, zfeat  # noqa: E402
from f24_selfrange import decide  # noqa: E402
from f212_selftrain import fit_nonneg  # noqa: E402
import f32_sweep as F32  # noqa: E402
import f27_dredge as F27  # noqa: E402
from f26_motion import apply  # noqa: E402
from f211_nulldelta import SHIFTS, circ  # noqa: E402
import ksfrozen_pooled_data as KP  # noqa: E402

RELABEL = 100000
OUT = C.ROOT / "relabel" / "results"
SHANKS = tuple(range(C.N_SHANKS))


def scale_of(Pd):
    return {f: (float(np.median(Pd[:, j])) if f in ("raw", "l1sc") else
                float(1.4826 * np.median(np.abs(Pd[:, j] - np.median(Pd[:, j])))) + 1e-6) for j, f in enumerate(FEATS)}


def selfs(T, m, score):
    return np.diag(score(raw_dist(half(T, 0, m), half(T, 1, m))))


def run_day(day, rng):
    t0 = time.time()
    name = f"{C.ANIMAL}_{day}"
    s_name = next(s for s in KP.ANIMALS[C.ANIMAL]["sessions"] if day in s)
    rec = KP.load_ksfrozen_pooled(sessions=[s_name], mode="bandpass_cmr", good_units_only=False, animal=C.ANIMAL)
    mid = C.window(name, "h2")[0]
    late = rec.spike_times >= mid
    rec.session_idx = np.where(late, 1, 0).astype(np.int64)
    rec.cluster_id = np.where(late, rec.cluster_id + RELABEL, rec.cluster_id)
    sh_ch = KP.shank_of_channels(np.asarray(rec.channel_locations))
    good = [int(l.split("\t")[0]) for l in list(open(C.raw_paths(name)["orig_ks"] / "cluster_group.tsv"))[1:]
            if l.rstrip("\n").split("\t")[1] == "good"]
    T1 = unit_table(rec, 0, {u: "good" for u in good}, sh_ch, rng)
    T2 = unit_table(rec, 1, {u + RELABEL: "good" for u in good}, sh_ch, rng)
    print(f"[ours] {name}: h1 {len(T1['unit'])} / h2 {len(T2['unit'])} good units with >= 240 spikes "
          f"({time.time() - t0:.0f}s)", flush=True)

    # ---- fit on h1 only (Q1 vs Q2), all shanks
    pos, neg = [], []
    for k in SHANKS:
        m = np.flatnonzero(T1["shank"] == k)
        D = raw_dist(half(T1, 0, m), half(T1, 1, m)); ii = np.eye(len(m), dtype=bool)
        pos.append(D[ii]); neg.append(D[~ii])
    Pd, Nd = np.concatenate(pos), np.concatenate(neg)
    sc = scale_of(Pd)
    X = np.r_[zfeat(Pd, sc), zfeat(Nd, sc)]; y = np.r_[np.ones(len(Pd)), np.zeros(len(Nd))]
    w, b = fit_nonneg(X, y)
    score = lambda D, w=w, b=b: b - zfeat(D, sc).reshape(-1, len(FEATS)).dot(w).reshape(D.shape[:2])  # noqa: E731
    dw = F32.null_delta_within([T1], score, SHANKS)
    iy = FEATS.index("depth")

    rows = []
    for k in SHANKS:
        PA, PB = half(T1, 1), half(T2, 0)
        mA, mB = np.flatnonzero(T1["shank"] == k), np.flatnonzero(T2["shank"] == k)
        off = F27.refine(PA, PB, mA, mB, score, np.zeros(len(mB)))[0]
        PAk, PBc = {f: PA[f][mA] for f in FEATS}, apply(PA, PB, mA, mB, off)
        D = raw_dist(PAk, PBc)
        Dn = [raw_dist(PAk, dict(PBc, depth=circ(PBc["depth"], d))) for d in SHIFTS]
        sa, sb = selfs(T1, mA, score), selfs(T2, mB, score)
        d = min(F32.null_delta_masked([(k, mA, mB, D, Dn, sa, sb)], score, iy), dw)
        d = None if np.isinf(d) else d
        S = score(D)
        best, ok = decide(S, sa, sb, d, 1.0, True)
        ua, ub = T1["unit"][mA], T2["unit"][mB]
        for i in range(len(mA)):
            truth = int(ua[i]) + RELABEL
            rows.append(dict(day=day, shank=k, h1_unit=int(ua[i]), partner_in_shank=bool(truth in set(ub.tolist())),
                             best=int(ub[best[i]]) - RELABEL, accepted=bool(ok[i]), top1_correct=bool(ub[best[i]] == truth),
                             delta=d))
    print(f"[ours] {name}: done ({time.time() - t0:.0f}s), weights {dict(zip(FEATS, np.round(w, 3)))}", flush=True)
    return rows, dict(weights=dict(zip(FEATS, w.tolist())), intercept=float(b), dw=float(dw),
                      n_h1=int(len(T1["unit"])), n_h2=int(len(T2["unit"])),
                      h2_units=[int(u) - RELABEL for u in T2["unit"]])


def main(days):
    import pandas as pd
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    meta = {}
    for day in days:
        rows, meta[day] = run_day(day, rng)
        pd.DataFrame(rows).to_csv(OUT / f"ours_{day}.csv", index=False)
    (OUT / "ours_meta.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
