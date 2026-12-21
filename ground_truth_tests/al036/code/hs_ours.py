"""Our tracker on the RE-SORTED halves (11 days, Mar 19 dropped): fit on h1 only, predict the matches into h2.

Same method as rl_ours.py (relabelled test). The difference is the units: each half-sort unit inherits the frozen
staged spikes that coincide with its own spikes (hs_map_spikes.py), so the per-spike waveforms and positions are
reused, not recomputed. Units = trackers/units/<day>.csv (the set all 5 methods get); h2 ids are offset by
+100000 internally. Unmapped staged spikes are dropped.
  fit   : non-negative logistic regression on h1 only (Q1 vs Q2), all shanks, clue set 'current'
  match : per shank, h1 Q2 x h2 Q3, refine + mutual best + margin 1 + own-range delta
usage: python hs_ours.py <day> [...]  -> trackers/runs/ours/<day>.csv (h1_unit, shank, best_h2, accepted), meta json
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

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
OUT = C.ROOT / "trackers" / "runs" / "ours"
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
    mp = np.load(C.RUNS / "spike_map" / f"{name}.npz")
    assert np.array_equal(mp["event_rows"], np.asarray(rec.event_rows)), "spike map is out of date"
    U = pd.read_csv(C.ROOT / "trackers" / "units" / f"{day}.csv")
    s1 = set(U.cluster_id[U.half == "h1"]); s2 = set(U.cluster_id[U.half == "h2"])
    u1, u2 = mp["unit_h1"], mp["unit_h2"]
    in1, in2 = np.isin(u1, list(s1)), np.isin(u2, list(s2))
    assert not (in1 & in2).any()
    rec.session_idx = np.where(in1, 0, np.where(in2, 1, -1)).astype(np.int64)
    rec.cluster_id = np.where(in1, u1, np.where(in2, u2 + RELABEL, -1)).astype(np.int64)
    sh_ch = KP.shank_of_channels(np.asarray(rec.channel_locations))
    T1 = unit_table(rec, 0, {int(u): "good" for u in s1}, sh_ch, rng)
    T2 = unit_table(rec, 1, {int(u) + RELABEL: "good" for u in s2}, sh_ch, rng)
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
            rows.append(dict(day=day, shank=k, h1_unit=int(ua[i]), best_h2=int(ub[best[i]]) - RELABEL,
                             accepted=bool(ok[i]), score=float(S[i, best[i]]), delta=d))
    print(f"[ours] {name}: done ({time.time() - t0:.0f}s), weights {dict(zip(FEATS, np.round(w, 3)))}", flush=True)
    return rows, dict(weights=dict(zip(FEATS, w.tolist())), intercept=float(b), dw=float(dw),
                      n_h1=int(len(T1["unit"])), n_h2=int(len(T2["unit"])),
                      h1_units=[int(u) for u in T1["unit"]], h2_units=[int(u) - RELABEL for u in T2["unit"]])


def main(days):
    OUT.mkdir(parents=True, exist_ok=True)
    for day in days:
        rng = np.random.default_rng(0)
        rows, meta = run_day(day, rng)
        pd.DataFrame(rows).to_csv(OUT / f"{day}.csv", index=False)
        (OUT / f"{day}_meta.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
