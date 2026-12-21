"""Our tracker's new-dataset versions on AL032, both tests: one data load per day, several versions.

Versions (as ExtraDatasets_GT/code/xd_ours.py):
  orig        the AL032 method unchanged (margin 1 + own-range delta, AL032 SLT codebook encoder) -- a check: must
              reproduce trackers/runs/ours/<day>.csv (re-sort) / relabel/results/ours_<day>.csv (relabelled) exactly
  norange     without the 'same unit' range condition (score >= min(own within-half scores) - delta)
  norange_slt the same, with the codebook clue (l1sc) replaced by the SLT network's per-unit atom histogram: the
              UnitMatch + SLT input already built for each test (trackers/slt/<day>.npz, relabel/slt/<day>.npz;
              network nnv4_scale_s1to12_502030_search_s1; L1 -> sqrt -> L2 per CV half, CV = first / second half
              of the unit's SLT spikes in time, matching the unit-table halves' time order)
Everything else (units, loading, fit on h1 Q1 vs Q2, refine, delta, mutual best, margin 1) is hs_ours.py /
rl_ours.py line for line.
usage: python al_ours_variants.py [--relabel] [--out-orig DIR] <day> [...]
  re-sort   -> trackers/runs/ours_norange/<day>.csv, trackers/runs/ours_norange_slt/<day>.csv (+ _meta.json)
  relabel   -> relabel/results/ours_norange_<day>.csv, relabel/results/ours_norange_slt_<day>.csv
  orig      -> --out-orig DIR (default: not written, only compared)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import hs_config as C  # noqa: E402
import hs_ours as H  # noqa: E402  (chdirs into new_localization and sets up our tracker's imports)
from hs_ours import (F27, F32, FEATS, KP, SHIFTS, apply, circ, decide, fit_nonneg, half, raw_dist,  # noqa: E402
                     unit_table, zfeat)

RELABEL = H.RELABEL
SHANKS = tuple(range(C.N_SHANKS))
VERSIONS = (("orig", True, False), ("norange", False, False), ("norange_slt", False, True))


def load_resort(day, rng):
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
    z = np.load(C.ROOT / "trackers" / "slt" / f"{day}.npz")
    emb = {(int(s), int(o)): e for s, o, e in zip(z["session_id"], z["original_ids"], z["weighted_sqrt_cosine_embedding_cv"])}
    key1 = lambda u: (0, int(u))  # noqa: E731
    key2 = lambda u: (1, int(u) - RELABEL)  # noqa: E731
    return T1, T2, emb, key1, key2


def load_relabel(day, rng):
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
    z = np.load(C.ROOT / "relabel" / "slt" / f"{day}.npz")
    emb = {(int(s), int(o)): e for s, o, e in zip(z["session_id"], z["original_ids"], z["weighted_sqrt_cosine_embedding_cv"])}
    key1 = lambda u: (0, int(u))  # noqa: E731
    key2 = lambda u: (1, int(u))  # noqa: E731  (relabel ids: h2 = original + 100000, as T2's units)
    return T1, T2, emb, key1, key2


def with_slt(T, emb, key):
    T = dict(T)
    missing = [int(u) for u in T["unit"] if key(u) not in emb]
    assert not missing, f"{len(missing)} units without an SLT histogram, e.g. {missing[:5]}"
    E = np.stack([emb[key(u)] for u in T["unit"]])
    T["l1sc0"], T["l1sc1"] = E[:, 0].astype(np.float64), E[:, 1].astype(np.float64)
    return T


def fit_match(day, T1, T2, use_range, relabel_test):
    pos, neg = [], []
    for k in SHANKS:
        m = np.flatnonzero(T1["shank"] == k)
        D = raw_dist(half(T1, 0, m), half(T1, 1, m)); ii = np.eye(len(m), dtype=bool)
        pos.append(D[ii]); neg.append(D[~ii])
    Pd, Nd = np.concatenate(pos), np.concatenate(neg)
    sc = H.scale_of(Pd)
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
        sa, sb = H.selfs(T1, mA, score), H.selfs(T2, mB, score)
        d = min(F32.null_delta_masked([(k, mA, mB, D, Dn, sa, sb)], score, iy), dw)
        d = None if np.isinf(d) else d
        S = score(D)
        best, ok = decide(S, sa, sb, d if use_range else None, 1.0, True)
        ua, ub = T1["unit"][mA], T2["unit"][mB]
        for i in range(len(mA)):
            if relabel_test:
                truth = int(ua[i]) + RELABEL
                rows.append(dict(day=day, shank=k, h1_unit=int(ua[i]), partner_in_shank=bool(truth in set(ub.tolist())),
                                 best=int(ub[best[i]]) - RELABEL, accepted=bool(ok[i]),
                                 top1_correct=bool(ub[best[i]] == truth), delta=d))
            else:
                rows.append(dict(day=day, shank=k, h1_unit=int(ua[i]), best_h2=int(ub[best[i]]) - RELABEL,
                                 accepted=bool(ok[i]), score=float(S[i, best[i]]), delta=d))
    meta = dict(weights=dict(zip(FEATS, w.tolist())), intercept=float(b), dw=float(dw),
                n_h1=int(len(T1["unit"])), n_h2=int(len(T2["unit"])),
                h2_units=[int(u) - RELABEL for u in T2["unit"]])
    return pd.DataFrame(rows), meta


def same(a, b):
    a, b = a.reset_index(drop=True), b.reset_index(drop=True)
    cols = [c for c in a.columns if c != "score"]
    eq = a[cols].astype(str).equals(b[cols].astype(str))
    if eq and "score" in a:
        eq = np.allclose(a.score.values, b.score.values, rtol=1e-9, atol=1e-9)
    return eq


def main(argv):
    relabel_test = "--relabel" in argv
    out_orig = None
    if "--out-orig" in argv:
        i = argv.index("--out-orig"); out_orig = Path(argv[i + 1]); argv = argv[:i] + argv[i + 2:]
    days = [a for a in argv if not a.startswith("--")]
    # random spike sampling as the original runs: hs_ours.main seeds per day; rl_ours.main seeded once and ran the days
    # in this order: 2019-11-22 2020-01-07 2019-11-21 2019-12-03 2019-12-13 2020-01-16 2020-02-04 2020-02-19 2020-03-06
    # 2020-03-19 2020-03-31 2020-06-03 (relabel/logs/ours_all.log) -- pass the days in that order to reproduce it
    shared = np.random.default_rng(0)
    for day in days:
        t0 = time.time()
        rng = shared if relabel_test else np.random.default_rng(0)
        T1, T2, emb, k1, k2 = (load_relabel if relabel_test else load_resort)(day, rng)
        print(f"[al-ours] {day} {'relabel' if relabel_test else 'resort'}: h1 {len(T1['unit'])} / h2 {len(T2['unit'])} "
              f"units ({time.time() - t0:.0f}s)", flush=True)
        for name, use_range, slt in VERSIONS:
            A, B = (with_slt(T1, emb, k1), with_slt(T2, emb, k2)) if slt else (T1, T2)
            R, meta = fit_match(day, A, B, use_range, relabel_test)
            if name == "orig":
                ref = (C.ROOT / "relabel" / "results" / f"ours_{day}.csv") if relabel_test else \
                      (C.ROOT / "trackers" / "runs" / "ours" / f"{day}.csv")
                ok = same(R, pd.read_csv(ref))
                print(f"[al-ours] {day} orig reproduces {ref.name}: {ok}", flush=True)
                if out_orig:
                    out_orig.mkdir(parents=True, exist_ok=True); R.to_csv(out_orig / f"{day}.csv", index=False)
                continue
            if relabel_test:
                out = C.ROOT / "relabel" / "results"; f = out / f"ours_{name}_{day}.csv"
                mf = out / f"ours_{name}_{day}_meta.json"
            else:
                out = C.ROOT / "trackers" / "runs" / f"ours_{name}"; f = out / f"{day}.csv"; mf = out / f"{day}_meta.json"
            out.mkdir(parents=True, exist_ok=True)
            R.to_csv(f, index=False); mf.write_text(json.dumps(meta, indent=1))
            print(f"[al-ours] {day} {name}: accepted {int(R.accepted.sum())} / {len(R)}, "
                  f"weights { {f: round(v, 3) for f, v in meta['weights'].items()} }", flush=True)
        print(f"[al-ours] {day}: done ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
