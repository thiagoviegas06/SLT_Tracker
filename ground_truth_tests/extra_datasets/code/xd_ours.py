"""Our tracker on one extra-dataset recording: fit on part 1 only (its Q1 vs Q2), predict the matches into part 2.

Same method and code path as HalfSession_GT/code/hs_ours.py (clues raw, l1sc = SLT codebook encoder
sae_l1_smooth_compact, depth, x, lamp, width, lrate; non-negative logistic regression; refine + mutual best + margin
+ own-range delta). Differences, all forced by the data:
  - spikes and snippets come from xd_stage.py (the units every method gets, <= 1000 snippets per unit at 30 kHz)
    instead of the AL032 frozen staging;
  - single-shank NP1 probes: one shank (0) instead of four;
  - the firing-rate clue (lrate) is recomputed from the unit's FULL spike train with the same definition
    (spikes in the half / its first-to-last span), since the snippets are a sample.
Relabelled test (--relabel): units relabel/trackers/units, snippets relabel/runs/<rec>/<part>/stage, firing rate from
the whole-recording sort's spikes in each part -> relabel/trackers/runs/ours/.
--no-margin: the same, without the 'best beats the runner-up by >= 1' acceptance condition -> runs/ours_nomargin/.
--no-range: without the 'same unit' range condition (score >= min(own within-part scores) - delta) -> runs/ours_norange/.
--codebook: the SLT codebook encoder retrained on the family's part-1 spikes (xd_codebook.py) -> runs/<variant>_cb/.
--kmeans: the k-means codebook retrained on the family's part-1 spikes, 4-atom NNLS codes -> runs/<variant>_km/.
--slt-hist: the codebook clue replaced by the SLT network's per-unit atom histogram (the UnitMatch + SLT input)
-> runs/<variant>_slt/.
usage: python xd_ours.py [--relabel] [--no-margin] [--no-range] [--codebook | --kmeans | --slt-hist] <rec> [...]  -> trackers/runs/ours/<rec>.csv (h1_unit, best_h2, accepted, score)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, "/scratch/tjv235/lab_research/fall_2026/ICLR_push/SLT_Tracker/HalfSession_GT/code")
import xd_config as C  # noqa: E402
import xd_gt as X  # noqa: E402
import hs_ours as H  # noqa: E402  (chdirs into new_localization and sets up our tracker's imports)
from hs_ours import (F27, F32, FEATS, SHIFTS, apply, circ, decide, fit_nonneg, half, raw_dist,  # noqa: E402
                     unit_table, zfeat)

RELABEL = H.RELABEL
OUT = C.ROOT / "trackers" / "runs" / "ours"
RELABEL_TEST = False
MARGIN = 1.0           # best must beat the runner-up by this much; --no-margin sets None (rule removed)
RANGE = True           # 'same unit' range (own-range delta) condition; --no-range removes it
SLT_HIST = False       # --slt-hist: the codebook clue (l1sc) replaced by the SLT network's atom histogram


def slt_hist(T, t, off):
    """per unit and half (first / second half of its snippets in time, as session_units splits them): the weighted
    atom histogram of the SLT network's per-spike breakdowns (xd_sltnn.py), L1 -> sqrt -> L2, i.e. the UnitMatch + SLT
    vector; our 1 - cos distance on it is 1 - Bhattacharyya. Replaces T['l1sc0'], T['l1sc1']."""
    z = np.load(stage_dir(t) / "snippets.npz"); s = np.load(stage_dir(t) / "slt_nnv4.npz")
    cl, atom, w = z["cluster_id"], s["source_temporal_atom"].astype(np.int64), s["source_weight"].astype(np.float64)
    for h in (0, 1):
        V = np.zeros((len(T["unit"]), 16))
        for i, u in enumerate(T["unit"]):
            r = np.flatnonzero(cl == u - off); k = len(r) // 2
            r = r[:k] if h == 0 else r[k:]
            a, ww = atom[r], w[r]; act = a >= 0
            V[i] = np.bincount(a[act], weights=ww[act], minlength=16)
        V = np.sqrt(V / np.maximum(V.sum(1, keepdims=True), 1e-12))
        T[f"l1sc{h}"] = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)


def use_codebook(fam, kind="sae"):
    """swap the AL032 SLT codebook encoder for one retrained on this family's part-1 spikes (xd_codebook.py).
    kind 'sae': the retrained autoencoder; 'km': the retrained k-means atoms (km35_s0), each spike coded by greedy
    non-negative 4-atom OMP (l2_eval.omp, K = 4), as the k-means codebook was coded in l3_codebooks.py."""
    if kind == "km":
        from l2_eval import omp, unitnorm
        A = unitnorm(np.load(C.ROOT / "codebooks" / fam / "km35_s0.npz")["atoms"].astype(np.float64))

        def km_encode(stem, pen, hidden, X):
            return omp(X, A, 4, True, record=(4,))[4].astype(np.float32), None
        H.F21.sae_encode = km_encode
        return
    import torch
    import torch.nn as nn
    pt = C.ROOT / "codebooks" / fam / "sae_l1_smooth_compact_data_s0.pt"
    st = torch.load(pt, map_location="cpu")["state"]
    enc = nn.Sequential(nn.Linear(90, 64), nn.ReLU(), nn.Linear(64, 16), nn.ReLU())
    enc.load_state_dict({k[4:]: v for k, v in st.items() if k.startswith("enc.")})

    def sae_encode(stem, pen, hidden, X):        # same signature / output as l2_eval.sae_encode
        assert stem == "sae_l1_smooth_compact" and tuple(hidden) == (64,)
        with torch.no_grad():
            return enc(torch.from_numpy(X.astype(np.float32))).numpy(), None
    H.F21.sae_encode = sae_encode


def stage_dir(t):
    if RELABEL_TEST:
        import xd_relabel as XR
        return XR.run_dir(t) / "stage"
    return C.run_dir(t) / "stage"


def units_csv(rec):
    return (C.ROOT / "relabel" / "trackers" if RELABEL_TEST else C.ROOT / "trackers") / "units" / f"{rec}.csv"
SHANKS = (0,)


def build_rec(rec):
    T = X.pairs_of(rec)
    parts = []
    off = 0
    for si, t in enumerate(T):
        z = np.load(stage_dir(t) / "snippets.npz")
        parts.append(dict(W=z["waveforms"], t=z["spike_times30"] + off, cl=z["cluster_id"] + si * RELABEL,
                          pk=z["peak_channel"], si=np.full(len(z["cluster_id"]), si), lookup=z["channel_lookup"],
                          loc=z["channel_locations"]))
        off += int(round((t["stop"] - t["start"]) * 30000 / t["fs"])) + 30000
    assert np.array_equal(parts[0]["lookup"], parts[1]["lookup"]) and np.array_equal(parts[0]["loc"], parts[1]["loc"])
    cat = lambda k: np.concatenate([p[k] for p in parts])  # noqa: E731
    return SimpleNamespace(waveforms=cat("W"), spike_times=cat("t").astype(np.int64), cluster_id=cat("cl").astype(np.int64),
                           spike_channels=cat("pk").astype(np.int64), session_idx=cat("si").astype(np.int64),
                           channel_lookup=parts[0]["lookup"], channel_locations=parts[0]["loc"], fs=30000.0), T


def full_lrate(t, units, off):
    """lrate per unit and half from the full spike train (f12_crossday.session_units' definition)."""
    if RELABEL_TEST:
        import xd_relabel as XR
        st, sc = XR.part_spikes(t)
    else:
        so = C.run_dir(t) / "sorter_output"
        st = np.load(so / "spike_times.npy").ravel().astype(np.int64); sc = np.load(so / "spike_clusters.npy").ravel()
    out = np.zeros((len(units), 2))
    for i, u in enumerate(units):
        s = np.sort(st[sc == u - off]); h = len(s) // 2
        for j, p in enumerate((s[:h], s[h:])):
            out[i, j] = np.log(len(p) / max((p[-1] - p[0]) / t["fs"], 1.0))
    return out


def run_rec(rec, rng):
    t0 = time.time()
    r, T = build_rec(rec)
    U = pd.read_csv(units_csv(rec))
    s1, s2 = U.cluster_id[U.half == "h1"], U.cluster_id[U.half == "h2"]
    sh_ch = np.zeros(len(r.channel_locations), np.int64)
    T1 = unit_table(r, 0, {int(u): "good" for u in s1}, sh_ch, rng)
    T2 = unit_table(r, 1, {int(u) + RELABEL: "good" for u in s2}, sh_ch, rng)
    for Tk, t, off in ((T1, T[0], 0), (T2, T[1], RELABEL)):
        lr = full_lrate(t, Tk["unit"], off)
        Tk["lrate0"], Tk["lrate1"] = lr[:, 0], lr[:, 1]
        if SLT_HIST:
            slt_hist(Tk, t, off)
    print(f"[ours] {rec}: h1 {len(T1['unit'])} / {len(s1)} and h2 {len(T2['unit'])} / {len(s2)} units "
          f"({time.time() - t0:.0f}s)", flush=True)

    pos, neg = [], []
    for k in SHANKS:
        m = np.flatnonzero(T1["shank"] == k)
        D = raw_dist(half(T1, 0, m), half(T1, 1, m)); ii = np.eye(len(m), dtype=bool)
        pos.append(D[ii]); neg.append(D[~ii])
    Pd, Nd = np.concatenate(pos), np.concatenate(neg)
    sc = H.scale_of(Pd)
    Xf = np.r_[zfeat(Pd, sc), zfeat(Nd, sc)]; y = np.r_[np.ones(len(Pd)), np.zeros(len(Nd))]
    w, b = fit_nonneg(Xf, y)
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
        best, ok = decide(S, sa, sb, d if RANGE else None, MARGIN, True)
        ua, ub = T1["unit"][mA], T2["unit"][mB]
        for i in range(len(mA)):
            rows.append(dict(rec=rec, shank=k, h1_unit=int(ua[i]), best_h2=int(ub[best[i]]) - RELABEL,
                             accepted=bool(ok[i]), score=float(S[i, best[i]]), delta=d))
    print(f"[ours] {rec}: done ({time.time() - t0:.0f}s), weights {dict(zip(FEATS, np.round(w, 3)))}", flush=True)
    return rows, dict(weights=dict(zip(FEATS, w.tolist())), intercept=float(b), dw=float(dw),
                      n_h1=int(len(T1["unit"])), n_h2=int(len(T2["unit"])))


def main(recs):
    global OUT, RELABEL_TEST, MARGIN, RANGE, SLT_HIST
    nm, nr = "--no-margin" in recs, "--no-range" in recs
    cb, km, sh = "--codebook" in recs, "--kmeans" in recs, "--slt-hist" in recs
    recs = [r for r in recs if r not in ("--no-margin", "--no-range", "--codebook", "--kmeans", "--slt-hist")]
    if recs and recs[0] == "--relabel":
        RELABEL_TEST, recs = True, recs[1:]
        OUT = C.ROOT / "relabel" / "trackers" / "runs" / "ours"
    if nm:
        MARGIN, OUT = None, OUT.parent / "ours_nomargin"
    if nr:
        RANGE, OUT = False, OUT.parent / ("ours_nomargin_norange" if nm else "ours_norange")
    if cb:
        OUT = OUT.parent / (OUT.name + "_cb")
    elif km:
        OUT = OUT.parent / (OUT.name + "_km")
    elif sh:
        SLT_HIST, OUT = True, OUT.parent / (OUT.name + "_slt")
    OUT.mkdir(parents=True, exist_ok=True)
    for rec in recs:
        if cb or km:
            use_codebook("mearec" if rec.startswith("mearec") else "extra", "km" if km else "sae")
        rows, meta = run_rec(rec, np.random.default_rng(0))
        pd.DataFrame(rows).to_csv(OUT / f"{rec}.csv", index=False)
        (OUT / f"{rec}_meta.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
