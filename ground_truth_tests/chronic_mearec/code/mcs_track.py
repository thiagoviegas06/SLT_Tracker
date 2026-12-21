"""SLT_Tracker v1 across two chronic MEArec days, on the Kilosort sort or on a SLAy-merged sort (2026-11-23).

The first cross-day run of v1 with exact identity. Same code path as v1 on ExtraDatasets_GT's MEArec re-sort test
(HANDOFF_2026-11-12 section 2), with day A / day B in place of the two halves:
  xd_stage.stage     <= 1000 snippets per unit, 10 channels, 32 -> 30 kHz, bandpass + CMR (read from the day's
                     recording.bin in the sort's channel order, in uV, by ChronicSource below)
  xd_sltnn.run       per-spike SLT breakdowns, AL032 NN4 checkpoint unchanged (as every MEArec scorecard test;
                     NOT the 11-17 plan's "network trained on day 1", which does not exist yet)
  xd_motion.estimate DREDge rigid on both days' staged spikes, day B placed right after day A (absolute time =
                     day index x 600 s + spike time); then v1's label-free offset refinement (F27.refine)
  xd_diagnose.dump_rec + xd_rules (CHOSEN: margin 1, fragment flag slack 1, range rule target 0.2)
  score fitted on day A (its first vs second quarter), as v1 fits on part 1.
Units: the sort-only qc filter (xd_gt.qc: >= 300 spikes, >= 0.1 Hz, >= 50 uV, RP contamination <= 0.1) of the sort
being tracked (runs/<set>/<day>/qc.csv or runs_slay_<v>/<set>/<day>/qc.csv, written by mcs_gt.py / mcs_slay_score.py).
Answer key: the census of that same sort (gt/ or gt_slay_<v>/<set>_units.csv): true pairs = one-to-one clean units of
one neuron on both days, no-partner = one-to-one units whose neuron has no clean unit on the other day; scored with
xd_score.score (found, wrong, no-partner matched; accuracy = found / (found + wrong + no-partner matched)).
Working folder: track/<sort>/<set>_<A>_<B>/ (runs/<h1|h2>/{sorter_output -> the sort, stage/}, trackers/units,
motion/, result.csv, score.json).
usage: python mcs_track.py <set> <dayA> <dayB> [--sort ks|slay_su|slay_all] [--steps stage,slt,motion,match,score]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
XDC = Path("/scratch/tjv235/lab_research/fall_2026/ICLR_push/SLT_Tracker/ExtraDatasets_GT/code")
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(XDC))
import mcs_config as MC  # noqa: E402

REC = "chronic"                 # the 'recording' name inside the shim (one per working folder)
PARTS = ("h1", "h2")


def sort_dirs(sort):
    return (MC.ROOT / "runs", MC.ROOT / "gt") if sort == "ks" else (MC.ROOT / f"runs_{sort}", MC.ROOT / f"gt_{sort}")


def make_shim(s, days, sort):
    runs, _ = sort_dirs(sort)
    root = MC.ROOT / "track" / sort / f"{s}_{days[0]}_{days[1]}"
    T = []
    for k, (p, d) in enumerate(zip(PARTS, days)):
        t = next(x for x in MC.tasks() if x["rec"] == s and x["part"] == d)
        n = t["stop"] - t["start"]
        w = json.loads((runs / s / d / "window.json").read_text())
        T.append(dict(kind="mearec", rec=REC, part=p, day=d, set=s, source=t["source"], gt=t["gt"], fs=t["fs"],
                      n_saved=t["n_saved"], gain_uv=t["gain_uv"], perm=w["perm"], start=k * n, stop=(k + 1) * n,
                      real_run=str(runs / s / d)))
        rd = root / "runs" / REC / p
        rd.mkdir(parents=True, exist_ok=True)
        for f in ("sorter_output", "units.csv", "RawWaveforms", "qc.csv"):
            if not (rd / f).exists():
                os.symlink(runs / s / d / f, rd / f)
    shim = SimpleNamespace(ROOT=root, RUNS=root / "runs", WORK=root / "work", tasks=lambda: list(T),
                           task=lambda i: T[i], run_dir=lambda t: root / "runs" / t["rec"] / t["part"],
                           work_dir=lambda t: root / "work" / t["rec"] / t["part"])
    return shim, T


class ChronicSource:
    """xd_stage.Source for a chronic day: recording.bin (int16, 0.195 uV/bit) in the sort's channel order, in uV.
    Ignores t['start'] (the shim places day B after day A only for the motion timeline)."""
    def __init__(self, t):
        self.t = t
        self.n = t["stop"] - t["start"]
        self.d = np.memmap(t["source"], np.int16, "r", shape=(self.n, t["n_saved"]))
        self.perm = np.asarray(t["perm"])

    def read(self, a, b):
        a, b = max(a, 0), min(b, self.n)
        return np.asarray(self.d[a:b][:, self.perm], np.float64) * self.t["gain_uv"]


def patch(shim):
    import xd_gt as X, xd_stage as XS, xd_ours as XO, xd_motion as XM, xd_diagnose as XD, xd_sltnn as XN, xd_relabel as XR
    for m in (X, XS, XO, XM, XD, XN, XR):
        m.C = shim
    XO.OUT = shim.ROOT / "trackers" / "runs" / "ours"
    XM.OUT = shim.ROOT / "motion"
    return SimpleNamespace(X=X, XS=XS, XO=XO, XM=XM, XD=XD, XN=XN)


def units_table(shim, T):
    rows = []
    for t in T:
        q = pd.read_csv(Path(t["real_run"]) / "qc.csv"); q = q[q["pass"]]
        u = pd.read_csv(Path(t["real_run"]) / "units.csv").set_index("cluster_id")
        for c in q.cluster_id:
            rows.append(dict(half=t["part"], part=t["part"], cluster_id=int(c), n_spikes=int(u.n_spikes[c]),
                             peak_channel=int(u.peak_channel[c])))
    U = pd.DataFrame(rows)
    (shim.ROOT / "trackers" / "units").mkdir(parents=True, exist_ok=True)
    U.to_csv(shim.ROOT / "trackers" / "units" / f"{REC}.csv", index=False)
    return U


def step_stage(M, shim, T, U):
    for t in T:
        out = shim.run_dir(t) / "stage"
        if (out / "snippets.npz").exists():
            print(f"[stage] exists: {out}", flush=True); continue
        so = shim.run_dir(t) / "sorter_output"
        st = np.load(so / "spike_times.npy").ravel().astype(np.int64)
        sc = np.load(so / "spike_clusters.npy").ravel().astype(np.int64)
        M.XS.stage(t, U[U.part == t["part"]], st, sc, out, src=ChronicSource(t))


class _NoCopy(np.ndarray):
    """make_rec's `z['waveforms'].astype(np.float32)` without the copy (the 8 GB session cap; ~3 GB per day)."""
    def astype(self, dtype, *a, **k):
        v = self.view(np.ndarray)
        return v if v.dtype == np.dtype(dtype) else v.astype(dtype, *a, **k)


def step_slt(M, shim, T):
    import torch
    torch.set_num_threads(2)
    orig = M.XN.make_rec

    def make_rec_lowmem(z, t):
        d = {k: z[k] for k in z.files}
        d["waveforms"] = d["waveforms"].view(_NoCopy)
        return orig(d, t)
    M.XN.make_rec = make_rec_lowmem
    for t in T:
        M.XN.run(shim.run_dir(t) / "stage" / "snippets.npz", t, "cpu")


def build_part(M, T, si):
    """xd_ours.build_rec for ONE part (same times, ids and session index), so both days' snippets are never in
    memory together (build_rec concatenates them: ~12 GB here, over the session's 8 GB)."""
    off = sum(int(round((t["stop"] - t["start"]) * 30000 / t["fs"])) + 30000 for t in T[:si])
    z = np.load(M.XO.stage_dir(T[si]) / "snippets.npz")
    n = len(z["cluster_id"])
    return SimpleNamespace(waveforms=z["waveforms"], spike_times=(z["spike_times30"] + off).astype(np.int64),
                           cluster_id=(z["cluster_id"] + si * M.XO.RELABEL).astype(np.int64),
                           spike_channels=z["peak_channel"].astype(np.int64), session_idx=np.full(n, si, np.int64),
                           channel_lookup=z["channel_lookup"], channel_locations=z["channel_locations"], fs=30000.0)


def dump_rec_lowmem(M, rng):
    """xd_diagnose.dump_rec (MOTION rigid, SLT histogram clue), line for line, except the unit tables are built
    from one part at a time (build_part). Same rng order: part 1's table first, then part 2's."""
    XO, XD = M.XO, M.XD
    H, F27, F32 = XD.H, XD.F27, XD.F32
    from xd_ours import FEATS, SHIFTS, apply, circ, fit_nonneg, half, raw_dist, unit_table, zfeat
    T = M.X.pairs_of(REC)
    U = pd.read_csv(XO.units_csv(REC))
    s1, s2 = U.cluster_id[U.half == "h1"], U.cluster_id[U.half == "h2"]
    tabs = []
    for si, labs in ((0, {int(u): "good" for u in s1}), (1, {int(u) + XO.RELABEL: "good" for u in s2})):
        r = build_part(M, T, si)
        tabs.append(unit_table(r, si, labs, np.zeros(len(r.channel_locations), np.int64), rng))
        del r
    T1, T2 = tabs
    for Tk, t, off in ((T1, T[0], 0), (T2, T[1], XO.RELABEL)):
        lr = XO.full_lrate(t, Tk["unit"], off)
        Tk["lrate0"], Tk["lrate1"] = lr[:, 0], lr[:, 1]
        XO.slt_hist(Tk, t, off)
    for Tk in (T1, T2):
        Tk["depth0"], Tk["depth1"] = Tk["depth0"].copy(), Tk["depth1"].copy()
    XD.motion_correct(T1, REC, 0, "resort"); XD.motion_correct(T2, REC, 1, "resort")
    m = np.flatnonzero(T1["shank"] == 0)
    D = raw_dist(half(T1, 0, m), half(T1, 1, m)); ii = np.eye(len(m), dtype=bool)
    Pd, Nd = D[ii], D[~ii]
    sc = H.scale_of(Pd)
    Xf = np.r_[zfeat(Pd, sc), zfeat(Nd, sc)]; y = np.r_[np.ones(len(Pd)), np.zeros(len(Nd))]
    w, b = fit_nonneg(Xf, y)
    score = lambda D, w=w, b=b: b - zfeat(D, sc).reshape(-1, len(FEATS)).dot(w).reshape(D.shape[:2])  # noqa: E731
    dw = F32.null_delta_within([T1], score, (0,))
    iy = FEATS.index("depth")
    PA, PB = half(T1, 1), half(T2, 0)
    mA, mB = np.flatnonzero(T1["shank"] == 0), np.flatnonzero(T2["shank"] == 0)
    off = F27.refine(PA, PB, mA, mB, score, np.zeros(len(mB)))[0]
    PAk, PBc = {f: PA[f][mA] for f in FEATS}, apply(PA, PB, mA, mB, off)
    D = raw_dist(PAk, PBc)
    Dn = [raw_dist(PAk, dict(PBc, depth=circ(PBc["depth"], d))) for d in SHIFTS]
    sa, sb = H.selfs(T1, mA, score), H.selfs(T2, mB, score)
    d = min(F32.null_delta_masked([(0, mA, mB, D, Dn, sa, sb)], score, iy), dw)
    d = np.nan if np.isinf(d) else d
    Sn = np.stack([score(x) for x in Dn])
    W1 = score(raw_dist(half(T1, 0, mA), half(T1, 1, mA))); W2 = score(raw_dist(half(T2, 0, mB), half(T2, 1, mB)))
    return dict(S=score(D), Sn=Sn, sa=sa, sb=sb, delta=d, D=D, W1=W1, W2=W2, dw=dw, ua=T1["unit"][mA],
                ub=T2["unit"][mB] - XO.RELABEL, w=w, b=b, scale=np.array([sc[f] for f in FEATS]),
                off=np.array([float(off[f]) if f in off and np.ndim(off[f]) == 0 else 0.0 for f in FEATS]))


def step_match(M, shim, T):
    from xd_rules import CHOSEN, alike, decide2, delta_of
    M.XD.MOTION = "rigid"; M.XO.SLT_HIST = True; M.XO.RELABEL_TEST = False
    z = dump_rec_lowmem(M, np.random.default_rng(0))
    np.savez_compressed(shim.ROOT / "dump.npz", **z)
    m, c, a = CHOSEN["m"], CHOSEN["c"], CHOSEN["alpha"]
    A1, A2 = alike(z["W1"], z["sa"], c), alike(z["W2"], z["sb"], c)
    delta = delta_of(z, A1, m, a, M.XD.FEATS.index("depth"))[0]
    best, ok = decide2(z, m, False, A1, A2, delta)
    R = pd.DataFrame(dict(day_a=T[0]["day"], day_b=T[1]["day"], unit_a=z["ua"], unit_b=z["ub"][best], accepted=ok,
                          score=z["S"][np.arange(len(best)), best], delta=delta, a_fragments=A1.sum(1),
                          b_fragments=A2.sum(1)[best]))
    R.to_csv(shim.ROOT / "result.csv", index=False)
    print(f"[match] {len(R)} day-A units, {int(ok.sum())} accepted, delta {delta:.2f}, weights "
          f"{dict(zip(M.XD.FEATS, np.round(z['w'], 3)))}, offset {dict(zip(M.XD.FEATS, np.round(z['off'], 2)))}", flush=True)


def step_score(shim, T, sort):
    import mcs_gt as G
    from xd_score import score
    _, gt = sort_dirs(sort)
    s = T[0]["set"]; a, b = T[0]["day"], T[1]["day"]
    Ug = pd.read_csv(gt / f"{s}_units.csv")
    P, N = G.day_pairs(Ug, a, b)
    U = pd.read_csv(shim.ROOT / "trackers" / "units" / f"{REC}.csv")
    in1, in2 = set(U.cluster_id[U.part == "h1"]), set(U.cluster_id[U.part == "h2"])
    pairs = {(x, y) for x, y in zip(P.cluster_a, P.cluster_b) if x in in1 and y in in2}
    nop1 = {c for d, c in zip(N.day, N.cluster_id) if d == a and c in in1}
    nop2 = {c for d, c in zip(N.day, N.cluster_id) if d == b and c in in2}
    R = pd.read_csv(shim.ROOT / "result.csv"); R = R[R.accepted]
    pred = set(zip(R.unit_a.astype(int), R.unit_b.astype(int)))
    out = dict(set=s, day_a=a, day_b=b, sort=sort, units_a=len(in1), units_b=len(in2), **score(pred, pairs, nop1, nop2))
    out["recall"] = round(out["found"] / max(out["true_pairs"], 1), 4)
    out["accuracy"] = round(out["found"] / max(out["found"] + out["wrong"] + out["no_partner_matched"], 1), 4)
    # by neuron: matches between two units mostly of the same true neuron, whatever their clean / one-to-one status
    ua = Ug[Ug.day == a].set_index("cluster_id"); ub = Ug[Ug.day == b].set_index("cluster_id")
    same = [(ua.neuron.get(x, -1) == ub.neuron.get(y, -2) and ua.neuron.get(x, -1) >= 0
             and ua.main_share.get(x, 0) >= 0.5 and ub.main_share.get(y, 0) >= 0.5) for x, y in pred]
    out["matches_same_neuron"] = int(sum(same))
    (shim.ROOT / "score.json").write_text(json.dumps(out, indent=1))
    print("[score]", out, flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set"); ap.add_argument("day_a"); ap.add_argument("day_b")
    ap.add_argument("--sort", default="ks")
    ap.add_argument("--steps", default="stage,slt,motion,match,score")
    a = ap.parse_args()
    steps = a.steps.split(",")
    shim, T = make_shim(a.set, (a.day_a, a.day_b), a.sort)
    M = patch(shim)
    U = units_table(shim, T)
    print(f"[track] {a.set} {a.day_a} -> {a.day_b}, sort {a.sort}: {int((U.part == 'h1').sum())} / "
          f"{int((U.part == 'h2').sum())} units -> {shim.ROOT}", flush=True)
    t0 = time.time()
    if "stage" in steps:
        step_stage(M, shim, T, U)
    if "slt" in steps:
        step_slt(M, shim, T)
    if "motion" in steps:
        M.XM.estimate([REC])
    if "match" in steps:
        step_match(M, shim, T)
    if "score" in steps:
        step_score(shim, T, a.sort)
    print(f"[track] done ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
