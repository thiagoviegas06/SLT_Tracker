"""AL036 copy (via AL031_GT, 2026-11-13) of HalfSession_GT/code/al_frag.py (both tests): DREDge + fragment-aware rules.

Differences from the AL032 file: animal and shanks from hs_config; the check compares the original rules (range rule,
no DREDge) with trackers/runs/ours/<day>.csv (relabel: relabel/results/ours_<day>.csv, days in C.DAYS order); the no-range versions without DREDge are written too
(ours_norange, ours_norange_slt), since AL036 had none. Original header follows.

The extra-datasets pipeline of our tracker on AL032 (held-out test), both tests: DREDge + fragment-aware rules.

Same steps as ExtraDatasets_GT (xd_motion.py -> xd_diagnose.dump_rec --motion rigid -> xd_rules.CHOSEN):
  motion  DREDge (spikeinterface dredge_ap, rigid, 2 s bins, all bin pairs, max 100 um), from our own per-spike
          localization of every staged spike of the day (ptp^2-weighted centre of its 10 channels, no unit labels),
          per shank (spikes by peak channel). The staged spikes are the original sort's, so one estimate serves both
          tests. -> runs/motion/<day>_shank<k>_rigid.npz
  run     al_ours_variants.py's loading and per-test fit (h1 Q1 vs Q2, all shanks) unchanged; each unit-half's depth
          minus DREDge's mean displacement over that half's spikes (as xd_diagnose.motion_correct); then per shank
          refine / delta / scores as al_ours_variants.fit_match, and the decisions:
            norange_dredge[_slt]  margin 1, mutual, no range rule                      (xd "no range rule, DREDge")
            frag_dredge[_slt]     xd_rules.CHOSEN: fragment flag c = 1, margin 1 against non-fragment runner-up,
                                  range rule with fragments out of its within-part control, target rate 0.2
                                  (shift control per shank, within control pooled over shanks, as AL032's dw)
          Check: the no-DREDge, no-range decision reproduces the saved ours_norange[_slt] outputs exactly.
usage: python al_frag.py motion <day> [...]
       python al_frag.py run [--relabel] <day> [...]
  re-sort -> trackers/runs/ours_<name>/<day>.csv ; relabel -> relabel/results/ours_<name>_<day>.csv
  (relabel: pass the days in rl_ours.py's order, see al_ours_variants.main, so the shared rng reproduces the runs)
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
import al_ours_variants as ALV  # noqa: E402  (imports hs_ours: chdirs into new_localization)
from al_ours_variants import (F27, F32, FEATS, KP, SHIFTS, apply, circ, decide, fit_nonneg, half,  # noqa: E402
                              raw_dist, zfeat)
sys.path.insert(1, "/scratch/tjv235/lab_research/fall_2026/ICLR_push/SLT_Tracker/ExtraDatasets_GT/code")
import xd_rules as XRU  # noqa: E402  (the chosen rules, same functions as on MEArec / extra-motion)

H = ALV.H
RELABEL = H.RELABEL
SHANKS = ALV.SHANKS
MOT = C.RUNS / "motion"
BIN_S, MAX_DISP = 2.0, 100.0          # xd_motion.py


# ---------------------------------------------------------------- motion
def load_day(day):
    s_name = next(s for s in KP.ANIMALS[C.ANIMAL]["sessions"] if day in s)
    return KP.load_ksfrozen_pooled(sessions=[s_name], mode="bandpass_cmr", good_units_only=False, animal=C.ANIMAL)


def spike_depths(rec, chunk=50000):
    loc = np.asarray(rec.channel_locations, np.float64)
    y = np.empty(len(rec.spike_times)); a = np.empty(len(rec.spike_times))
    for s in range(0, len(y), chunk):
        w = np.asarray(rec.waveforms[np.arange(s, min(s + chunk, len(y)))], np.float32)
        p = np.ptp(w, axis=2).astype(np.float64); q = p ** 2
        nb = rec.channel_lookup[rec.spike_channels[s:s + chunk]]
        y[s:s + chunk] = (q * loc[nb, 1]).sum(1) / q.sum(1); a[s:s + chunk] = p.max(1)
    return y, a


def motion(days):
    from spikeinterface.core import generate
    from spikeinterface.sortingcomponents.motion.dredge import dredge_ap
    import probeinterface
    MOT.mkdir(parents=True, exist_ok=True)
    for day in days:
        if all((MOT / f"{day}_shank{k}_rigid.npz").exists() for k in SHANKS):
            continue
        t0 = time.time()
        rec = load_day(day)
        T = np.asarray(rec.spike_times, np.float64) / rec.fs
        Y, A = spike_depths(rec)
        loc = np.asarray(rec.channel_locations, np.float64)
        sh_ch = KP.shank_of_channels(loc); sh = sh_ch[rec.spike_channels]
        for k in SHANKS:
            m = np.flatnonzero((sh == k) & np.isfinite(Y)); m = m[np.argsort(T[m], kind="stable")]
            ch = np.flatnonzero(sh_ch == k)
            r = generate.generate_recording(num_channels=len(ch), sampling_frequency=rec.fs,
                                            durations=[float(T.max()) + 1.0])
            probe = probeinterface.Probe(ndim=2)
            probe.set_contacts(positions=loc[ch], shapes="square", shape_params={"width": 12})
            probe.set_device_channel_indices(np.arange(len(ch)))
            r = r.set_probe(probe)
            peaks = np.zeros(len(m), dtype=[("sample_index", "int64"), ("channel_index", "int64"),
                                            ("amplitude", "float64"), ("segment_index", "int64")])
            peaks["sample_index"] = np.round(T[m] * rec.fs).astype(np.int64); peaks["amplitude"] = -A[m]
            locs = np.zeros(len(m), dtype=[("x", "float64"), ("y", "float64")]); locs["y"] = Y[m]
            mo = dredge_ap(r, peaks, locs, rigid=True, bin_s=BIN_S, bin_um=1.0, max_disp_um=MAX_DISP,
                           time_horizon_s=None, progress_bar=False, extra_outputs=False)
            disp = mo.displacement[0] if isinstance(mo.displacement, (list, tuple)) else mo.displacement
            tb = mo.temporal_bins_s[0] if isinstance(mo.temporal_bins_s, (list, tuple)) else mo.temporal_bins_s
            d = np.asarray(disp, float).ravel()
            np.savez(MOT / f"{day}_shank{k}_rigid.npz", displacement=d, t=np.asarray(tb, float), n_spikes=len(m))
            mid = C.window(f"{C.ANIMAL}_{day}", "h2")[0] / C.FS
            print(f"[motion] {day} shank {k}: {len(m):,} spikes, range {np.ptp(d):.1f} um, h2 - h1 median "
                  f"{np.median(d[tb >= mid]) - np.median(d[tb < mid]):+.1f} um ({time.time() - t0:.0f}s)", flush=True)


# ---------------------------------------------------------------- tracker
class Grab:
    """captures the Recording al_ours_variants' loaders build, for the unit-half spike times."""
    def __enter__(self):
        self.orig = KP.load_ksfrozen_pooled
        def f(*a, **k):
            self.rec = self.orig(*a, **k); return self.rec
        KP.load_ksfrozen_pooled = f
        return self

    def __exit__(self, *e):
        KP.load_ksfrozen_pooled = self.orig


def half_times(rec, si):
    """{cluster id in session si: (times of its first half, of its second half)} in seconds, split as session_units."""
    rows = np.flatnonzero(rec.session_idx == si)
    rows = rows[np.argsort(rec.spike_times[rows], kind="stable")]
    cl = rec.cluster_id[rows]; t = rec.spike_times[rows] / rec.fs
    o = np.argsort(cl, kind="stable"); cl, t = cl[o], t[o]
    out = {}
    u, st = np.unique(cl, return_index=True); en = np.r_[st[1:], len(cl)]
    for c, s, e in zip(u, st, en):
        tt = t[s:e]; k = len(tt) // 2
        out[int(c)] = (tt[:k], tt[k:])
    return out


def correct_depth(T, ht, day):
    T = dict(T); fn = {}
    for k in SHANKS:
        z = np.load(MOT / f"{day}_shank{k}_rigid.npz"); fn[k] = (z["t"], z["displacement"])
    for h in (0, 1):
        d = T[f"depth{h}"].copy()
        for i, (u, k) in enumerate(zip(T["unit"], T["shank"])):
            tb, D = fn[int(k)]
            d[i] -= np.interp(ht[int(u)][h], tb, D).mean()
        T[f"depth{h}"] = d
    return T


def fit_dump(T1, T2):
    """al_ours_variants.fit_match up to the decision; per shank the inputs every decision needs."""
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
    out = []
    for k in SHANKS:
        PA, PB = half(T1, 1), half(T2, 0)
        mA, mB = np.flatnonzero(T1["shank"] == k), np.flatnonzero(T2["shank"] == k)
        off = F27.refine(PA, PB, mA, mB, score, np.zeros(len(mB)))[0]
        PAk, PBc = {f: PA[f][mA] for f in FEATS}, apply(PA, PB, mA, mB, off)
        D = raw_dist(PAk, PBc)
        Dn = [raw_dist(PAk, dict(PBc, depth=circ(PBc["depth"], d))) for d in SHIFTS]
        sa, sb = H.selfs(T1, mA, score), H.selfs(T2, mB, score)
        d = min(F32.null_delta_masked([(k, mA, mB, D, Dn, sa, sb)], score, iy), dw)
        W1 = score(raw_dist(half(T1, 0, mA), half(T1, 1, mA))); W2 = score(raw_dist(half(T2, 0, mB), half(T2, 1, mB)))
        out.append(dict(k=k, S=score(D), Sn=np.stack([score(x) for x in Dn]), sa=sa, sb=sb, D=D, W1=W1, W2=W2,
                        delta=np.nan if np.isinf(d) else d, ua=T1["unit"][mA], ub=T2["unit"][mB]))
    return out, dict(weights=dict(zip(FEATS, w.tolist())), intercept=float(b), dw=float(dw))


def frag_decisions(Z):
    """xd_rules.CHOSEN per shank; the range rule's within-part control pooled over shanks (AL032's dw)."""
    m, c, a = XRU.CHOSEN["m"], XRU.CHOSEN["c"], XRU.CHOSEN["alpha"]
    iy = FEATS.index("depth")
    A = [(XRU.alike(z["W1"], z["sa"], c), XRU.alike(z["W2"], z["sb"], c)) for z in Z]
    need = []
    for z, (A1, _) in zip(Z, A):
        W = z["W1"].copy(); np.fill_diagonal(W, -np.inf); W[A1] = -np.inf
        need.append(XRU._need(W, z["sa"], z["sa"], m))
    d_within = XRU._pick(np.concatenate(need), a)
    out = []
    for z, (A1, A2) in zip(Z, A):
        near = np.abs(z["D"][..., iy]) < XRU.MASK_UM
        nd = []
        for Sn in z["Sn"]:
            s = Sn.copy(); s[near] = -np.inf
            nd.append(XRU._need(s, z["sa"], z["sb"], m))
        d_shift = XRU._pick(np.concatenate(nd), a)
        delta = np.nan if (np.isnan(d_shift) and np.isnan(d_within)) else np.nanmin([d_shift, d_within])
        best, ok = XRU.decide2(z, m, False, A1, A2, delta)
        out.append((best, ok, delta, A1.sum(1), A2.sum(1)[best]))
    return out


def rows_of(day, Z, dec, relabel_test):
    rows = []
    for z, (best, ok, delta, f1, f2) in zip(Z, dec):
        ua, ub = z["ua"], z["ub"]; sub = set(ub.tolist())
        for i in range(len(ua)):
            if relabel_test:
                truth = int(ua[i]) + RELABEL
                rows.append(dict(day=day, shank=z["k"], h1_unit=int(ua[i]), partner_in_shank=bool(truth in sub),
                                 best=int(ub[best[i]]) - RELABEL, accepted=bool(ok[i]),
                                 top1_correct=bool(ub[best[i]] == truth), delta=delta))
            else:
                rows.append(dict(day=day, shank=z["k"], h1_unit=int(ua[i]), best_h2=int(ub[best[i]]) - RELABEL,
                                 accepted=bool(ok[i]), score=float(z["S"][i, best[i]]), delta=delta))
    return pd.DataFrame(rows)


def save(day, name, R, meta, relabel_test):
    if relabel_test:
        out = C.ROOT / "relabel" / "results"; f = out / f"ours_{name}_{day}.csv"; mf = out / f"ours_{name}_{day}_meta.json"
    else:
        out = C.ROOT / "trackers" / "runs" / f"ours_{name}"; f = out / f"{day}.csv"; mf = out / f"{day}_meta.json"
    out.mkdir(parents=True, exist_ok=True)
    R.to_csv(f, index=False); mf.write_text(json.dumps(meta, indent=1))


def run(argv):
    relabel_test = "--relabel" in argv
    days = [a for a in argv if not a.startswith("--")]
    shared = np.random.default_rng(0)
    for day in days:
        t0 = time.time()
        rng = shared if relabel_test else np.random.default_rng(0)
        with Grab() as g:
            T1, T2, emb, k1, k2 = (ALV.load_relabel if relabel_test else ALV.load_resort)(day, rng)
        rec = g.rec
        h1t, h2t = half_times(rec, 0), half_times(rec, 1)
        for slt in (False, True):
            sfx = "_slt" if slt else ""
            A, B = (ALV.with_slt(T1, emb, k1), ALV.with_slt(T2, emb, k2)) if slt else (T1, T2)
            # no DREDge: the original rules (check against the saved run, codebook clue) and the no-range version
            Z, meta = fit_dump(A, B)
            dl = lambda z: None if np.isnan(z["delta"]) else z["delta"]  # noqa: E731
            Ro = rows_of(day, Z, [(*decide(z["S"], z["sa"], z["sb"], dl(z), 1.0, True), dl(z), 0, 0) for z in Z],
                         relabel_test)
            R0 = rows_of(day, Z, [(*decide(z["S"], z["sa"], z["sb"], None, 1.0, True), dl(z), 0, 0) for z in Z],
                         relabel_test)
            ref = (C.ROOT / "relabel" / "results" / f"ours_{day}.csv") if relabel_test else \
                  (C.ROOT / "trackers" / "runs" / "ours" / f"{day}.csv")
            ok = "n/a" if (slt or not ref.exists()) else ALV.same(Ro, pd.read_csv(ref))
            save(day, f"norange{sfx}", R0, meta, relabel_test)
            if slt:
                save(day, "orig_slt", Ro, meta, relabel_test)
            Ac, Bc = correct_depth(A, h1t, day), correct_depth(B, h2t, day)
            Z, meta = fit_dump(Ac, Bc)
            Rn = rows_of(day, Z, [(*decide(z["S"], z["sa"], z["sb"], None, 1.0, True), z["delta"], 0, 0) for z in Z],
                         relabel_test)
            Rf = rows_of(day, Z, frag_decisions(Z), relabel_test)
            save(day, f"norange{sfx}_dredge", Rn, meta, relabel_test)
            save(day, f"frag{sfx}_dredge", Rf, meta, relabel_test)
            print(f"[al-frag] {day} {'relabel' if relabel_test else 'resort'}{sfx}: original rules reproduce "
                  f"ours/{ref.name}: {ok} | accepted norange+DREDge {int(Rn.accepted.sum())}, frag+DREDge "
                  f"{int(Rf.accepted.sum())} / {len(Rf)} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    {"motion": lambda: motion(sys.argv[2:]), "run": lambda: run(sys.argv[2:])}[sys.argv[1]]()
