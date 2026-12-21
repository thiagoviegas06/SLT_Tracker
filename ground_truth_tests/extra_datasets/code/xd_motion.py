"""DREDge motion for the extra datasets, from our own per-spike localization (no unit labels used).

Spikes = every staged snippet of both parts (the tracker's input: <= 1000 per unit, 10-channel neighbourhood), per test
(re-sort: runs/<rec>/<part>/stage; relabelled: relabel/runs/<rec>/<part>/stage), so each test only sees its own data.
Per spike: depth = ptp^2-weighted centre of its 10 channels (the same weighting as our unit centroid), amplitude = max ptp,
time = absolute recording time (part start + snippet time). spikeinterface dredge_ap (as new_localization/f27_dredge.py),
rigid and nonrigid, BIN_S bins, every pair of bins compared. Sign convention (spikeinterface): corrected y = y - disp.
Check against the known motion:
  MEArec      : the simulator's drift (drift_list/0/drift_vector_um, rigid triangle 0 -> -25 um at 300 s -> 0)
  extra-motion: the manipulator log (manip.positions.npy at manip.timestamps_<probe>.npy: 0 <-> 50 um steps)
  both        : correlation and RMS after removing the mean (DREDge's zero is arbitrary); best sign reported.
usage: python xd_motion.py estimate [rec ...] | check   -> motion/<test>/<rec>_<rigid|nonrigid>.npz, motion/check.csv
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import xd_config as C  # noqa: E402
import xd_gt as X  # noqa: E402

OUT = C.ROOT / "motion"
BIN_S, MAX_DISP, WIN_STEP, WIN_SCALE = 2.0, 100.0, 400.0, 450.0
TESTS = ("resort", "relabel")


def stage_dir(t, test):
    if test == "relabel":
        import xd_relabel as XR
        return XR.run_dir(t) / "stage"
    return C.run_dir(t) / "stage"


def spike_positions(z):
    """per snippet: (depth um, x um, amplitude) from its 10-channel neighbourhood, ptp^2 weights."""
    W, pk, lk, loc = z["waveforms"], z["peak_channel"], z["channel_lookup"], z["channel_locations"]
    out = np.empty((len(W), 3))
    for s in range(0, len(W), 50000):
        w = W[s:s + 50000]
        p = np.ptp(w, axis=2).astype(np.float64)                  # (n, 10)
        q = p ** 2; nb = lk[pk[s:s + 50000]]
        out[s:s + 50000, 0] = (q * loc[nb, 1]).sum(1) / q.sum(1)
        out[s:s + 50000, 1] = (q * loc[nb, 0]).sum(1) / q.sum(1)
        out[s:s + 50000, 2] = p.max(1)
    return out


def load_spikes(rec, test):
    T, Y, A = [], [], []
    for t in X.pairs_of(rec):
        z = np.load(stage_dir(t, test) / "snippets.npz")
        P = spike_positions(z)
        T.append(t["start"] / t["fs"] + z["spike_times30"] / 30000.0); Y.append(P[:, 0]); A.append(P[:, 2])
    T, Y, A = (np.concatenate(v) for v in (T, Y, A))
    o = np.argsort(T, kind="stable")
    return T[o], Y[o], A[o], np.load(stage_dir(X.pairs_of(rec)[0], test) / "snippets.npz")["channel_locations"]


def estimate(recs):
    from spikeinterface.core import generate
    from spikeinterface.sortingcomponents.motion.dredge import dredge_ap
    import probeinterface
    import xd_inputs as I
    recs = recs or I.recs() + ["dataset1_p2"]
    for test in TESTS:
        (OUT / test).mkdir(parents=True, exist_ok=True)
        for rec in recs:
            t0 = time.time()
            if (OUT / test / f"{rec}_nonrigid.npz").exists():
                continue
            try:
                T, Y, A, loc = load_spikes(rec, test)
            except FileNotFoundError as e:
                print(f"[motion] {test} {rec}: skipped (no snippets: {e.filename})", flush=True); continue
            fs = 30000.0
            r = generate.generate_recording(num_channels=len(loc), sampling_frequency=fs, durations=[float(T.max()) + 1.0])
            probe = probeinterface.Probe(ndim=2)
            probe.set_contacts(positions=loc, shapes="square", shape_params={"width": 12})
            probe.set_device_channel_indices(np.arange(len(loc)))
            r = r.set_probe(probe)
            peaks = np.zeros(len(T), dtype=[("sample_index", "int64"), ("channel_index", "int64"),
                                            ("amplitude", "float64"), ("segment_index", "int64")])
            peaks["sample_index"] = np.round(T * fs).astype(np.int64); peaks["amplitude"] = -A
            locs = np.zeros(len(T), dtype=[("x", "float64"), ("y", "float64")]); locs["y"] = Y
            for rigid in (True, False):
                kw = dict(rigid=rigid, bin_s=BIN_S, bin_um=1.0, max_disp_um=MAX_DISP, time_horizon_s=None,
                          progress_bar=False, extra_outputs=False)
                if not rigid:
                    kw.update(win_step_um=WIN_STEP, win_scale_um=WIN_SCALE)
                m = dredge_ap(r, peaks, locs, **kw)
                disp = m.displacement[0] if isinstance(m.displacement, (list, tuple)) else m.displacement
                tb = m.temporal_bins_s[0] if isinstance(m.temporal_bins_s, (list, tuple)) else m.temporal_bins_s
                tag = "rigid" if rigid else "nonrigid"
                np.savez(OUT / test / f"{rec}_{tag}.npz", displacement=np.asarray(disp, float), t=np.asarray(tb, float),
                         spatial_bins_um=np.asarray(m.spatial_bins_um, float), n_spikes=len(T))
            print(f"[motion] {test} {rec}: {len(T):,} spikes ({time.time() - t0:.0f}s)", flush=True)


def disp_fn(test, rec, tag):
    """f(times_s, depth_um) -> displacement (um), linear in time and depth; corrected y = y - f."""
    z = np.load(OUT / test / f"{rec}_{tag}.npz")
    D, t, yb = z["displacement"], z["t"], z["spatial_bins_um"]
    D = D.reshape(len(t), -1)
    if D.shape[1] == 1:
        return lambda ts, y: np.interp(ts, t, D[:, 0])
    def f(ts, y):
        ts, y = np.broadcast_arrays(np.asarray(ts, float), np.asarray(y, float))
        out = np.empty(ts.shape)
        Dt = np.stack([np.interp(ts.ravel(), t, D[:, j]) for j in range(D.shape[1])], 1)
        for i, (row, yy) in enumerate(zip(Dt, y.ravel())):
            out.flat[i] = np.interp(yy, yb, row)
        return out
    return f


def truth(rec):
    """(times_s, known motion um) or None."""
    t1 = X.pairs_of(rec)[0]
    if t1["kind"] == "mearec":
        import h5py
        with h5py.File(t1["source"], "r") as f:
            if "drift_list" not in f:
                return None
            g = f["drift_list/0"]
            return g["drift_times"][:], g["drift_vector_um"][:]
    d = C.EXTRA / rec; probe = rec.split("_")[1]
    ts = np.load(d / f"manip.timestamps_{probe}.npy").ravel(); pos = np.load(d / "manip.positions.npy").ravel()
    tt = np.arange(0, (t1["stop"] + 1e9) / t1["fs"], 0.5)[:20000]
    return tt, pos[np.clip(np.searchsorted(ts, tt, side="right") - 1, 0, len(pos) - 1)]


def check():
    rows = []
    for test in TESTS:
        for f in sorted((OUT / test).glob("*_rigid.npz")):
            rec = f.name[:-len("_rigid.npz")]
            z = np.load(f); t, d = z["t"], z["displacement"].ravel()
            row = dict(test=test, rec=rec, n_spikes=int(z["n_spikes"]), dredge_range_um=float(np.ptp(d)))
            tr = truth(rec)
            if tr is not None and np.ptp(tr[1]) > 0:
                k = (t >= tr[0][0]) & (t <= tr[0][-1])
                g = np.interp(t[k], tr[0], tr[1]); e = d[k]
                c = np.corrcoef(g, e)[0, 1]; sgn = np.sign(c)
                rows_ = (sgn * e - (sgn * e).mean()) - (g - g.mean())
                row.update(true_range_um=float(np.ptp(g)), corr=round(float(c), 3), sign=int(sgn),
                           rms_err_um=round(float(np.sqrt(np.mean(rows_ ** 2))), 2))
                # the part-to-part step the tracker cares about: median over each part's bins
                p = X.pairs_of(rec); cut = p[1]["start"] / p[1]["fs"]
                row.update(step_true=round(float(np.median(g[t[k] >= cut]) - np.median(g[t[k] < cut])), 1),
                           step_dredge=round(float(sgn * (np.median(e[t[k] >= cut]) - np.median(e[t[k] < cut]))), 1))
            rows.append(row)
    D = pd.DataFrame(rows); D.to_csv(OUT / "check.csv", index=False)
    pd.set_option("display.width", 200); print(D.to_string())


if __name__ == "__main__":
    {"estimate": lambda: estimate(sys.argv[2:]), "check": check}[sys.argv[1]]()
