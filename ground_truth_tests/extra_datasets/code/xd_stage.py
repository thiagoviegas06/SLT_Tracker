"""Per-spike snippets for our tracker on one extra-dataset part, in the format of the AL032 frozen staging
(kilosort/ks_localization/code/stage_ksfrozen_waveforms.py): (n, 10, 90) float32, 90 samples at 30 kHz with the spike
at index 45, on the 10 channels nearest the unit's peak channel (ks_neighborhood.build_neighborhood, 'distance').
Preprocessing as there: Butterworth bandpass 300-6000 Hz, order 5, forward-backward (sosfiltfilt), then global median
common reference. MEArec (32 kHz) is first resampled to 30 kHz (resample_poly 15/16) so the SLT codebook encoder sees
the sampling rate it was trained on; spike times are mapped by t * 30/32.
Spikes: the units every method gets (trackers/units/<rec>.csv), at most CAP per unit, drawn uniformly in time
(seed 0). The tracker's firing-rate clue is taken from the full spike train, not from this sample.
Raw data is read straight from the source (MEArec .h5 with the export channel permutation; extra-motion raw .bin),
so the deleted window .bins are not needed.
Used for both tests: main() = re-sort units; stage() is also called by xd_relabel.py for the relabelled units.
Output: runs/<rec>/<part>/stage/snippets.npz (waveforms, spike_times30, cluster_id, peak_channel, channel_lookup,
        channel_locations), meta.json
usage: python xd_stage.py <task>
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, resample_poly, sosfiltfilt

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, "/scratch/tjv235/lab_research/fall_2026/ICLR_push/kilosort/ks_localization/code")
import xd_config as C  # noqa: E402
import xd_make_bin as MB  # noqa: E402
from ks_neighborhood import build_neighborhood  # noqa: E402

CAP, NB, NA, FS = 1000, 45, 45, 30000
BLOCK, MARGIN = 3 * FS, 600            # output samples per block, filter margin (20 ms)
SOS = butter(5, [300.0, 6000.0], btype="bandpass", fs=FS, output="sos")


class Source:
    """raw traces (time x 384 channels, float64) of the part window, at the source rate."""

    def __init__(self, t):
        self.t = t
        if t["kind"] == "mearec":
            import h5py
            self.h = h5py.File(t["source"], "r")
            hd = self._geom()
            self.perm = MB.find_perm(np.asarray(self.h["channel_positions"], float), hd[0], hd[1])
            assert self.perm is not None
            self.d = self.h["recordings"]
        else:
            self.d = np.memmap(t["source"], np.int16, "r").reshape(-1, t["n_saved"])
        self.n = t["stop"] - t["start"]

    def _geom(self):
        import spikeglx
        p = C.WORK / "_geom.meta"; p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("".join(f"{k}={v}\n" for k, v in MB.mearec_meta(10).items()))
        hd = spikeglx.geometry_from_meta(spikeglx.read_meta_data(p))
        return hd["x"].astype(float), hd["y"].astype(float)

    def read(self, a, b):           # source samples, window-relative, clipped
        a, b = max(a, 0), min(b, self.n)
        x = self.d[self.t["start"] + a:self.t["start"] + b]
        x = np.asarray(x[:, self.perm] if self.t["kind"] == "mearec" else x[:, :384], np.float64)
        return x


def traces(src, a, b):
    """preprocessed 30 kHz traces for output samples [a - MARGIN, b + MARGIN) (zero-padded at the edges)."""
    lo, hi = a - MARGIN, b + MARGIN
    if src.t["kind"] == "mearec":
        sa, sb = int(np.floor(lo * 16 / 15)) - 64, int(np.ceil(hi * 16 / 15)) + 64
        x = src.read(sa, sb); s0 = max(sa, 0)
        y = resample_poly(x, 15, 16, axis=0)          # output sample k <-> source s0 + k * 16/15
        o0 = int(round(s0 * 15 / 16))
    else:
        y = src.read(lo, hi); o0 = max(lo, 0)
    y = sosfiltfilt(SOS, y, axis=0)
    y -= np.median(y, axis=1, keepdims=True)
    out = np.zeros((hi - lo, 384), np.float32)
    i0 = max(o0, lo); i1 = min(o0 + len(y), hi)
    out[i0 - lo:i1 - lo] = y[i0 - o0:i1 - o0]
    return out


def stage(t, units, st, sc, out, src=None):
    """snippets for the spikes (st, window-relative at the source rate; sc cluster ids) of units (cluster_id,
    peak_channel) -> out/snippets.npz, out/meta.json."""
    rec, part = t["rec"], t["part"]
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rng = np.random.default_rng(0)
    T, CL, PK = [], [], []
    for u, pk in units[["cluster_id", "peak_channel"]].values:
        s = np.sort(st[sc == u])
        if len(s) > CAP:
            s = np.sort(rng.choice(s, CAP, replace=False))
        T.append(s); CL.append(np.full(len(s), u)); PK.append(np.full(len(s), pk))
    T, CL, PK = (np.concatenate(v) for v in (T, CL, PK))
    if t["kind"] == "mearec":
        T = np.round(T * FS / t["fs"]).astype(np.int64)
    o = np.argsort(T, kind="stable"); T, CL, PK = T[o], CL[o], PK[o]
    chpos = np.load(C.run_dir(t) / "sorter_output" / "channel_positions.npy").astype(np.float64)
    lookup, _ = build_neighborhood(chpos, "distance")
    src = src or Source(t)
    n_out = int(round(src.n * FS / t["fs"]))
    W = np.zeros((len(T), 10, NB + NA), np.float32)
    for a in range(0, n_out, BLOCK):
        b = min(a + BLOCK, n_out)
        k = np.flatnonzero((T >= a) & (T < b))
        if not len(k):
            continue
        y = traces(src, a, b)
        for j in k:
            s = T[j] - a + MARGIN
            W[j] = y[s - NB:s + NA, lookup[PK[j]]].T
        if (a // BLOCK) % 50 == 0:
            print(f"[stage] {rec} {part}: {b / n_out:.0%} ({time.time() - t0:.0f}s)", flush=True)
    np.savez(out / "snippets.npz", waveforms=W, spike_times30=T, cluster_id=CL, peak_channel=PK,
             channel_lookup=lookup.astype(np.int32), channel_locations=chpos)
    (out / "meta.json").write_text(json.dumps(dict(rec=rec, part=part, n_spikes=int(len(T)), n_units=len(units),
                                                   cap=CAP, fs_out=FS, fs_source=t["fs"], seconds=round(time.time() - t0)),
                                              indent=1))
    print(f"[stage] {rec} {part}: {len(T):,} snippets of {len(units)} units -> {out} ({time.time() - t0:.0f}s)", flush=True)


def main(i):
    """re-sort test: the part sort's units every method gets."""
    t = C.task(i)
    U = pd.read_csv(C.ROOT / "trackers" / "units" / f"{t['rec']}.csv")
    U = U[U.part == t["part"]]
    so = C.run_dir(t) / "sorter_output"
    st = np.load(so / "spike_times.npy").ravel().astype(np.int64)
    sc = np.load(so / "spike_clusters.npy").ravel().astype(np.int64)
    stage(t, U, st, sc, C.run_dir(t) / "stage")


if __name__ == "__main__":
    main(int(sys.argv[1]))
