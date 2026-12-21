"""UnitMatch-style average waveforms with two CV halves, from the decompressed window .bin.

Same recipe as UnitMatchPy extract_raw_data.extract_a_unit (KS2.5 variant): up to 1000 spikes per unit taken
evenly (linspace) over the unit's time-sorted spikes, 82 samples x 384 channels (raw int16 counts), gaussian
smoothing over time (sigma 1, radius 2), baseline = mean of the first 20 samples, median of the first
floor(n/2) sampled spikes (CV 0) and of the rest (CV 1). Because the spikes are time-sorted, inside a half
recording CV 0 / CV 1 are its first and second quarter.

Writes <out>/RawWaveforms/Unit<cid>_RawSpikes.npy (82, 384, 2) float32 and <out>/units.csv.

Modes
  sorted  : clusters of runs/<s>/<part>/sorter_output (every cluster with >= MIN_SPK spikes)
  orig    : (only with the 'full' bin) the ORIGINAL AL036 Kilosort units cut at the midpoint ->
            runs/<s>/orig_h1 and runs/<s>/orig_h2 (the "relabelled" matching-only test)

usage: python hs_extract_waveforms.py <array index>
"""
from __future__ import annotations

import csv
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(Path(__file__).parent))
import hs_config as C  # noqa: E402

N_SAMPLE = 1000
MIN_SPK = 50
SPIKE_WIDTH = 82
HALF_WIDTH = 41
N_CH = 384
OFFS = np.arange(-HALF_WIDTH - 1, HALF_WIDTH - 1)  # UnitMatchPy: idx-half_width-1 : idx+half_width-1

_G = {}


def _init(bin_path: str, n_samples: int):
    _G["data"] = np.memmap(bin_path, dtype=np.int16, mode="r", shape=(n_samples, 385))


def _one(args):
    cid, times, out_npy = args
    data = _G["data"]
    n_tot = data.shape[0]
    times = np.sort(times)
    times = times[(times + OFFS[0] >= 0) & (times + OFFS[-1] < n_tot)]
    if len(times) > N_SAMPLE:
        times = times[np.linspace(0, len(times) - 1, N_SAMPLE, dtype=int)]
    n = len(times)
    w = np.asarray(data[(times[:, None] + OFFS[None, :]).ravel(), :N_CH], dtype=np.float32)
    w = w.reshape(n, SPIKE_WIDTH, N_CH)
    w = gaussian_filter1d(w, 1, axis=1, radius=2)
    w -= w[:, :20, :].mean(axis=1, keepdims=True)
    k = n // 2
    avg = np.stack([np.median(w[:k], axis=0), np.median(w[k:], axis=0)], axis=-1).astype(np.float32)
    np.save(out_npy, avg)
    m = avg.mean(-1)
    ptp = m.max(0) - m.min(0)
    return cid, n, int(np.argmax(ptp)), float(ptp.max())


def extract(bin_path: Path, n_samples: int, spike_times: np.ndarray, spike_clusters: np.ndarray,
            labels: dict, out_dir: Path, workers: int) -> None:
    wf_dir = out_dir / "RawWaveforms"
    if (out_dir / "_WAVEFORMS_SUCCESS").exists():
        print(f"[wf] already done: {out_dir}")
        return
    wf_dir.mkdir(parents=True, exist_ok=True)
    order = np.argsort(spike_clusters, kind="stable")
    sc, st = spike_clusters[order], spike_times[order]
    cids, starts, counts = np.unique(sc, return_index=True, return_counts=True)
    jobs, nspk = [], {}
    for cid, a, c in zip(cids, starts, counts):
        nspk[int(cid)] = int(c)
        if c >= MIN_SPK:
            jobs.append((int(cid), st[a:a + c].astype(np.int64), str(wf_dir / f"Unit{int(cid)}_RawSpikes.npy")))
    t = time.time()
    with Pool(workers, initializer=_init, initargs=(str(bin_path), n_samples)) as pool:
        res = pool.map(_one, jobs, chunksize=4)
    with open(out_dir / "units.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["cluster_id", "n_spikes", "n_sampled", "peak_channel", "ptp_counts", "ks_label"])
        for cid, n, pk, ptp in res:
            wr.writerow([cid, nspk[cid], n, pk, f"{ptp:.2f}", labels.get(cid, "")])
    (out_dir / "_WAVEFORMS_SUCCESS").write_text("ok\n")
    print(f"[wf] {len(res)} units (of {len(cids)} clusters, >= {MIN_SPK} spikes) -> {wf_dir} "
          f"in {time.time() - t:.0f}s")


def read_labels(tsv: Path) -> dict:
    out = {}
    if tsv.exists():
        for row in csv.reader(open(tsv), delimiter="\t"):
            if row and row[0].isdigit():
                out[int(row[0])] = row[1]
    return out


def main(i: int) -> None:
    session, part = C.task(i)
    workers = int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))
    bin_path = C.bin_path(session, part)
    start, stop = C.window(session, part)
    n = stop - start
    assert bin_path.stat().st_size == n * 385 * 2, bin_path

    so = C.run_dir(session, part) / "sorter_output"
    st = np.load(so / "spike_times.npy").ravel().astype(np.int64)
    scl = np.load(so / "spike_clusters.npy").ravel()
    extract(bin_path, n, st, scl, read_labels(so / "cluster_KSLabel.tsv"), C.run_dir(session, part), workers)

    if part == "full":   # relabelled test: original units, cut at the midpoint
        ok = C.raw_paths(session)["orig_ks"]
        ost = np.load(ok / "spike_times.npy").ravel().astype(np.int64)
        osc = np.load(ok / "spike_clusters.npy").ravel()
        lab = read_labels(ok / "cluster_group.tsv")
        for h in ("h1", "h2"):
            a, b = C.window(session, h)
            m = (ost >= a) & (ost < b)
            extract(bin_path, n, ost[m], osc[m], lab, C.run_dir(session, f"orig_{h}"), workers)
            C.write_manifest(session, f"orig_{h}", window={"start_sample": a, "stop_sample": b},
                             note="original AL036 Kilosort units, spike times in ORIGINAL samples")


if __name__ == "__main__":
    main(int(sys.argv[1]))
