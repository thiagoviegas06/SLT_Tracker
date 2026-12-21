"""UnitMatch-style waveforms (82 samples x 384 ch x 2 CV halves = first / second half of the unit's spikes in time)
for every cluster with >= 50 spikes of one task's sort, from the window .bin. Same recipe as
HalfSession_GT/code/hs_extract_waveforms.py; channel count taken from the task (384 MEArec, 385 Neuropixels).
usage: python xd_extract_waveforms.py <task>
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, "/scratch/tjv235/lab_research/fall_2026/ICLR_push/SLT_Tracker/HalfSession_GT/code")
import xd_config as C  # noqa: E402
import hs_extract_waveforms as W  # noqa: E402


def main(i: int) -> None:
    t = C.task(i)
    n = t["stop"] - t["start"]
    b = C.bin_path(t)
    assert b.stat().st_size == n * t["n_saved"] * 2, b
    nsv = t["n_saved"]
    W._init = lambda bin_path, n_samples: W._G.__setitem__(           # channel count per dataset
        "data", np.memmap(bin_path, dtype=np.int16, mode="r", shape=(n_samples, nsv)))
    so = C.run_dir(t) / "sorter_output"
    st = np.load(so / "spike_times.npy").ravel().astype(np.int64)
    sc = np.load(so / "spike_clusters.npy").ravel()
    W.extract(b, n, st, sc, W.read_labels(so / "cluster_KSLabel.tsv"), C.run_dir(t),
              int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))


if __name__ == "__main__":
    main(int(sys.argv[1]))
