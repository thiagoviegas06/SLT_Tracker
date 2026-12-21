"""Relabelled test, step 1: quarter-split UnitMatch-style waveforms of the ORIGINAL AL032 units, per half.

Decompresses the full recording into relabel/work, runs hs_extract_waveforms' 'orig' mode (original units cut at
the midpoint; CV 0 / CV 1 = first / second quarter inside each half), then deletes the .bin.
Outputs: relabel/runs/<session>/orig_h1, orig_h2 (RawWaveforms/, units.csv).
usage: python rl_prepare.py 2019-11-22 2020-01-07
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import hs_config as C  # noqa: E402

C.RUNS = C.ROOT / "relabel" / "runs"
C.WORK = C.ROOT / "relabel" / "work"
import hs_make_bin as M  # noqa: E402
import hs_extract_waveforms as E  # noqa: E402

M.C = E.C = C


def main(days):
    for day in days:
        i = 24 + C.AL032_DAYS.index(day)
        s, part = C.task(i)
        done = all((C.run_dir(s, f"orig_{h}") / "_WAVEFORMS_SUCCESS").exists() for h in ("h1", "h2"))
        if done:
            print(f"[rl] {s} already prepared"); continue
        M.main(i)
        # only the 'orig' extraction (no iblsorter output exists in this test)
        import numpy as np
        ok = C.raw_paths(s)["orig_ks"]
        ost = np.load(ok / "spike_times.npy").ravel().astype(np.int64)
        osc = np.load(ok / "spike_clusters.npy").ravel()
        lab = E.read_labels(ok / "cluster_group.tsv")
        n = C.n_samples(s)
        for h in ("h1", "h2"):
            a, b = C.window(s, h)
            m = (ost >= a) & (ost < b)
            E.extract(C.bin_path(s, part), n, ost[m], osc[m], lab, C.run_dir(s, f"orig_{h}"), workers=2)
            C.write_manifest(s, f"orig_{h}", window={"start_sample": a, "stop_sample": b})
        shutil.rmtree(C.work_dir(s, part))
        print(f"[rl] {s} done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
