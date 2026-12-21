"""Tracker inputs for the extra datasets: per recording, its two independently sorted parts as two unrelated sessions
(part 1 = MEArec h1 / extra-motion rest -> 'h1', part 2 = MEArec h2 / extra-motion move -> 'h2').
Unit set = units passing the sort-only filter (runs/<rec>/<part>/qc.csv, xd_gt.py), the same for every method.
Writes under trackers/:
  units/<rec>.csv              half, part, cluster_id, n_spikes, peak_channel
  um_input/<rec>h1|h2/ks/      channel_positions.npy (the part sort's), cluster_group.tsv (unit set 'good'),
                               RawWaveforms/ symlinks
  dant_input/<rec>/            waveform_all (uV, n x 384 x 82), session_index 1/2, channel_locations,
                               channel_shanks (all 0: single-shank NP1), spike_times/Unit<k>.npy (ms), units.csv
usage: python xd_inputs.py
"""
from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import xd_config as C  # noqa: E402
import xd_gt as X  # noqa: E402

TR = C.ROOT / "trackers"
SKIP = {"dataset1_p2"}          # its whole-recording sort misses most of the rest period: no usable answer key


def recs():
    return [r for r in dict.fromkeys(t["rec"] for t in C.tasks()) if r not in SKIP]


def main():
    for sub in ("units", "um_input", "dant_input"):
        (TR / sub).mkdir(parents=True, exist_ok=True)
    for rec in recs():
        T = X.pairs_of(rec)
        dd = TR / "dant_input" / rec
        (dd / "spike_times").mkdir(parents=True, exist_ok=True)
        wave, sidx, rows, urows = [], [], [], []
        chpos = None
        for hi, (h, t) in enumerate(zip(("h1", "h2"), T)):
            rd = C.run_dir(t); so = rd / "sorter_output"
            q = pd.read_csv(rd / "qc.csv"); q = q[q["pass"]].sort_values("cluster_id")
            cp = np.load(so / "channel_positions.npy").astype(np.float64)
            assert chpos is None or np.array_equal(cp, chpos)
            chpos = cp
            kd = TR / "um_input" / f"{rec}{h}" / "ks"
            (kd / "RawWaveforms").mkdir(parents=True, exist_ok=True)
            np.save(kd / "channel_positions.npy", chpos)
            with open(kd / "cluster_group.tsv", "w") as f:
                f.write("cluster_id\tgroup\n")
                for u in q.cluster_id:
                    f.write(f"{u}\tgood\n")
            st = np.load(so / "spike_times.npy").ravel().astype(np.int64)
            sc = np.load(so / "spike_clusters.npy").ravel().astype(np.int64)
            for u, n, pk in q[["cluster_id", "n_spikes", "peak_channel"]].values:
                src = rd / "RawWaveforms" / f"Unit{u}_RawSpikes.npy"
                dst = kd / "RawWaveforms" / f"Unit{u}_RawSpikes.npy"
                if not dst.exists():
                    os.symlink(src, dst)
                wave.append(np.load(src).mean(-1).T * X.UV)
                sidx.append(hi + 1)
                k = len(rows)
                np.save(dd / "spike_times" / f"Unit{k}.npy", np.sort(st[sc == u]).astype(np.float64) / t["fs"] * 1000)
                rows.append(dict(dant_index=k, half=h, cluster_id=int(u)))
                urows.append(dict(half=h, part=t["part"], cluster_id=int(u), n_spikes=int(n), peak_channel=int(pk)))
        np.save(dd / "waveform_all.npy", np.stack(wave).astype(np.float64))
        np.save(dd / "session_index.npy", np.array(sidx, np.int64))
        np.save(dd / "channel_locations.npy", chpos)
        np.save(dd / "channel_shanks.npy", np.zeros(len(chpos), np.int64))
        with open(dd / "units.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        pd.DataFrame(urows).to_csv(TR / "units" / f"{rec}.csv", index=False)
        print(f"[in] {rec}: h1 {sidx.count(1)} / h2 {sidx.count(2)} units", flush=True)


if __name__ == "__main__":
    main()
