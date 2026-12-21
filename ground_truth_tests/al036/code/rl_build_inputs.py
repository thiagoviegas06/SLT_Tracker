"""Relabelled test, step 2: tracker inputs in which the two halves of one day look like two unrelated sessions.

Units: the ORIGINAL Kilosort 'good' units (cluster_group.tsv) with >= 50 spikes in that half (so they have a
waveform). The h2 units are relabelled: id -> id + RELABEL (100000), so nothing links h1 and h2 except the data.
Spike times are made relative to each half's start.

UnitMatch : relabel/um_input/AL032_<day>h1/ks, AL032_<day>h2/ks  (channel_positions.npy, cluster_group.tsv,
            RawWaveforms/ symlinks to the quarter-split waveforms)
pyDANT    : relabel/dant_input/<day>/ (waveform_all.npy uV (n,384,82), session_index 1/2, channel_locations,
            channel_shanks, spike_times/Unit<k>.npy ms, units.csv)
usage: python rl_build_inputs.py 2019-11-22 2020-01-07
"""
from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import hs_config as C  # noqa: E402

RL = C.ROOT / "relabel"
C.RUNS = RL / "runs"
RELABEL = 100000
UV_PER_BIT = 0.5 / 8192 / 80 * 1e6
FS = 30000.0


def half_units(s, h):
    rows = list(csv.DictReader(open(C.run_dir(s, f"orig_{h}") / "units.csv")))
    return [int(r["cluster_id"]) for r in rows if r["ks_label"] == "good"]


def main(days):
    for day in days:
        s = f"{C.ANIMAL}_{day}"
        ok = C.raw_paths(s)["orig_ks"]
        chpos = np.load(ok / "channel_positions.npy").astype(np.float64)
        st = np.load(ok / "spike_times.npy").ravel().astype(np.int64)
        sc = np.load(ok / "spike_clusters.npy").ravel().astype(np.int64)
        dd = RL / "dant_input" / day
        (dd / "spike_times").mkdir(parents=True, exist_ok=True)
        wave, sidx, rows, k = [], [], [], 0
        for hi, h in enumerate(("h1", "h2")):
            a, b = C.window(s, h)
            units = half_units(s, h)
            off = 0 if h == "h1" else RELABEL
            kd = RL / "um_input" / f"{C.ANIMAL}_{day}{h}" / "ks"
            (kd / "RawWaveforms").mkdir(parents=True, exist_ok=True)
            np.save(kd / "channel_positions.npy", chpos)
            with open(kd / "cluster_group.tsv", "w") as f:
                f.write("cluster_id\tgroup\n")
                for u in units:
                    f.write(f"{u + off}\tgood\n")
            m = (st >= a) & (st < b)
            sth, sch = st[m] - a, sc[m]
            for u in units:
                src = C.run_dir(s, f"orig_{h}") / "RawWaveforms" / f"Unit{u}_RawSpikes.npy"
                dst = kd / "RawWaveforms" / f"Unit{u + off}_RawSpikes.npy"
                if not dst.exists():
                    os.symlink(src, dst)
                w = np.load(src)
                wave.append(w.mean(-1).T * UV_PER_BIT)
                sidx.append(hi + 1)
                np.save(dd / "spike_times" / f"Unit{k}.npy", np.sort(sth[sch == u]).astype(np.float64) / FS * 1000)
                rows.append(dict(dant_index=k, half=h, orig_cluster=u, relabel_id=u + off))
                k += 1
            print(f"[rl] {s} {h}: {len(units)} good units")
        np.save(dd / "waveform_all.npy", np.stack(wave).astype(np.float64))
        np.save(dd / "session_index.npy", np.array(sidx, np.int64))
        np.save(dd / "channel_locations.npy", chpos)
        np.save(dd / "channel_shanks.npy", np.round(chpos[:, 0] / 200.0).astype(np.int64))
        with open(dd / "units.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
        print(f"[rl] {s}: pyDANT input {k} units -> {dd}")


if __name__ == "__main__":
    main(sys.argv[1:])
