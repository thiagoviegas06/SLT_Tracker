"""Relabelled test on the extra datasets (2026-11-06): the WHOLE-recording Kilosort sort is cut at the same point as
the re-sort test (MEArec 300 s; extra-motion first manipulator event), and the units' spikes in part 2 are handed to
the trackers as a separate, unlinked session. Truth: the same whole-recording unit in both parts. Kilosort built each
unit from both parts, so this is an easy upper bound, as for AL032 (HalfSession_GT/relabel/).
Whole-recording sorts: MEArec ap7151 0064 iblsorter; extra-motion ks_p1 / ks_p2. All 6 extra-motion recordings are
included here (dataset1_p2 too, with the caveat that its sort barely covers the rest period).

Unit set (same for every method): Kilosort-good units with >= 240 spikes in EACH part (our tracker's minimum).
MEArec only: each unit is also checked against the simulator's spike trains (purity / completeness per part, as in
xd_gt.py); 'truth_clean' = purity >= 0.8 and completeness >= 0.5 in both parts with the same true neuron.

Steps
  units        -> relabel/units/<rec>.csv (cluster_id, n_part1, n_part2, truth columns for MEArec)       [local]
  stage <task> -> relabel/runs/<rec>/<part>/RawWaveforms (UnitMatch recipe, hs_extract_waveforms) + units.csv,
                  relabel/runs/<rec>/<part>/stage/snippets.npz (xd_stage.stage)                       [Slurm job]
  inputs       -> relabel/trackers/{units,um_input,dant_input}/ (as xd_inputs.py)                     [local]
usage: python xd_relabel.py units | stage <task> | inputs [rec ...]
"""
from __future__ import annotations

import csv
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, "/scratch/tjv235/lab_research/fall_2026/ICLR_push/SLT_Tracker/HalfSession_GT/code")
import xd_config as C  # noqa: E402
import xd_gt as X  # noqa: E402
import hs_ground_truth as G  # noqa: E402
import hs_extract_waveforms as HW  # noqa: E402

RL = C.ROOT / "relabel"
TRR = RL / "trackers"
MIN_PART = 240
S2V = 0.6 / 512 / 500           # V per count, NP1 gain 500 (the export's int16 scale)


def recs():
    return list(dict.fromkeys(t["rec"] for t in C.tasks()))


def full_sort(t):
    return Path(t["full_sort"]) if t["kind"] == "extra" else C.MEAREC_SORTS / t["stem"] / "iblsorter"


def run_dir(t):
    return RL / "runs" / t["rec"] / t["part"]


def part_spikes(t, units=None):
    """whole-recording sort spikes inside this part's window: (window-relative times, cluster ids)."""
    d = full_sort(t)
    st = np.load(d / "spike_times.npy").ravel().astype(np.int64); sc = np.load(d / "spike_clusters.npy").ravel()
    m = (st >= t["start"]) & (st < t["stop"])
    if units is not None:
        m &= np.isin(sc, units)
    return st[m] - t["start"], sc[m].astype(np.int64)


def units_step():
    (RL / "units").mkdir(parents=True, exist_ok=True)
    for rec in recs():
        T = X.pairs_of(rec)
        d = full_sort(T[0])
        lab = pd.read_csv(d / "cluster_KSLabel.tsv", sep="\t").set_index("cluster_id").KSLabel
        good = np.array(lab[lab == "good"].index)
        cnt = [pd.Series(part_spikes(t, good)[1]).value_counts().reindex(good, fill_value=0) for t in T]
        keep = good[(cnt[0].values >= MIN_PART) & (cnt[1].values >= MIN_PART)]
        U = pd.DataFrame(dict(cluster_id=keep, n_part1=cnt[0][keep].values, n_part2=cnt[1][keep].values))
        if T[0]["kind"] == "mearec":
            rst, rsc = X.truth(T[0])
            lag = int(pd.read_csv(C.ROOT / "gt" / "summary.csv").set_index(["rec", "key"]).lag_samples[(rec, "truth")])
            for j, t in enumerate(T):
                st, sc = part_spikes(t, keep)
                L = G.label_half(st + t["start"], sc, rst + lag, rsc, (t["start"], t["stop"]))
                U[f"true_unit{j + 1}"] = [L[u][0] for u in keep]
                U[f"purity{j + 1}"] = [round(L[u][1], 3) for u in keep]
                U[f"completeness{j + 1}"] = [round(L[u][2], 3) for u in keep]
            U["truth_clean"] = ((U.true_unit1 == U.true_unit2) & (U.true_unit1 >= 0) & (U.purity1 >= 0.8)
                                & (U.purity2 >= 0.8) & (U.completeness1 >= 0.5) & (U.completeness2 >= 0.5))
        U.to_csv(RL / "units" / f"{rec}.csv", index=False)
        extra = f", truth-clean {int(U.truth_clean.sum())}" if "truth_clean" in U else ""
        print(f"[units] {rec}: {len(good)} good, {len(U)} with >= {MIN_PART} spikes in each part{extra}", flush=True)


def raw_counts(t):
    """the part window as int16 counts (time x channels), as the sorter saw it."""
    if t["kind"] == "extra":
        return np.memmap(t["source"], np.int16, "r").reshape(-1, t["n_saved"])[t["start"]:t["stop"]]
    import h5py
    import xd_stage as S
    src = S.Source(t)
    out = np.empty((t["stop"] - t["start"], 384), np.int16)
    for a in range(0, len(out), 1_000_000):
        b = min(a + 1_000_000, len(out))
        out[a:b] = np.round(src.read(a, b) * 1e-6 / S2V).astype(np.int16)
    return out


def um_waveforms(data, st, sc, units, out):
    """hs_extract_waveforms._one's recipe, serially, on an in-memory / memmapped window."""
    wf = out / "RawWaveforms"; wf.mkdir(parents=True, exist_ok=True)
    rows = []
    for u in units:
        times = np.sort(st[sc == u])
        times = times[(times + HW.OFFS[0] >= 0) & (times + HW.OFFS[-1] < len(data))]
        if len(times) > HW.N_SAMPLE:
            times = times[np.linspace(0, len(times) - 1, HW.N_SAMPLE, dtype=int)]
        n = len(times)
        w = np.asarray(data[(times[:, None] + HW.OFFS[None, :]).ravel(), :HW.N_CH], np.float32).reshape(n, HW.SPIKE_WIDTH, HW.N_CH)
        w = gaussian_filter1d(w, 1, axis=1, radius=2)
        w -= w[:, :20, :].mean(axis=1, keepdims=True)
        k = n // 2
        avg = np.stack([np.median(w[:k], axis=0), np.median(w[k:], axis=0)], axis=-1).astype(np.float32)
        np.save(wf / f"Unit{u}_RawSpikes.npy", avg)
        m = avg.mean(-1); ptp = m.max(0) - m.min(0)
        rows.append(dict(cluster_id=int(u), n_spikes=int((sc == u).sum()), n_sampled=n, peak_channel=int(ptp.argmax()),
                         ptp_counts=round(float(ptp.max()), 2), ks_label="good"))
    U = pd.DataFrame(rows); U.to_csv(out / "units.csv", index=False)
    return U


def stage_step(i):
    import xd_stage as S
    t = C.task(i)
    out = run_dir(t)
    if (out / "stage" / "meta.json").exists():
        print(f"[relabel] {t['rec']} {t['part']}: already staged"); return
    t0 = time.time()
    keep = pd.read_csv(RL / "units" / f"{t['rec']}.csv").cluster_id.values
    st, sc = part_spikes(t, keep)
    U = um_waveforms(raw_counts(t), st, sc, keep, out)
    print(f"[relabel] {t['rec']} {t['part']}: UnitMatch waveforms for {len(U)} units ({time.time() - t0:.0f}s)", flush=True)
    S.stage(t, U, st, sc, out / "stage")


def inputs_step(only=None):
    for sub in ("units", "um_input", "dant_input"):
        (TRR / sub).mkdir(parents=True, exist_ok=True)
    for rec in (only or recs()):
        T = X.pairs_of(rec)
        dd = TRR / "dant_input" / rec
        (dd / "spike_times").mkdir(parents=True, exist_ok=True)
        chpos = np.load(C.run_dir(T[0]) / "sorter_output" / "channel_positions.npy").astype(np.float64)
        wave, sidx, rows, urows = [], [], [], []
        for hi, (h, t) in enumerate(zip(("h1", "h2"), T)):
            q = pd.read_csv(run_dir(t) / "units.csv").sort_values("cluster_id")
            kd = TRR / "um_input" / f"{rec}{h}" / "ks"
            (kd / "RawWaveforms").mkdir(parents=True, exist_ok=True)
            np.save(kd / "channel_positions.npy", chpos)
            with open(kd / "cluster_group.tsv", "w") as f:
                f.write("cluster_id\tgroup\n")
                for u in q.cluster_id:
                    f.write(f"{u}\tgood\n")
            st, sc = part_spikes(t, q.cluster_id.values)
            for u, n, pk in q[["cluster_id", "n_spikes", "peak_channel"]].values:
                src = run_dir(t) / "RawWaveforms" / f"Unit{u}_RawSpikes.npy"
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
        pd.DataFrame(urows).to_csv(TRR / "units" / f"{rec}.csv", index=False)
        print(f"[in] {rec}: h1 {sidx.count(1)} / h2 {sidx.count(2)} units", flush=True)


if __name__ == "__main__":
    step = sys.argv[1]
    if step == "units":
        units_step()
    elif step == "stage":
        stage_step(int(sys.argv[2]))
    elif step == "inputs":
        inputs_step(sys.argv[2:])
    else:
        raise SystemExit(__doc__)
