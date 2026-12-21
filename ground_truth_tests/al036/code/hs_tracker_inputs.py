"""Inputs for the 5-method run on the re-sorted halves (11 days, Mar 19 dropped). Each day's h1 / h2 are two
unrelated sessions; nothing links them except the data.

Unit set (same for all 5 methods, no ground truth used):
  QC pass (hs_unit_qc.py) AND >= 240 staged frozen spikes mapped (our tracker's minimum) AND >= 100 spikes with an
  SLT fit (hs_map_spikes.py). The SLT fits exist only for spikes of the original sort's good units.

Writes under trackers/:
  um_input/AL032_<day>h1|h2/ks/   channel_positions.npy (original probe geometry, raw channel order = waveform
                                  channel axis), cluster_group.tsv (unit set 'good'), RawWaveforms/ symlinks
                                  (CV 0 / 1 = first / second quarter of the half)
  dant_input/<day>/               waveform_all (uV, n x 384 x 82), session_index 1/2, channel_locations,
                                  channel_shanks, spike_times/Unit<k>.npy (ms from the half's start), units.csv,
                                  SLT_similarity_matrix_wgtsqrt_fisherz.npy (pyDANT order)
  slt/<day>.npz                   UnitMatch SLT: weighted_sqrt_cosine_embedding_cv (n, 2, 16) in UM unit order
                                  (h1 units ascending, then h2), session_id, original_ids
  units/<day>.csv                 the unit set (half, cluster_id, n_spikes, n_staged, n_slt)
SLT features: network nnv4_scale_s1to12_502030_search_s1 (the UnitMatch + SLT run on the chain-raster page), per-spike
source atoms + weights -> weighted atom histogram per unit; CV halves = first / second half of the unit's SLT
spikes in time. pyDANT matrix = export_dominant_matrices.fisher_matrix (deployed recipe).
usage: python hs_tracker_inputs.py [days...]
"""
from __future__ import annotations

import csv
import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import hs_config as C  # noqa: E402

ROOT = "/scratch/tjv235/lab_research/fall_2026/ICLR_push"
sys.path.insert(0, f"{ROOT}/al032_NN/code")
from export_dominant_matrices import fisher_matrix  # noqa: E402

NET = "nnv4_scale_s1to12_502030_search_s1"   # AL032's network applied cross-animal (AL036 never seen)
PARTS = f"{ROOT}/al036_NN/runs/ksfrozen_al036_15sess_bandpass_cmr_good_shankall/parts_{NET}"
TR = C.ROOT / "trackers"
DAYS = [d for d in C.DAYS if d not in C.EXCLUDE_RESORT]
UV_PER_BIT = 0.5 / 8192 / 80 * 1e6
M = 16
MIN_STAGED, MIN_SLT = 240, 100


def unit_set(s):
    c = pd.read_csv(C.RUNS / "spike_map" / f"{s}_coverage.csv")
    c = c[(c.n_staged >= MIN_STAGED) & (c.n_slt >= MIN_SLT)]
    return c.sort_values(["half", "cluster_id"]).reset_index(drop=True)


def main(days):
    for sub in ("um_input", "dant_input", "slt", "units"):
        (TR / sub).mkdir(parents=True, exist_ok=True)
    # ---- global SLT row map: pooled row -> (global unit index, cv)
    sets, maps = {}, {}
    gu_of_row = None
    n_glob = 0
    for day in days:
        s = f"{C.ANIMAL}_{day}"
        U = unit_set(s); sets[day] = U
        U.to_csv(TR / "units" / f"{day}.csv", index=False)
        mp = np.load(C.RUNS / "spike_map" / f"{s}.npz"); maps[day] = mp
        if gu_of_row is None:
            n_rows = int(np.load(glob.glob(f"{PARTS}/mpart_*_000of*.npz")[0])["n_total"])
            gu_of_row = np.full(n_rows, -1, np.int64); cv_of_row = np.zeros(n_rows, np.int8)
        for h in ("h1", "h2"):
            ids = U.cluster_id[U.half == h].values
            gidx = {int(c): n_glob + i for i, c in enumerate(ids)}
            n_glob += len(ids)
            u, pr = mp[f"unit_{h}"], mp["pooled_row"]
            for c, g in gidx.items():
                rows = pr[(u == c) & (pr >= 0)]                 # staged rows are in time order
                gu_of_row[rows] = g
                k = len(rows); cv_of_row[rows[(k + 1) // 2:]] = 1
    print(f"[slt] {n_glob} units, {int((gu_of_row >= 0).sum()):,} SLT spikes", flush=True)
    hw = np.zeros(n_glob * M); hw_cv = np.zeros(n_glob * 2 * M)
    for f in sorted(glob.glob(f"{PARTS}/mpart_*of*.npz")):
        with np.load(f) as d:
            si = d["spike_index"].astype(np.int64)
            g = gu_of_row[si]; k = g >= 0
            if not k.any():
                continue
            atom = d["source_temporal_atom"][k].astype(np.int64); w = d["source_weight"][k].astype(np.float64)
        g, cv = g[k], cv_of_row[si[k]].astype(np.int64)
        act = atom >= 0
        R = atom.shape[1]
        gr, cr = np.repeat(g, R)[act.ravel()], np.repeat(cv, R)[act.ravel()]
        at, wf = atom.ravel()[act.ravel()], w.ravel()[act.ravel()]
        hw += np.bincount(gr * M + at, weights=wf, minlength=n_glob * M)
        hw_cv += np.bincount((gr * 2 + cr) * M + at, weights=wf, minlength=n_glob * 2 * M)
        print(f"  {os.path.basename(f)}: {int(k.sum()):,} spikes", flush=True)
    hw = hw.reshape(n_glob, M); hw_cv = hw_cv.reshape(n_glob, 2, M)

    chpos = None
    g0 = 0
    for day in days:
        s = f"{C.ANIMAL}_{day}"; U = sets[day]
        n = len(U); H = hw[g0:g0 + n]; Hcv = hw_cv[g0:g0 + n]; g0 += n
        assert (H.sum(1) > 0).all() and (Hcv.sum(2) > 0).all(), "unit without SLT mass"
        # UnitMatch SLT npz: L1 -> sqrt -> L2 per CV half (build_multipole_slt_similarity, weighted_sqrt_cosine)
        p = Hcv / Hcv.sum(2, keepdims=True); e = np.sqrt(p); e /= np.linalg.norm(e, axis=2, keepdims=True)
        sid = (U.half == "h2").astype(np.int64).values
        np.savez(TR / "slt" / f"{day}.npz", weighted_sqrt_cosine_embedding_cv=e.astype(np.float32),
                 weighted_valid_cv=np.ones((n, 2), bool), session_id=sid, original_ids=U.cluster_id.values)
        chpos = np.load(C.raw_paths(s)["orig_ks"] / "channel_positions.npy").astype(np.float64)
        dd = TR / "dant_input" / day
        (dd / "spike_times").mkdir(parents=True, exist_ok=True)
        wave, sidx, rows = [], [], []
        for hi, h in enumerate(("h1", "h2")):
            ids = U.cluster_id[U.half == h].values
            kd = TR / "um_input" / f"{C.ANIMAL}_{day}{h}" / "ks"
            (kd / "RawWaveforms").mkdir(parents=True, exist_ok=True)
            np.save(kd / "channel_positions.npy", chpos)
            with open(kd / "cluster_group.tsv", "w") as f:
                f.write("cluster_id\tgroup\n")
                for u in ids:
                    f.write(f"{u}\tgood\n")
            so = C.run_dir(s, h) / "sorter_output"
            st = np.load(so / "spike_times.npy").ravel().astype(np.int64)
            sc = np.load(so / "spike_clusters.npy").ravel().astype(np.int64)
            for u in ids:
                src = C.run_dir(s, h) / "RawWaveforms" / f"Unit{u}_RawSpikes.npy"
                dst = kd / "RawWaveforms" / f"Unit{u}_RawSpikes.npy"
                if not dst.exists():
                    os.symlink(src, dst)
                wave.append(np.load(src).mean(-1).T * UV_PER_BIT)
                sidx.append(hi + 1)
                k = len(rows)
                np.save(dd / "spike_times" / f"Unit{k}.npy", np.sort(st[sc == u]).astype(np.float64) / C.FS * 1000)
                rows.append(dict(dant_index=k, half=h, cluster_id=int(u)))
        # pyDANT order = UM order (h1 ascending, then h2 ascending) -> same SLT rows
        np.save(dd / "waveform_all.npy", np.stack(wave).astype(np.float64))
        np.save(dd / "session_index.npy", np.array(sidx, np.int64))
        np.save(dd / "channel_locations.npy", chpos)
        np.save(dd / "channel_shanks.npy", np.round(chpos[:, 0] / 200.0).astype(np.int64))
        np.save(dd / "SLT_similarity_matrix_wgtsqrt_fisherz.npy", fisher_matrix(H).astype(np.float32))
        with open(dd / "units.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        cvsame = np.einsum("ij,ij->i", e[:, 0], e[:, 1])
        print(f"[in] {s}: h1 {int((U.half == 'h1').sum())} / h2 {int((U.half == 'h2').sum())} units; "
              f"SLT CV same-unit BC median {np.median(cvsame):.3f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or DAYS)
