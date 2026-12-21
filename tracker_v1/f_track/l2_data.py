"""L2 step 1a: build the training / validation / test waveform sets for codebook learning.

Same substrate and preprocessing as the SLT codebook (al032_NN/code/extract_codebook_al032.py ->
v4_init.peak_traces): frozen-KS AL032 pooled rows, Kilosort-good units, bandpass 300-6000 + global
median CMR, 10 distance-ordered slots x 90 samples, per-channel per-spike DC removed; the peak slot
(largest |value|) is taken, its |max| sample is aligned to T_REF = 44 by zero-padded shift.
Amplitudes are kept in uV (the SLT contract divides by 100; only the scale differs).

Split by NEURON IDENTITY via shanks (a neuron never changes shank, so no neuron can appear in both
sets on any day): train shanks 1, 2; test shanks 0, 3 (181 of the 356 E2 consensus pairs, used for
evaluation only). Validation = 10% of the train-shank units (by unit), for early stopping only.

Outputs (runs/l2_codebook/data/):
  train.npz  X (n,90) unit-norm aligned traces, amp (uV ptp), sess, unit (row into units.csv)
  val.npz    same, from validation units
  test.npz   X (n,90) aligned traces in uV (NOT normalised), amp, unit, half;
             mean_peak (U,2,90) unit-half means of the aligned peak traces (uV);
             mean_mc (U,2,10,90) unit-half means of all 10 slots, aligned with the peak-trace shift
  units.csv  one row per (session, cluster): date, shank, peak channel, depth, n spikes, set
  config.json
Usage: python code/l2_data.py [--n-train 200000] [--n-half 100] [--sessions ...]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = "/scratch/tjv235/lab_research/fall_2026/ICLR_push"
sys.path.insert(0, f"{ROOT}/kilosort/ks_localization/code")
OUT = "runs/l2_codebook/data"
T, T_REF = 90, 44
TRAIN_SHANKS, TEST_SHANKS = (1, 2), (0, 3)


def align(Y):
    """Y (B,10,90) DC-removed -> peak trace aligned to T_REF (B,90), shift (B,), peak slot (B,)."""
    slot = np.abs(Y).max(2).argmax(1)
    w = Y[np.arange(len(Y)), slot]
    pk = np.abs(w).argmax(1)
    sh = T_REF - pk
    out = np.zeros_like(w)
    for j, s in enumerate(sh):
        if s >= 0:
            out[j, s:] = w[j, :T - s]
        else:
            out[j, :T + s] = w[j, -s:]
    return out, sh, slot


def shift_all(Y, sh):
    out = np.zeros_like(Y)
    for j, s in enumerate(sh):
        if s >= 0:
            out[j, :, s:] = Y[j, :, :T - s]
        else:
            out[j, :, :T + s] = Y[j, :, -s:]
    return out


def read(rec, rows, chunk=8192):
    """(n,10,90) float32 uV, per-channel per-spike DC removed (waveform_batch without the /100)."""
    rows = np.asarray(rows, np.int64)
    order = np.argsort(rows)
    Y = np.empty((len(rows), 10, T), np.float32)
    for i in range(0, len(rows), chunk):
        sl = order[i:i + chunk]
        y = np.asarray(rec.waveforms[rows[sl]], np.float32)
        Y[sl] = y - y.mean(-1, keepdims=True)
    return Y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=200_000)
    ap.add_argument("--n-val", type=int, default=20_000)
    ap.add_argument("--n-half", type=int, default=100, help="test spikes per unit-half (matched noise)")
    ap.add_argument("--sessions", nargs="*", default=None, help="default: all 12")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--skip-test", action="store_true",
                    help="train/val only (e.g. a larger training pull); same unit split, since the split draws first")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    import ksfrozen_pooled_data as KP
    t0 = time.time()
    rec = KP.load_ksfrozen_pooled(sessions=a.sessions, mode="bandpass_cmr", good_units_only=True, animal="AL032")
    loc = rec.channel_locations
    shank_ch = KP.shank_of_channels(loc)
    n = len(rec.cluster_id)
    print(f"pooled {n:,} spikes, {len(rec.sessions)} sessions ({time.time() - t0:.0f}s)", flush=True)

    # ---- units = (session, cluster); shank / peak channel = mode over its spikes
    key = rec.session_idx.astype(np.int64) * 100_000 + rec.cluster_id
    ukeys, uinv, ucount = np.unique(key, return_inverse=True, return_counts=True)
    U = pd.DataFrame(dict(sess=ukeys // 100_000, cluster=ukeys % 100_000, n_spikes=ucount))
    pk_mode = pd.Series(rec.spike_channels).groupby(uinv).agg(lambda s: s.mode().iloc[0]).values
    U["peak_ch"] = pk_mode
    U["shank"] = shank_ch[pk_mode]
    U["x"], U["depth"] = loc[pk_mode, 0], loc[pk_mode, 1]
    U["date"] = [rec.sessions[s].replace("AL032_", "") for s in U.sess]
    rng = np.random.default_rng(a.seed)
    U["set"] = np.where(U.shank.isin(TEST_SHANKS), "test", "train")
    tr = np.flatnonzero(U.set == "train")
    U.loc[rng.choice(tr, size=len(tr) // 10, replace=False), "set"] = "val"
    print(U.groupby(["set", "shank"]).size().to_string(), flush=True)

    # ---- train / val: uniform over spikes (as the SLT codebook), normalised aligned traces
    for name, cap in [("train", a.n_train), ("val", a.n_val)]:
        cand = np.flatnonzero(U.set.values[uinv] == name)
        rows = np.sort(rng.choice(cand, size=min(cap, len(cand)), replace=False))
        Y = read(rec, rows)
        X, sh, slot = align(Y)
        amp = np.ptp(X, 1)
        Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
        perm = rng.permutation(len(rows))
        np.savez(f"{a.out}/{name}.npz", X=Xn[perm].astype(np.float32), amp=amp[perm].astype(np.float32),
                 sess=rec.session_idx[rows][perm], unit=uinv[rows][perm], row=rows[perm],
                 trough_at=(T_REF - sh)[perm])
        print(f"{name}: {len(rows):,} spikes from {len(np.unique(uinv[rows]))} units; measured median trough "
              f"sample before alignment {int(np.median(T_REF - sh))} ({time.time() - t0:.0f}s)", flush=True)

    if a.skip_test:
        U.to_csv(f"{a.out}/units.csv", index_label="unit")
        json.dump(dict(vars(a), T=T, T_REF=T_REF, train_shanks=TRAIN_SHANKS, test_shanks=TEST_SHANKS, n_pooled=n,
                       sessions=list(rec.sessions), seconds=time.time() - t0), open(f"{a.out}/config.json", "w"), indent=1)
        print(f"skip-test: done ({time.time() - t0:.0f}s)", flush=True)
        return

    # ---- test: every test-shank unit with >= 2 n_half spikes; temporal halves; n_half spikes per half
    tu = np.flatnonzero((U.set == "test") & (U.n_spikes >= 2 * a.n_half))
    order = np.argsort(uinv, kind="stable")
    starts = np.r_[0, np.cumsum(ucount)]
    rows_all, unit_all, half_all = [], [], []
    for ui in tu:
        r = order[starts[ui]:starts[ui + 1]]
        r = r[np.argsort(rec.spike_times[r])]
        mid = len(r) // 2
        for h, part in enumerate((r[:mid], r[mid:])):
            pick = rng.choice(part, size=a.n_half, replace=False)
            rows_all.append(pick); unit_all.append(np.full(a.n_half, ui)); half_all.append(np.full(a.n_half, h))
    rows = np.concatenate(rows_all); unit = np.concatenate(unit_all); half = np.concatenate(half_all)
    Xs, mean_peak, mean_mc, amps = [], np.zeros((len(tu), 2, T), np.float32), np.zeros((len(tu), 2, 10, T), np.float32), []
    pos = {ui: i for i, ui in enumerate(tu)}
    for i in range(0, len(rows), 50_000):
        Y = read(rec, rows[i:i + 50_000])
        X, sh, _ = align(Y)
        Ys = shift_all(Y, sh)
        Xs.append(X); amps.append(np.ptp(X, 1))
        for j in range(len(X)):
            k = pos[unit[i + j]]
            mean_peak[k, half[i + j]] += X[j] / a.n_half
            mean_mc[k, half[i + j]] += Ys[j] / a.n_half
        print(f"  test {min(i + 50_000, len(rows)):,}/{len(rows):,} ({time.time() - t0:.0f}s)", flush=True)
    U["test_idx"] = -1
    U.loc[tu, "test_idx"] = np.arange(len(tu))
    np.savez(f"{a.out}/test.npz", X=np.concatenate(Xs).astype(np.float32), amp=np.concatenate(amps).astype(np.float32),
             unit=np.array([pos[u] for u in unit]), half=half, row=rows, mean_peak=mean_peak, mean_mc=mean_mc,
             test_units=tu)
    U.to_csv(f"{a.out}/units.csv", index_label="unit")
    json.dump(dict(vars(a), T=T, T_REF=T_REF, train_shanks=TRAIN_SHANKS, test_shanks=TEST_SHANKS, n_pooled=n,
                   sessions=list(rec.sessions), n_test_units=len(tu), seconds=time.time() - t0),
              open(f"{a.out}/config.json", "w"), indent=1)
    print(f"test: {len(tu)} units x 2 halves x {a.n_half} spikes ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
