"""Retrain the SLT codebook encoder (sae_l1_smooth_compact) on the extra datasets instead of AL032 (2026-11-06).

One codebook per dataset family (MEArec, extra-motion), trained ONLY on part-1 spikes (MEArec h1, extra-motion rest)
of that family's recordings, so nothing from part 2 is seen (our tracker also fits only on part 1).
Training data exactly as new_localization/code/l2_data.py: per spike the 10x90 snippet (xd_stage.py) with
per-channel DC removed, the peak slot (largest |value|) aligned so its |max| is at T_REF = 44 (zero-padded shift),
unit-normalised. Validation = 10% of the units (by unit), early stopping only. 200k training spikes (as AL032).
Then the same two training commands as AL032: l2_learn.py --method km35 (k-means init) and
l2_learn_clean.py --variant l1_smooth_compact (seed 0), with --data / --out pointing here.
Output: codebooks/<family>/data/{train,val}.npz, codebooks/<family>/sae_l1_smooth_compact_s0.{pt,npz,json}
usage: python xd_codebook.py <mearec|extra>
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import xd_config as C  # noqa: E402

NL = "/scratch/tjv235/lab_research/fall_2026/ICLR_push/new_localization"
PY = "/scratch/tjv235/conda_backup/.conda/envs/my_writable_env/bin/python"
T, T_REF, N_TRAIN, N_VAL = 90, 44, 200_000, 20_000


def align(Y):
    """l2_data.align: Y (B,10,90) DC-removed -> unit-norm peak trace aligned to T_REF."""
    slot = np.abs(Y).max(2).argmax(1)
    w = Y[np.arange(len(Y)), slot]
    pk = np.abs(w).argmax(1)
    out = np.zeros_like(w)
    for j, s in enumerate(T_REF - pk):
        if s >= 0:
            out[j, s:] = w[j, :T - s]
        else:
            out[j, :T + s] = w[j, -s:]
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def main(fam):
    out = C.ROOT / "codebooks" / fam; data = out / "data"; data.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    parts = [t for t in C.tasks() if t["kind"] == ("mearec" if fam == "mearec" else "extra")
             and t["part"] in ("h1", "rest") and (C.run_dir(t) / "stage" / "snippets.npz").exists()]
    Xs, units = [], []
    for k, t in enumerate(parts):
        z = np.load(C.run_dir(t) / "stage" / "snippets.npz")
        W = z["waveforms"].astype(np.float32); W -= W.mean(-1, keepdims=True)
        Xs.append(align(W)); units.append(z["cluster_id"] + k * 1_000_000)
        print(f"[cb] {fam}: {t['rec']} {t['part']}: {len(W):,} spikes", flush=True)
    X, U = np.concatenate(Xs).astype(np.float32), np.concatenate(units)
    uu = np.unique(U); val_units = rng.choice(uu, max(1, len(uu) // 10), replace=False)
    iv = np.flatnonzero(np.isin(U, val_units)); it = np.flatnonzero(~np.isin(U, val_units))
    it = rng.choice(it, min(N_TRAIN, len(it)), replace=False); iv = rng.choice(iv, min(N_VAL, len(iv)), replace=False)
    np.savez(data / "train.npz", X=X[it], unit=U[it]); np.savez(data / "val.npz", X=X[iv], unit=U[iv])
    (data / "config.json").write_text(json.dumps(dict(family=fam, parts=[f"{t['rec']}/{t['part']}" for t in parts],
                                                     n_train=len(it), n_val=len(iv), n_units=len(uu),
                                                     n_val_units=len(val_units), T_REF=T_REF), indent=1))
    print(f"[cb] {fam}: train {len(it):,} / val {len(iv):,} spikes, {len(uu)} units", flush=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    for cmd in ([PY, "code/l2_learn.py", "--method", "km35", "--seed", "0", "--data", str(data), "--out", str(out)],
                [PY, "code/l2_learn_clean.py", "--variant", "l1_smooth_compact", "--seed", "0",
                 "--data", str(data), "--out", str(out)]):
        print("[cb] " + " ".join(cmd[1:]), flush=True)
        subprocess.run(cmd, cwd=NL, env=env, check=True)


if __name__ == "__main__":
    main(sys.argv[1])
