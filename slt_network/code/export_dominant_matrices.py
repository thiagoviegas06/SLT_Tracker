#!/usr/bin/env python
"""Turn the one-hot dominant descriptors into DANT-shaped similarity matrices.

Recipe copied from `evaluate_slt_descriptors.export_similarity`, at the DEPLOYED settings
(lambda = 0, gamma = 0.5), so the only thing that differs from the submitted NN hybrid is
how each spike's vote was assigned:

    counts -> shrink(lambda) -> power(gamma) -> row-normalise -> Gram -> arctanh, cap 6

The recipe is VALIDATED before anything is written, by rebuilding the deployed
weighted-sqrt matrix from `hist_weighted` and comparing it against the matrix on disk.
If that does not reproduce, the recipe here is wrong and the new matrices would be too.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

PUSH = Path("/scratch/tjv235/lab_research/fall_2026/ICLR_push")
NN, DANT = PUSH / "al032_NN", PUSH / "DANT/dant_al032"
UNIT_ATOMS = DANT / "runs/multipole_unit_atoms/nnv4_nn4_al032_frozen/pooled_spike_codebook_M16.npz"
DEPLOYED = DANT / "runs/multipole_unit_atoms/nnv4_nn4_al032_frozen/SLT_similarity_matrix_wgtsqrt_fisherz.npy"


def fisher_matrix(counts: np.ndarray, lam: float = 0.0, gamma: float = 0.5) -> np.ndarray:
    c = np.asarray(counts, np.float64)
    pooled = c.reshape(-1, c.shape[-1]).sum(0)
    prior = pooled / max(pooled.sum(), 1e-12)
    mass = c.sum(-1, keepdims=True)
    p = (c + lam * prior) / np.maximum(mass + lam, 1e-12)
    x = np.power(p, gamma)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    valid = norm[:, 0] > 0
    e = np.divide(x, norm, out=np.zeros_like(x), where=norm > 0).astype(np.float32)
    sim = np.clip(e @ e.T, -1.0, 1.0)
    sim[~valid, :] = np.nan
    sim[:, ~valid] = np.nan
    ii = np.flatnonzero(valid)
    sim[ii, ii] = 1.0
    lim = float(np.tanh(6.0))
    return np.arctanh(np.clip(sim, -lim, lim)).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", type=Path,
                    default=NN / "runs/dominant_variants/dominant_variants.npz")
    ap.add_argument("--out-dir", type=Path, default=NN / "runs/dominant_variants")
    a = ap.parse_args()

    # ---- validate the recipe against the deployed matrix -------------------------
    with np.load(UNIT_ATOMS) as u:
        hw = u["hist_weighted"].astype(np.float64)
    ours = fisher_matrix(hw)
    theirs = np.load(DEPLOYED)
    d = np.nanmax(np.abs(ours - theirs))
    print(f"[check] rebuilt deployed weighted-sqrt matrix: max |diff| vs disk = {d:.3e}")
    if not (d < 1e-3):
        raise RuntimeError(f"recipe does not reproduce the deployed matrix (max diff {d:.3e})")
    print("        (float32 matmul/BLAS roundoff; the builder's own note records <=7e-4 "
          "near the cap)")

    z = np.load(a.variants)
    report = {}
    for block in ("dom_amp", "dom_pool", "dom_loo"):
        counts = z[block].sum(1)                        # pool the two CV halves
        F = fisher_matrix(counts)
        name = f"SLT_similarity_matrix_{block}_fisherz.npy"
        np.save(a.out_dir / name, F)
        off = ~np.eye(len(F), dtype=bool)
        v = F[off & np.isfinite(F)]
        report[block] = {"file": name, "n_units": int(len(F)),
                         "offdiag_mean": float(v.mean()), "offdiag_sd": float(v.std()),
                         "n_nan_rows": int((~np.isfinite(F)).all(1).sum())}
        print(f"[{block:9s}] wrote {name}  off-diagonal mean {v.mean():.4f} sd {v.std():.4f}"
              f"  NaN rows {report[block]['n_nan_rows']}")
    offw = ~np.eye(len(theirs), dtype=bool)
    vw = theirs[offw & np.isfinite(theirs)]
    print(f"[deployed ] weighted-sqrt          off-diagonal mean {vw.mean():.4f} sd {vw.std():.4f}")
    report["deployed_weighted_sqrt"] = {"offdiag_mean": float(vw.mean()),
                                        "offdiag_sd": float(vw.std())}
    (a.out_dir / "dominant_matrices.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
