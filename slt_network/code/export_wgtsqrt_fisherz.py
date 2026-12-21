"""Write the pyDANT SLT matrix (`SLT_similarity_matrix_wgtsqrt_fisherz.npy`) for one unit-atoms file.

    python code/export_wgtsqrt_fisherz.py runs/multipole_unit_atoms/<tag>/pooled_spike_codebook_M16.npz

build_multipole_slt_similarity.py writes the UnitMatch npz but not this matrix. The recipe
is `al032_NN/code/export_dominant_matrices.fisher_matrix` at the deployed settings
(hist_weighted -> sqrt -> row-normalise -> Gram -> arctanh, cap 6), and it is re-validated
here against the submitted matrix before anything is written.

Units with no SLT mass (e.g. sessions 3-12 when only chunks 0-1 were relocalized) get NaN
rows; `--require-first N` asserts the first N units (the ones a subset run uses) are finite.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "al032_NN" / "code"))
from export_dominant_matrices import fisher_matrix, UNIT_ATOMS, DEPLOYED   # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("unit_atoms", type=Path)
ap.add_argument("--require-first", type=int, default=544)
ap.add_argument("--require-idx", type=Path, default=None,
                help="pooled_index.npy of a subset folder: require THESE units finite instead")
a = ap.parse_args()

with np.load(UNIT_ATOMS) as u:
    d = np.nanmax(np.abs(fisher_matrix(u["hist_weighted"]) - np.load(DEPLOYED)))
print(f"[check] recipe vs submitted matrix: max |diff| {d:.2e}")
if not d < 1e-3:
    raise SystemExit("recipe no longer reproduces the submitted matrix")

with np.load(a.unit_atoms) as u:
    F = fisher_matrix(u["hist_weighted"])
need = np.load(a.require_idx) if a.require_idx else np.arange(a.require_first)
n = len(need)
bad = ~np.isfinite(F[np.ix_(need, need)])
if bad.any():
    raise SystemExit(f"{int(bad.any(1).sum())} of the {n} required units have no SLT mass")
out = a.unit_atoms.with_name("SLT_similarity_matrix_wgtsqrt_fisherz.npy")
if out.exists():
    # Never replace a matrix a submitted run consumed (the nnv4_nn4_al032_frozen one was
    # rewritten once, 2026-09-28, with bit-identical content -- checked, but not again).
    old = np.load(out)
    same = old.shape == F.shape and np.array_equal(np.isnan(old), np.isnan(F)) and \
        np.nanmax(np.abs(old.astype(np.float64) - F)) == 0
    raise SystemExit(f"{out} exists ({'identical' if same else 'DIFFERENT'} content); not overwriting")
np.save(out, F)
off = ~np.eye(n, dtype=bool)
print(f"-> {out}  required-{n} block off-diag median {np.median(F[np.ix_(need, need)][off]):.3f}")
