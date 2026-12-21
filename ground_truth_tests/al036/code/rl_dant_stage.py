"""run_dant_shank_stage.py with ONE runtime fix in pyDANT.AutoCuration (source file untouched).

AutoCuration.py:134 asserts len(unique(labels)) == max(labels) + 1, which only holds if HDBSCAN left at least one
unit as noise (-1). With two sessions and a clean split, a shank can have every unit clustered, and the assert
fires although the labels are valid (1..n). The patched check is the intended invariant: the positive labels are
exactly 1..max. Everything else is unchanged.
usage: same arguments as run_dant_shank_stage.py
"""
import inspect
import runpy
import sys

import pyDANT.AutoCuration as AC

OLD = "assert len(np.unique(idx_cluster_hdbscan)) == np.max(idx_cluster_hdbscan)+1"
NEW = ("assert np.array_equal(np.unique(idx_cluster_hdbscan[idx_cluster_hdbscan > 0]), "
       "np.arange(1, np.max(idx_cluster_hdbscan) + 1))")
src = inspect.getsource(AC)
assert src.count(OLD) == 1, "AutoCuration source changed; patch no longer applies"
exec(compile(src.replace(OLD, NEW), AC.__file__, "exec"), AC.__dict__)

STAGE = "/scratch/tjv235/lab_research/fall_2026/ICLR_push/DANT/dant_al032/code/run_dant_shank_stage.py"
sys.argv = [STAGE] + sys.argv[1:]
runpy.run_path(STAGE, run_name="__main__")
