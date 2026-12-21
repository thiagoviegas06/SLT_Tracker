"""Sort one window with iblsorter (KS2.5), stock settings, drift registration on. Runs INSIDE the iblsorter
container. MEArec windows pick up fs = 32000 from iblsorter_parameters.yaml next to the bin.
usage: python xd_sort.py <task>
"""
from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import xd_config as C  # noqa: E402

REQUIRED = ["spike_times.npy", "spike_clusters.npy", "templates.npy", "amplitudes.npy",
            "channel_positions.npy", "cluster_KSLabel.tsv", "params.py"]


def main(i: int) -> None:
    t = C.task(i)
    so = C.run_dir(t) / "sorter_output"
    if (so / "_SORT_SUCCESS").exists():
        print(f"[sort] already complete: {so}"); return
    if so.exists():
        shutil.rmtree(so)
    scratch = C.work_dir(t) / "ks_scratch"
    if scratch.exists():
        shutil.rmtree(scratch)
    from iblsorter.ibl import ibl_pykilosort_params, run_spike_sorting_ibl
    b = C.bin_path(t)
    params = ibl_pykilosort_params(b)
    print(f"[sort] {t['rec']} {t['part']}: fs={params.fs} drift={params.perform_drift_registration} -> {so}", flush=True)
    t0 = time.time()
    run_spike_sorting_ibl(b, scratch_dir=Path(scratch), ks_output_dir=Path(so), params=params, delete=True)
    missing = [f for f in REQUIRED if not (so / f).exists()]
    if missing:
        raise SystemExit(f"[sort] missing outputs {missing}")
    (so / "_SORT_SUCCESS").write_text("ok\n")
    print(f"[sort] done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main(int(sys.argv[1]))
