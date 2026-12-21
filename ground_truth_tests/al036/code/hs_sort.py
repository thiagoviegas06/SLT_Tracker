"""Sort one window with iblsorter (KS2.5), stock settings, its own drift registration ON.

Runs INSIDE the iblsorter container (ap7151 overlay). Writes runs/<session>/<part>/sorter_output and
_SORT_SUCCESS only after the required files exist.

usage: python hs_sort.py <array index>
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import hs_config as C  # noqa: E402

REQUIRED = ["spike_times.npy", "spike_clusters.npy", "spike_templates.npy", "templates.npy",
            "amplitudes.npy", "channel_positions.npy", "cluster_KSLabel.tsv", "params.py"]


def main(i: int) -> None:
    session, part = C.task(i)
    so = C.run_dir(session, part) / "sorter_output"
    if (so / "_SORT_SUCCESS").exists():
        print(f"[sort] already complete: {so}")
        return
    if so.exists():
        print(f"[sort] removing partial output {so}")
        shutil.rmtree(so)
    scratch = C.work_dir(session, part) / "ks_scratch"
    if scratch.exists():
        shutil.rmtree(scratch)
    bin_file = C.bin_path(session, part)
    assert bin_file.exists(), bin_file

    from iblsorter.ibl import ibl_pykilosort_params, run_spike_sorting_ibl
    params = ibl_pykilosort_params(bin_file)       # stock; geometry read from the .meta (AL036: 4 shanks)
    print(f"[sort] {session} {part}: perform_drift_registration={params.perform_drift_registration} "
          f"nblocks={params.nblocks} -> {so}")
    t = time.time()
    run_spike_sorting_ibl(bin_file=str(bin_file), scratch_dir=Path(scratch), ks_output_dir=Path(so),  # Paths: iblsorter calls .joinpath
                          params=params, delete=True)
    missing = [f for f in REQUIRED if not (so / f).exists()]
    if missing:
        raise SystemExit(f"[sort] missing outputs {missing} in {so}")
    (so / "_SORT_SUCCESS").write_text("ok\n")
    try:
        items = dict(params).items()
    except Exception:
        items = vars(params).items()
    keep = {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v)[:200])
            for k, v in items if k not in ("probe",)}
    C.write_manifest(session, part, sort_seconds=round(time.time() - t, 1), sorter="iblsorter (KS2.5)",
                     container_overlay="/scratch/ap7151/_ENVS/environment.ext3", ks_params=keep)
    print(f"[sort] done in {time.time() - t:.0f}s")


if __name__ == "__main__":
    main(int(sys.argv[1]))
