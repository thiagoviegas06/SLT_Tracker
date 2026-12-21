"""Task table for the extra ground-truth datasets (2026-11-05).

MEArec (session 0064, synthetic, exact ground truth from the simulator's spike trains), 32 kHz, 384 ch, 600 s:
  each recording cut at 300 s -> h1 / h2, each half sorted on its own.          tasks 0..7
Extra-motion (session 0065, real; probe stepped 0 <-> 50 um every ~50 s after a rest period), 30 kHz, 385 ch:
  rest = [0, first manipulator event), move = [first event, end), each sorted on its own.   tasks 8..19
  Ground truth: spike coincidence with ap7151's full-recording iblsorter sort (ks_p1 / ks_p2).

usage: python xd_config.py   (prints the table)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path("/scratch/tjv235/lab_research/fall_2026/ICLR_push/SLT_Tracker/ExtraDatasets_GT")
RUNS, WORK = ROOT / "runs", ROOT / "work"
MEAREC = Path("/scratch/ap7151/_RAW_DATA/mearec/recordings")
MEAREC_SORTS = Path("/scratch/ap7151/SLT/residuals/runs/0064-ibl-sorter-merec")
EXTRA = Path("/scratch/ap7151/_RAW_DATA/extra-motion")

MEAREC_RECS = ["templates_Neuropixels-384_n200_seed0_dur600s",
               "templates_Neuropixels-384_n200_seed0_dur600s_collisions",
               "templates_Neuropixels-384_n200_seed0_drift50um_dur600s_drift",
               "templates_Neuropixels-384_n200_seed0_drift50um_dur600s_drift_collisions"]
EXTRA_RECS = ["dataset1_p1", "dataset1_p2", "dataset2_p1", "dataset2_p2", "dataset3_p1", "dataset3_p2"]
MEAREC_FS, MEAREC_NS = 32000, 19_200_000


def _meta(path: Path) -> dict:
    d = {}
    for l in path.read_text().splitlines():
        if "=" in l:
            k, v = l.split("=", 1); d[k.lstrip("~")] = v
    return d


def tasks() -> list[dict]:
    T = []
    for r in MEAREC_RECS:
        short = "mearec_" + r.replace("templates_Neuropixels-384_n200_seed0_", "")
        for k, part in enumerate(("h1", "h2")):
            half = MEAREC_NS // 2
            T.append(dict(kind="mearec", rec=short, part=part, source=str(MEAREC / f"{r}.h5"), stem=r,
                          fs=MEAREC_FS, n_saved=384, start=k * half, stop=(k + 1) * half))
    for r in EXTRA_RECS:
        d = EXTRA / r
        b = next(d.glob("*.ap.bin")); m = _meta(b.with_suffix(".meta"))
        fs = float(m["imSampRate"]); nsv = int(m["nSavedChans"])
        n = b.stat().st_size // (2 * nsv)
        probe = r.split("_")[1]
        t = np.load(d / f"manip.timestamps_{probe}.npy").ravel()
        first = int(round(float(t[1]) * fs))           # t[0] = 0 is the recording start, t[1] the first event
        for part, (a, z) in (("rest", (0, first)), ("move", (first, n))):
            T.append(dict(kind="extra", rec=r, part=part, source=str(b), stem=b.name[:-len(".ap.bin")],
                          fs=fs, n_saved=nsv, start=a, stop=z, full_sort=str(d / f"ks_{probe}")))
    return T


def task(i: int) -> dict:
    return tasks()[i]


def run_dir(t: dict) -> Path:
    return RUNS / t["rec"] / t["part"]


def work_dir(t: dict) -> Path:
    return WORK / t["rec"] / t["part"]


def bin_path(t: dict) -> Path:
    return work_dir(t) / f"{t['stem']}.ap.bin"


if __name__ == "__main__":
    for i, t in enumerate(tasks()):
        print(i, t["kind"], t["rec"], t["part"], f"{(t['stop'] - t['start']) / t['fs']:.0f}s",
              f"{(t['stop'] - t['start']) * t['n_saved'] * 2 / 1e9:.1f} GB")
