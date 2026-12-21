"""Task table for sorting the chronic MEArec sets, one day per task (2026-11-18).

Every day is sorted on its own with iblsorter (KS2.5, stock, drift registration on): the same sorter and settings
as ExtraDatasets_GT (whose sort / waveform code is reused, see mcs_sort.py / mcs_waveforms.py), so the tracker
results are comparable.

Order = submission priority: control (no motion, sanity check) and al032_trains first.

Probe: MEArec Neuropixels-384 coordinates (x = 0 plane, columns y = -24, -8, 8, 24 um, z = -1910 .. +1910 um) are
the NP1.0 layout shifted: NP1 x = y + 35, NP1 y = z + 1930. The sort bin is written in NP1 channel order
(PERM: sort channel i = recording channel PERM[i]) with an NP1 meta, so the sorter output's channel_positions are in
NP1 coordinates (subtract 35 / 1930 to get back to MEArec y / z).
Scale: the recordings are 0.195 uV per bit; the sort bin is 2.34375 uV per bit (NP1 gain 500, as ap7151's MEArec
export used for ExtraDatasets_GT).

usage: python mcs_config.py   (prints the table)
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path("/scratch/tjv235/lab_research/fall_2026/ICLR_push/SLT_Tracker/MEArec_Chronic")
SETS = ROOT / "sets"
RUNS, WORK = ROOT / "runs", ROOT / "work"
ORDER = ["control", "al032_trains", "al032_offsets", "al036_offsets", "xmotion", "xmotion_trains"]
NP1_DX, NP1_DY = 35.0, 1930.0


def tasks() -> list[dict]:
    T = []
    for s in ORDER:
        for d in sorted(p for p in (SETS / s).iterdir() if p.is_dir() and p.name.startswith("day")):
            m = json.loads((d / "meta.json").read_text())
            T.append(dict(kind="mearec_chronic", rec=s, part=d.name, source=str(d / "recording.bin"),
                          gt=str(d / "ground_truth.npz"), stem=f"{s}_{d.name}", fs=float(m["fs"]),
                          n_saved=int(m["n_channels"]), start=0, stop=int(m["n_samples"]),
                          gain_uv=float(m["gain_uv_per_bit"])))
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
        done = (run_dir(t) / "sorter_output" / "_SORT_SUCCESS").exists()
        print(i, t["rec"], t["part"], f"{(t['stop'] - t['start']) / t['fs']:.0f}s", "sorted" if done else "")
