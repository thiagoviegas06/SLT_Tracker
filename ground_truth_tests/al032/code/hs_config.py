"""Shared config for the half-session ground-truth test (HalfSession_GT).

Each AL032 recording is cut at its time midpoint; each half is sorted on its own (iblsorter / KS2.5, stock
settings, its own drift correction on) and handed to the trackers as a separate "session" (24 in total).
The 12 full recordings are also re-sorted with the same settings, as the reference for the ground truth.

Job index (Slurm array):  0..23  -> (session i // 2, half 'h1' if even else 'h2')
                          24..35 -> (session i - 24, 'full')
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path("/scratch/tjv235/lab_research/fall_2026/ICLR_push/SLT_Tracker/HalfSession_GT")
RUNS = ROOT / "runs"          # per (session, part): sorter_output/, RawWaveforms/, manifest.json
WORK = ROOT / "work"          # temporary decompressed .bin + KS scratch (deleted after each job)
RAW_BASE = Path("/scratch/am15577/UnitMatch/Data/AL032_raw_neuropixels_with_ks")  # read-only

AL032_DAYS = ["2019-11-21", "2019-11-22", "2019-12-03", "2019-12-13", "2020-01-07", "2020-01-16",
              "2020-02-04", "2020-02-19", "2020-03-06", "2020-03-19", "2020-03-31", "2020-06-03"]
PARTS = ("h1", "h2", "full")
FS = 30000


def task(i: int) -> tuple[str, str]:
    """Slurm array index -> (session name, part)."""
    if 0 <= i < 24:
        return f"AL032_{AL032_DAYS[i // 2]}", ("h1" if i % 2 == 0 else "h2")
    if 24 <= i < 36:
        return f"AL032_{AL032_DAYS[i - 24]}", "full"
    raise ValueError(f"array index {i} out of range 0..35")


def raw_paths(session: str) -> dict:
    d = RAW_BASE / session
    cbin = next(d.glob("*.imec0.ap.cbin"))
    return {"cbin": cbin, "ch": cbin.with_suffix(".ch"), "meta": cbin.with_suffix(".meta"),
            "orig_ks": d / "ks"}


def n_samples(session: str) -> int:
    meta = raw_paths(session)["meta"].read_text().splitlines()
    kv = dict(l.split("=", 1) for l in meta if "=" in l)
    return int(kv["fileSizeBytes"]) // (2 * int(kv["nSavedChans"]))


def window(session: str, part: str) -> tuple[int, int]:
    """[start, stop) in samples of the original recording. Midpoint = n // 2."""
    n = n_samples(session)
    mid = n // 2
    return {"h1": (0, mid), "h2": (mid, n), "full": (0, n)}[part]


def run_dir(session: str, part: str) -> Path:
    return RUNS / session / part


def work_dir(session: str, part: str) -> Path:
    return WORK / session / part


def bin_path(session: str, part: str) -> Path:
    # keep the SpikeGLX stem so iblsorter / spikeglx parse the companion .meta
    return work_dir(session, part) / raw_paths(session)["cbin"].with_suffix(".bin").name


def write_manifest(session: str, part: str, **kw) -> None:
    p = run_dir(session, part) / "manifest.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    m = json.loads(p.read_text()) if p.exists() else {}
    m.update(kw)
    p.write_text(json.dumps(m, indent=2, default=str))


if __name__ == "__main__":
    for i in range(36):
        s, p = task(i)
        print(i, s, p, window(s, p))
