"""Decompress one time window of an AL036 .cbin into a plain SpikeGLX .bin + .meta for iblsorter.

The .meta is the source meta with fileSizeBytes / fileTimeSecs updated to the window; everything else
(imro table, gains, channel map) is copied verbatim. A sidecar window.json records the window.

usage: python hs_make_bin.py <array index>
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import mtscomp

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import hs_config as C  # noqa: E402

BLOCK = 30 * C.FS  # 30 s blocks


def main(i: int) -> None:
    session, part = C.task(i)
    rp = C.raw_paths(session)
    start, stop = C.window(session, part)
    out_bin = C.bin_path(session, part)
    out_meta = out_bin.with_suffix(".meta")
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    n = stop - start
    expect = n * 385 * 2
    if out_bin.exists() and out_bin.stat().st_size == expect and out_meta.exists():
        print(f"[bin] exists, size ok: {out_bin}")
        return

    t = time.time()
    r = mtscomp.Reader(quiet=True)
    r.open(rp["cbin"], rp["ch"])
    assert r.n_channels == 385 and r.dtype == np.int16, (r.n_channels, r.dtype)
    assert stop <= r.n_samples, (stop, r.n_samples)
    tmp = out_bin.with_suffix(".bin.part")
    zeroed = []   # mtscomp chunks that fail to decompress (AL032 2019-11-21 has one) -> zeros, recorded
    with open(tmp, "wb") as f:
        for a in range(start, stop, BLOCK):
            b = min(a + BLOCK, stop)
            try:
                f.write(np.ascontiguousarray(r[a:b], dtype=np.int16).tobytes())
            except OSError:
                for c0 in range(a, b, C.FS):
                    c1 = min(c0 + C.FS, b)
                    try:
                        x = np.ascontiguousarray(r[c0:c1], dtype=np.int16)
                    except OSError:
                        x = np.zeros((c1 - c0, 385), np.int16)
                        zeroed.append([int(c0), int(c1)])
                        print(f"[bin] corrupted chunk -> zeros: samples [{c0}, {c1})", flush=True)
                    f.write(x.tobytes())
    r.close()
    assert tmp.stat().st_size == expect, (tmp.stat().st_size, expect)
    tmp.rename(out_bin)

    lines = []
    for l in rp["meta"].read_text().splitlines():
        if l.startswith("fileSizeBytes="):
            l = f"fileSizeBytes={expect}"
        elif l.startswith("fileTimeSecs="):
            l = f"fileTimeSecs={n / C.FS!r}"
        lines.append(l)
    out_meta.write_text("\n".join(lines) + "\n")

    win = {"session": session, "part": part, "start_sample": start, "stop_sample": stop,
           "n_samples": n, "seconds": n / C.FS, "source_cbin": str(rp["cbin"]),
           "decompress_seconds": round(time.time() - t, 1), "zeroed_sample_ranges": zeroed}
    (C.run_dir(session, part)).mkdir(parents=True, exist_ok=True)
    (C.run_dir(session, part) / "window.json").write_text(json.dumps(win, indent=2))
    C.write_manifest(session, part, window=win)
    print(f"[bin] {session} {part} [{start}, {stop}) -> {out_bin} in {win['decompress_seconds']}s")


if __name__ == "__main__":
    main(int(sys.argv[1]))
