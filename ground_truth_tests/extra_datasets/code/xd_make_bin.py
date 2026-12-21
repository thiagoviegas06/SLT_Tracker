"""Write one task's time window as a SpikeGLX .ap.bin + .ap.meta in work/ for iblsorter.

MEArec : read the window from the simulator .h5 and convert exactly as ap7151's export_bin.py (0064) did:
         NP1 geometry meta (384 ch, gain 500, 32 kHz), channels permuted to the meta geometry, uV -> int16
         counts; plus iblsorter_parameters.yaml {fs: 32000} next to the bin (iblsorter reads it).
Extra  : copy the window of the raw int16 .bin (385 ch); meta copied with fileSizeBytes / fileTimeSecs updated.
usage: python xd_make_bin.py <task>
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import xd_config as C  # noqa: E402

CHUNK = 1_000_000


def mearec_meta(n: int) -> dict:
    rows = ";".join(f"{i} 0 0 500 250 1" for i in range(384))
    return {"typeThis": "imec", "imDatPrb_type": "0", "imAiRangeMax": "0.6", "imAiRangeMin": "-0.6",
            "imSampRate": "32000.0", "nSavedChans": "384", "snsApLfSy": "384,0,0",
            "imroTbl": f"imroTbl v1 384 0 500 250 1;{rows}",
            "fileSizeBytes": str(n * 384 * 2), "fileTimeSecs": f"{n / 32000.0:.6f}"}


def find_perm(chan_pos, hx, hy):          # verbatim logic of export_bin.findPerm
    for cx in range(chan_pos.shape[1]):
        for cy in range(chan_pos.shape[1]):
            if cx == cy:
                continue
            cand = np.full(384, -1, np.int64)
            for i in range(384):
                j = np.flatnonzero((np.abs(chan_pos[:, cx] - hx[i]) < 1e-3) & (np.abs(chan_pos[:, cy] - hy[i]) < 1e-3))
                if j.size != 1:
                    break
                cand[i] = j[0]
            if cand.min() >= 0 and np.unique(cand).size == 384:
                return cand
    return None


def main(i: int) -> None:
    t = C.task(i)
    out = C.bin_path(t); meta = out.with_suffix(".meta")
    out.parent.mkdir(parents=True, exist_ok=True)
    n = t["stop"] - t["start"]; expect = n * t["n_saved"] * 2
    if out.exists() and out.stat().st_size == expect and meta.exists():
        print(f"[bin] exists: {out}"); return
    t0 = time.time(); tmp = out.with_suffix(".bin.part")
    if t["kind"] == "mearec":
        import h5py
        import spikeglx
        with open(meta, "w") as f:
            for k, v in mearec_meta(n).items():
                f.write(f"{k}={v}\n")
        (out.parent / "iblsorter_parameters.yaml").write_text("fs: 32000.0\n")
        md = spikeglx.read_meta_data(meta); head = spikeglx.geometry_from_meta(md)
        s2v = float(spikeglx._conversion_sample2v_from_meta(md)["ap"][0])
        with h5py.File(t["source"], "r") as h:
            rec = h["recordings"]
            perm = find_perm(np.asarray(h["channel_positions"], float), head["x"].astype(float), head["y"].astype(float))
            assert perm is not None
            with open(tmp, "wb") as f:
                for a in range(t["start"], t["stop"], CHUNK):
                    blk = rec[a:min(a + CHUNK, t["stop"])][:, perm]
                    c = np.round(blk * 1e-6 / s2v); assert np.abs(c).max() < 32767
                    c.astype(np.int16).tofile(f)
    else:
        src = np.memmap(t["source"], np.int16, "r").reshape(-1, t["n_saved"])
        with open(tmp, "wb") as f:
            for a in range(t["start"], t["stop"], CHUNK):
                np.ascontiguousarray(src[a:min(a + CHUNK, t["stop"])]).tofile(f)
        lines = []
        for l in Path(t["source"]).with_suffix(".meta").read_text().splitlines():
            if l.startswith("fileSizeBytes="):
                l = f"fileSizeBytes={expect}"
            elif l.startswith("fileTimeSecs="):
                l = f"fileTimeSecs={n / t['fs']!r}"
            lines.append(l)
        meta.write_text("\n".join(lines) + "\n")
    assert tmp.stat().st_size == expect
    tmp.rename(out)
    C.run_dir(t).mkdir(parents=True, exist_ok=True)
    (C.run_dir(t) / "window.json").write_text(json.dumps(dict(t, seconds=n / t["fs"],
                                                              write_seconds=round(time.time() - t0, 1)), indent=1))
    print(f"[bin] {t['rec']} {t['part']} -> {out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main(int(sys.argv[1]))
