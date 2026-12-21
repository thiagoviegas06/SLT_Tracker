"""Contiguous TIME split of one AL032 session into fit / validation / test blocks.

    python code/make_time_split_al032.py                       # session 1 (2019-11-21), 80/10/10
    python code/make_time_split_al032.py --session AL032_2019-11-21 --fracs 0.8 0.1 0.1 --gap-s 10

NEXT_MODEL_ACTION.md, "Fixed inputs and data split". The first 80% of the session's DURATION
is the fit block, the next 10% validation, the last 10% a within-day test. `--gap-s` seconds
are dropped at each cut (half on either side), so no held-out spike sits in the same burst as
a training spike.

⚠️ NEVER A RANDOM SPLIT. A random spike split puts a training spike within ~1 ms of most
held-out spikes (am15577 `make_split_temporal.py`: 85% on his data), which scores memorisation
of near-duplicates. Here every unit keeps spikes in all three blocks, so validation asks
whether the model predicts LATER waveforms of the SAME neurons after within-session drift.

⚠️ ROW INDICES ARE POOLED-12 ROWS. Everything downstream (train_nn4_al032.py, the mpart
`spike_index`, extract_codebook_al032.py) addresses spikes by their row in the 12-session
pooled good-unit Recording. This script loads the session alone for speed, then loads the
full pool and ASSERTS that the session's block there has identical cluster ids and event
rows, so the offset is verified rather than assumed.

⚠️ ONE MANIFEST, READ BY EVERYTHING. Nothing may re-derive this split from a seed: two
components that each "use seed 0" but disagree about held-out spikes leak silently. The
fingerprint (sha256 over the three row arrays) is checked by `load_split()` and should be
written into every provenance that consumes the split.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import sltnn_np2_adapter as AD                                        # noqa: E402

BLOCKS = ("train", "val", "test")


def fingerprint(parts: dict) -> str:
    h = hashlib.sha256()
    for b in BLOCKS:
        h.update(b.encode())
        h.update(np.ascontiguousarray(parts[b], dtype=np.int64).tobytes())
    return h.hexdigest()


def load_split(split_dir, verify_n_pooled: int | None = None) -> dict:
    """{'train','val','test'} -> sorted pooled-12 rows, plus 'manifest'. Fails loudly if the
    files and the manifest disagree, or if the pool size changed."""
    d = Path(split_dir)
    man = json.loads((d / "manifest.json").read_text())
    parts = {b: np.load(d / f"{b}_rows.npy") for b in BLOCKS}
    fp = fingerprint(parts)
    if fp != man["fingerprint"]:
        raise SystemExit(f"split {d}: files fingerprint {fp[:16]} != manifest "
                         f"{man['fingerprint'][:16]} -- stale or edited split")
    if verify_n_pooled is not None and int(verify_n_pooled) != int(man["n_pooled"]):
        raise SystemExit(f"split {d}: built against a {man['n_pooled']:,}-row pool, "
                         f"current pool has {verify_n_pooled:,}")
    parts["manifest"] = man
    return parts


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", default="AL032_2019-11-21")
    ap.add_argument("--fracs", type=float, nargs=3, default=[0.8, 0.1, 0.1])
    ap.add_argument("--gap-s", type=float, default=10.0,
                    help="seconds dropped at EACH cut, centred on it")
    ap.add_argument("--mode", default="bandpass_cmr", choices=["bandpass_cmr", "raw"])
    ap.add_argument("--out", default=None,
                    help="default runs/splits/<session>_time_<f1><f2><f3>_gap<g>")
    a = ap.parse_args()
    if abs(sum(a.fracs) - 1.0) > 1e-9:
        raise SystemExit(f"--fracs must sum to 1, got {a.fracs}")

    sys.path.insert(0, str(AD.KS_CODE))
    import ksfrozen_pooled_data as KP                                  # noqa: E402
    if a.session not in KP.SESSIONS:
        raise SystemExit(f"unknown session {a.session}; one of {KP.SESSIONS}")
    si = KP.SESSIONS.index(a.session)

    t0 = time.perf_counter()
    one = KP.load_ksfrozen_pooled(sessions=[a.session], mode=a.mode, good_units_only=True)
    n1, fs = len(one.spike_times), float(one.fs)
    t = one.spike_times.astype(np.float64) / fs                        # seconds, session-local
    if not np.all(np.diff(t) >= 0):
        raise SystemExit("spike_times are not ascending within the session")
    print(f"{a.session}: {n1:,} staged good-unit spikes, {len(np.unique(one.cluster_id))} "
          f"units, {t.min():.1f}-{t.max():.1f} s  ({time.perf_counter() - t0:.0f}s)", flush=True)

    # --- verify the pooled-12 offset instead of assuming it ---------------------------
    full = KP.load_ksfrozen_pooled(mode=a.mode, good_units_only=True)
    off, n_pooled = int(full.boundaries[si]), int(len(full.spike_times))
    if int(full.sizes[si]) != n1:
        raise SystemExit(f"pooled-12 block of {a.session} has {full.sizes[si]:,} rows, the "
                         f"single-session load has {n1:,}")
    blk = slice(off, off + n1)
    for name in ("cluster_id", "event_rows"):
        if not np.array_equal(getattr(full, name)[blk], getattr(one, name)):
            raise SystemExit(f"pooled-12 {name} differs from the single-session load")
    if not np.all(full.session_idx[blk] == si):
        raise SystemExit("pooled-12 session_idx does not match the session block")
    print(f"pooled-12: {n_pooled:,} rows; {a.session} = rows [{off:,}, {off + n1:,}) -- "
          f"cluster_id and event_rows verified identical", flush=True)

    # --- cut by DURATION, not by spike count ------------------------------------------
    t_lo, t_hi = float(t.min()), float(t.max())
    dur = t_hi - t_lo
    c1 = t_lo + a.fracs[0] * dur
    c2 = t_lo + (a.fracs[0] + a.fracs[1]) * dur
    h = a.gap_s / 2.0
    local = {
        "train": np.flatnonzero(t < c1 - h),
        "val": np.flatnonzero((t >= c1 + h) & (t < c2 - h)),
        "test": np.flatnonzero(t >= c2 + h),
    }
    dropped = n1 - sum(len(v) for v in local.values())
    parts = {b: (local[b] + off).astype(np.int64) for b in BLOCKS}
    for b1, b2 in (("train", "val"), ("val", "test")):
        assert t[local[b1]].max() < t[local[b2]].min(), f"{b1}/{b2} overlap in time"

    units = np.unique(one.cluster_id)
    per_unit = {b: np.array([(one.cluster_id[local[b]] == u).sum() for u in units])
                for b in BLOCKS}
    fp = fingerprint(parts)

    tag = a.out or (f"{a.session}_time_{''.join(str(int(round(f * 100))) for f in a.fracs)}"
                    f"_gap{a.gap_s:g}")
    out = Path(tag) if Path(tag).is_absolute() else HERE.parent / "runs" / "splits" / tag
    out.mkdir(parents=True, exist_ok=True)
    for b in BLOCKS:
        np.save(out / f"{b}_rows.npy", parts[b])
    np.savez(out / "per_unit_counts.npz", cluster_id=units,
             **{b: per_unit[b] for b in BLOCKS})

    man = {
        "created": "make_time_split_al032.py",
        "kind": "contiguous by recording time",
        "session": a.session, "session_index": si, "mode": a.mode, "good_units_only": True,
        "fracs": list(a.fracs), "gap_s_per_cut": a.gap_s,
        "t_first_s": t_lo, "t_last_s": t_hi, "cut1_s": c1, "cut2_s": c2,
        "row_space": "pooled-12 good-unit rows (load_ksfrozen_pooled(), all 12 sessions)",
        "n_pooled": n_pooled, "session_row_offset": off, "n_session": n1,
        "n": {b: int(len(parts[b])) for b in BLOCKS}, "n_dropped_in_gaps": int(dropped),
        "t_range_s": {b: [float(t[local[b]].min()), float(t[local[b]].max())] for b in BLOCKS},
        "n_units": int(len(units)),
        "units_with_zero_spikes": {b: int((per_unit[b] == 0).sum()) for b in BLOCKS},
        "units_with_lt_50_spikes": {b: int((per_unit[b] < 50).sum()) for b in BLOCKS},
        "per_unit_spikes_median": {b: float(np.median(per_unit[b])) for b in BLOCKS},
        "fingerprint": fp,
        "note": "The known corrupt hole of 2019-11-21 (samples 53,070,000-53,190,000, "
                "1769.0-1773.0 s) is absent from the staged rows already.",
        "numpy_version": np.__version__, "python": sys.executable,
    }
    (out / "manifest.json").write_text(json.dumps(man, indent=1))

    for b in BLOCKS:
        r = man["t_range_s"][b]
        print(f"  {b:5s} {man['n'][b]:>10,} spikes  {r[0]:8.1f}-{r[1]:8.1f} s  units with 0 / "
              f"<50 spikes: {man['units_with_zero_spikes'][b]} / "
              f"{man['units_with_lt_50_spikes'][b]}  median/unit {man['per_unit_spikes_median'][b]:.0f}")
    print(f"  dropped in gaps: {dropped:,}\n  fingerprint {fp[:16]}\n-> {out}", flush=True)
    load_split(out, verify_n_pooled=n_pooled)                          # round-trip check


if __name__ == "__main__":
    main()
