"""Per-session contiguous TIME split over SEVERAL AL032 sessions (training-data scaling arms).

    python code/make_multisession_split_al032.py --sessions 1 2 3 --fracs 0.8 0.1 0.1
    python code/make_multisession_split_al032.py --sessions 1 2 3 4 5 6 7 8 9 --fracs 0.3 0.1 0.6

Each listed session (1-based: 1 = 2019-11-21 ... 12 = 2020-06-03) is cut EXACTLY as
make_time_split_al032.py cuts one session: by duration, fit = first fracs[0], validation =
next fracs[1], test = the rest, `--gap-s` dropped at each cut (half each side). The blocks
of all listed sessions are concatenated. Rows are pooled-12 good-unit rows, so train_nn4_al032
.py and extract_codebook_al032.py read the manifest unchanged, and `load_split()` (imported
from make_time_split_al032.py) verifies the fingerprint.

With fracs 0.3 0.1 0.6 the "test" block is simply the untouched remaining 60% of each session.

Check: `--sessions 1 --fracs 0.8 0.1 0.1` must reproduce runs/splits/
AL032_2019-11-21_time_801010_gap10 row for row (same fingerprint); `--verify-single` runs it.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sltnn_np2_adapter as AD                                        # noqa: E402
from make_time_split_al032 import BLOCKS, fingerprint, load_split     # noqa: E402

REF_SINGLE = HERE.parent / "runs" / "splits" / "AL032_2019-11-21_time_801010_gap10"


def cut(t, fracs, gap_s):
    t_lo, t_hi = float(t.min()), float(t.max())
    dur = t_hi - t_lo
    c1 = t_lo + fracs[0] * dur
    c2 = t_lo + (fracs[0] + fracs[1]) * dur
    h = gap_s / 2.0
    loc = {"train": np.flatnonzero(t < c1 - h),
           "val": np.flatnonzero((t >= c1 + h) & (t < c2 - h)),
           "test": np.flatnonzero(t >= c2 + h)}
    return loc, (t_lo, t_hi, c1, c2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sessions", type=int, nargs="+", required=True)
    ap.add_argument("--fracs", type=float, nargs=3, default=[0.8, 0.1, 0.1])
    ap.add_argument("--gap-s", type=float, default=10.0)
    ap.add_argument("--mode", default="bandpass_cmr", choices=["bandpass_cmr", "raw"])
    ap.add_argument("--animal", default="AL032", choices=["AL032", "AL031"],
                    help="which animal's frozen population to load (default AL032; added 2026-09-30)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--verify-single", action="store_true",
                    help="build --sessions 1 --fracs 0.8 0.1 0.1 in memory and compare with the "
                         "existing single-session split; writes nothing")
    a = ap.parse_args()
    if a.verify_single:
        a.sessions, a.fracs = [1], [0.8, 0.1, 0.1]
    if abs(sum(a.fracs) - 1.0) > 1e-9:
        raise SystemExit(f"--fracs must sum to 1, got {a.fracs}")
    sess = sorted(set(a.sessions))

    sys.path.insert(0, str(AD.KS_CODE))
    import ksfrozen_pooled_data as KP                                  # noqa: E402
    t0 = time.perf_counter()
    full = KP.load_ksfrozen_pooled(mode=a.mode, good_units_only=True, animal=a.animal)
    SESS = KP.ANIMALS[a.animal]["sessions"]
    n_pooled, fs = int(len(full.spike_times)), float(full.fs)
    print(f"pooled-12: {n_pooled:,} rows ({time.perf_counter() - t0:.0f}s)", flush=True)

    parts = {b: [] for b in BLOCKS}
    per_session = []
    for s in sess:
        si = s - 1
        off, n1 = int(full.boundaries[si]), int(full.sizes[si])
        assert np.all(full.session_idx[off:off + n1] == si), f"session {s} rows are not contiguous"
        t = full.spike_times[off:off + n1].astype(np.float64) / fs
        if not np.all(np.diff(t) >= 0):
            raise SystemExit(f"session {s}: spike_times are not ascending")
        loc, (t_lo, t_hi, c1, c2) = cut(t, a.fracs, a.gap_s)
        for b in BLOCKS:
            parts[b].append(loc[b] + off)
        for b1, b2 in (("train", "val"), ("val", "test")):
            assert t[loc[b1]].max() < t[loc[b2]].min(), f"session {s}: {b1}/{b2} overlap"
        per_session.append({"session_1based": s, "session": SESS[si], "row_offset": off,
                            "n_session": n1, "t_first_s": t_lo, "t_last_s": t_hi,
                            "cut1_s": c1, "cut2_s": c2,
                            "n": {b: int(len(loc[b])) for b in BLOCKS},
                            "n_units": int(len(np.unique(full.cluster_id[off:off + n1])))})
        print(f"  session {s:2d} {SESS[si]}: " + "  ".join(f"{b} {len(loc[b]):,}" for b in BLOCKS), flush=True)
    parts = {b: np.concatenate(parts[b]).astype(np.int64) for b in BLOCKS}
    fp = fingerprint(parts)

    if a.verify_single:
        ref = load_split(REF_SINGLE, verify_n_pooled=n_pooled)
        same = all(np.array_equal(parts[b], ref[b]) for b in BLOCKS) and fp == ref["manifest"]["fingerprint"]
        print(f"[verify] single-session reproduction: {'IDENTICAL' if same else 'DIFFERENT'} "
              f"(fingerprint {fp[:16]} vs {ref['manifest']['fingerprint'][:16]})")
        raise SystemExit(0 if same else 1)

    tag = a.out or (f"{a.animal}_s{'-'.join(map(str, sess)) if len(sess) < 4 else f'1to{sess[-1]}' if sess == list(range(1, sess[-1] + 1)) else '-'.join(map(str, sess))}"
                    f"_time_{''.join(str(int(round(f * 100))) for f in a.fracs)}_gap{a.gap_s:g}")
    out = Path(tag) if Path(tag).is_absolute() else HERE.parent / "runs" / "splits" / tag
    if (out / "manifest.json").exists():
        raise SystemExit(f"{out} exists; not overwriting a split")
    out.mkdir(parents=True, exist_ok=True)
    for b in BLOCKS:
        np.save(out / f"{b}_rows.npy", parts[b])
    man = {"created": "make_multisession_split_al032.py", "kind": "contiguous by recording time, per session",
           "sessions_1based": sess, "sessions": [SESS[s - 1] for s in sess], "animal": a.animal,
           "mode": a.mode, "good_units_only": True, "fracs": list(a.fracs), "gap_s_per_cut": a.gap_s,
           "row_space": "pooled-12 good-unit rows (load_ksfrozen_pooled(), all 12 sessions)",
           "n_pooled": n_pooled, "n": {b: int(len(parts[b])) for b in BLOCKS},
           "per_session": per_session, "fingerprint": fp,
           "numpy_version": np.__version__, "python": sys.executable}
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    load_split(out, verify_n_pooled=n_pooled)
    print(f"  total " + "  ".join(f"{b} {man['n'][b]:,}" for b in BLOCKS) + f"\n  fingerprint {fp[:16]}\n-> {out}")


if __name__ == "__main__":
    main()
