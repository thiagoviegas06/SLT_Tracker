"""Multipole (R sources/spike) fit on the POOLED FROZEN-KS recording (multipole Step 4).

Frozen-KS analogue of `slt_track/code/run_multipole.py`. Every model in the SLT repo is a
config of `unified.py`; this wrapper registers the pooled frozen-KS loader in the repo's
`data.LOADERS`, patches VAR to this recording's own target variance, points the config at
the frozen-KS learned dictionary from Step 3, and calls the stock `unified.fit()`
UNMODIFIED. Nothing in the SLT repo is edited.

Why not reuse `slt_track/code/run_multipole.py`: it loads through `al032_data.py`, whose
ROOT is a different detector's spikes (3,876,495 on 2019-11-21 vs the frozen 4,690,624
localized). Those spikes carry no KS cluster ids, so they do not join to the 3367 units.

CPU only. `unified.fit` hardcodes `dev = "cpu"` and accumulates float64 scatter/Cacc there
by design; forcing cuda device-mismatches those reductions. GPU-enabling is a separate
patch and is explicitly out of scope.

`--kernel` MUST match the dictionary's kernel -- asserted below against the dictionary's
own summary, not just trusted.

`fit()` writes the standard multipole state triplet into <out>/<rec_label>/:
    multipole_<cfgtag>.npz   source_pos, source_coeff, source_amp, pos_dominant, omega
    codebook_<cfgtag>.pt, summary_<cfgtag>.json
plus a `ksmpmeta_<cfgtag>.json` sidecar carrying the per-session boundaries, event rows and
cluster ids Step 5 needs to join per-spike output back to the 3367-unit axis.

Usage (CPU):
    python run_ksfrozen_multipole.py --kernel exp --R 4 \
        --dictionary lrn512_ksfrozen_al032_12sess_shankall_allspikes_exp_M8_kmeans
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import ksfrozen_pooled_data as KP              # noqa: E402  (also puts SLT_REPO on sys.path)

NEW_REPO = Path(KP.SLT_REPO)
from spiketensor import data as D              # noqa: E402
from spiketensor import unified as U           # noqa: E402
from spiketensor.fit import load_batch         # noqa: E402

DICT_STORE = NEW_REPO / "zncc/runs/lattice"
DEFAULT_OUT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) / "runs_multipole"


def _min_pair_separation(pos, active):
    """Per-spike minimum pairwise distance between a spike's ACTIVE sources (NaN if <2).

    `unified.fit` does `from spiketensor.unified import _min_pair_separation` at save time,
    but the shipped `unified.py` never defines it -- an upstream bug. We inject this as that
    module attribute so the import resolves WITHOUT editing the repo's file. The field is a
    diagnostic (`validate_multipole_state` does not check it) and this matches
    `_pair_separation`'s Euclidean-distance intent. Same fix as
    `slt_track/code/run_multipole.py`.
    """
    pos = np.asarray(pos, np.float64)
    active = np.asarray(active, bool)
    B, R = active.shape
    out = np.full(B, np.inf, np.float64)
    for i in range(R):
        for j in range(i + 1, R):
            both = active[:, i] & active[:, j]
            if not bool(both.any()):
                continue
            d = np.linalg.norm(pos[:, i] - pos[:, j], axis=1)
            out = np.where(both, np.minimum(out, d), out)
    out[~np.isfinite(out)] = np.nan
    return out.astype(np.float32)


def measure_var(rec, n=20000, seed=0):
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(rec.n_spikes, min(n, rec.n_spikes), replace=False))
    off = rec.channel_offsets().astype(np.float32)
    Y, _ = load_batch(rec, idx, off, "cpu")
    return float((Y.double() ** 2).mean().item())


def rec_label(rec) -> str:
    pop = "good" if rec.good_units_only else "allspikes"
    animal = str(getattr(rec, "animal", "AL032")).lower()
    return f"ksfrozen_{animal}_{len(rec.sessions)}sess_{rec.mode}_{pop}_shank{rec.shank}"


def check_dictionary(dictionary: str, kernel: str):
    """The triplet must exist, and its kernel must be the one we are fitting with."""
    triplet = [DICT_STORE / f"{p}{dictionary}.{e}"
               for p, e in (("pi_", "npz"), ("codebook_", "pt"), ("summary_", "json"))]
    missing = [str(t) for t in triplet if not t.exists()]
    if missing:
        raise SystemExit(
            "learned dictionary not found -- run Step 3 (run_ksfrozen_dict.py) FIRST.\n"
            "  missing: " + "\n           ".join(missing) +
            f"\n  e.g.  python run_ksfrozen_dict.py --kernel {kernel}")
    summ = json.loads((DICT_STORE / f"summary_{dictionary}.json").read_text())
    dk = (summ.get("config") or summ).get("kernel")
    if dk is not None and str(dk) != str(kernel):
        raise SystemExit(f"--kernel {kernel!r} does not match dictionary {dictionary!r} "
                         f"(kernel {dk!r}). The spatial atoms would be misinterpreted.")
    print(f"dictionary OK: {dictionary} (kernel {dk})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dictionary", required=True, help="tag printed by run_ksfrozen_dict.py")
    ap.add_argument("--mode", default="raw")
    ap.add_argument("--all-spikes", dest="good_units_only", action="store_false", default=True,
                    help="fit on every staged ok spike (default: the 3367 good units only)")
    ap.add_argument("--shank", type=int, default=-1, help="-1 = whole probe (default)")
    ap.add_argument("--sessions", nargs="*", default=None)
    # unified.Config axes -- PLAN §6 fixes everything except R and kernel
    ap.add_argument("--R", type=int, required=True, help="sources per spike (ladder: 1,2,4,8)")
    ap.add_argument("--M", type=int, default=16, help="shape-codebook size (PLAN §6: 16)")
    ap.add_argument("--kernel", required=True, help="MUST match the dictionary's kernel")
    ap.add_argument("--shape", choices=["free", "onehot"], default="onehot")
    ap.add_argument("--max-shift", dest="max_shift", type=int, default=10)
    ap.add_argument("--nonneg", action="store_true", default=None)
    ap.add_argument("--no-nonneg", dest="nonneg", action="store_false")
    ap.add_argument("--P", type=int, default=0, help="AP prototypes; >0 forbids --orthonormal")
    ap.add_argument("--cone-deg", dest="cone_deg", type=float, default=35.0)
    ap.add_argument("--orthonormal", action="store_true", default=True)
    ap.add_argument("--no-orthonormal", dest="orthonormal", action="store_false")
    ap.add_argument("--shortlist", type=int, default=24)
    ap.add_argument("--n_fit", type=int, default=40000)
    ap.add_argument("--n_eval", type=int, default=0,
                    help="0 = ALL spikes; required for the per-spike join to the 3367 units")
    ap.add_argument("--outer_iters", type=int, default=12)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--progress", action="store_true")
    args = ap.parse_args()

    if args.n_eval != 0:
        print(f"WARNING: --n_eval {args.n_eval} != 0; the per-spike output will NOT cover "
              f"every spike and Step 5's join to the 3367 units will be incomplete.", flush=True)

    check_dictionary(args.dictionary, args.kernel)

    shank = None if args.shank < 0 else args.shank
    D.LOADERS["ksfrozen"] = lambda: KP.load_ksfrozen_pooled(
        sessions=args.sessions, mode=args.mode,
        good_units_only=args.good_units_only, shank=shank)
    rec = D.load("ksfrozen")
    label = rec_label(rec)
    print(f"pooled: {rec.name}  {rec.n_spikes:,} spikes  shank={rec.shank}  "
          f"sessions={len(rec.sessions)}  good_only={rec.good_units_only}", flush=True)

    var = measure_var(rec)
    print(f"measured VAR = {var:.6e}  (unified default VAR_NP1 was {U.VAR_NP1:.6e})", flush=True)
    U.VAR_NP1 = var                                  # honest nMSE; does not change the fit
    U._min_pair_separation = _min_pair_separation    # supply the helper unified.fit lacks

    cfg = U.Config(
        R=args.R, M=args.M, kernel=args.kernel, max_shift=args.max_shift,
        shape=args.shape, nonneg=args.nonneg, P=args.P, cone_deg=args.cone_deg,
        orthonormal=args.orthonormal, dictionary=args.dictionary, shortlist=args.shortlist,
        n_fit=args.n_fit, n_eval=args.n_eval, outer_iters=args.outer_iters,
        batch=args.batch, seed=args.seed, dataset="ksfrozen",
    )
    cfgtag = cfg.tag()
    out_dir = args.out / label
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"config {cfgtag}  ->  {out_dir}", flush=True)

    summary = U.fit(cfg, out_dir, progress=args.progress)

    # ---- sidecar: everything Step 5 needs to join per-spike rows to the 3367-unit axis ----
    join_path = out_dir / f"ksjoin_{cfgtag}.npz"
    np.savez_compressed(
        join_path,
        session_idx=rec.session_idx, event_rows=rec.event_rows, cluster_id=rec.cluster_id,
        sessions=np.asarray(rec.sessions), boundaries=np.asarray(rec.boundaries, np.int64))
    meta = {
        "rec_label": label, "cfgtag": cfgtag,
        "sessions": rec.sessions, "mode": rec.mode,
        "good_units_only": rec.good_units_only,
        "shank": (None if rec.shank in (None, "all") else int(rec.shank)),
        "sizes": rec.sizes, "boundaries": rec.boundaries, "n_total": int(rec.n_spikes),
        "var": var, "dictionary": args.dictionary,
        "R": args.R, "M": args.M, "kernel": args.kernel, "shape": args.shape,
        "max_shift": args.max_shift, "orthonormal": args.orthonormal, "n_eval": args.n_eval,
        "config": summary.get("config", {}),
        "full_nmse": summary.get("full_nmse"),
        "multipole_npz": str(out_dir / f"multipole_{cfgtag}.npz"),
        "join_npz": str(join_path),
        "dict_pi": str(DICT_STORE / f"pi_{args.dictionary}.npz"),
    }
    (out_dir / f"ksmpmeta_{cfgtag}.json").write_text(json.dumps(meta, indent=2, default=float))
    print(f"wrote ksmpmeta_{cfgtag}.json and ksjoin_{cfgtag}.npz", flush=True)


if __name__ == "__main__":
    main()
