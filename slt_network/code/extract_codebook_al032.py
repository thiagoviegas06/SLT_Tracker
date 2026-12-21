"""Extract an M-atom temporal codebook from AL032 with am15577's NN4 (v4) extraction.

    peak-channel trace per spike -> t_ref = median trough -> ZERO-PADDED peak-align
      -> unit-normalise -> split by polarity -> mean each side = phi (2,90), the mothers
      -> spherical k-means on the REAL aligned traces, SEPARATELY per polarity
      -> project each centroid into its mother's cone -> omega (M,90)

WHAT IS OURS AND WHAT IS HIS
----------------------------
The extraction itself is HIS, imported live and unmodified from

    SLT_ICLR_am15577/NN/v4/{v4_init.py, slt_temporal.py, diagnostics.py}

`v4_init.init_temporal` is called directly. We supply only the spikes. That is deliberate:
"use that extraction" means his algorithm, not a reimplementation of it, so the two fixes
that motivate v4 come along for free and cannot drift from his copy --

  * `_peak_align` zero-pads instead of `torch.roll`. The upstream roll WRAPPED, leaving a
    hard seam at sample 14 in every prototype and seeded atom (mean |diff| 7x baseline).
  * atoms are split k_common / k_rare by MEASURED polarity prevalence, not `q mod 2`. His
    session's peak traces run ~24:1 hyperpolarizing, so an even split permanently allocated
    half the codebook to ~4% of the spikes, and `assign` is frozen so it could never recover.

⚠️ HIS v4 IS UNDER ACTIVE DEVELOPMENT (files edited 2026-09-18, arms queued). Importing live
means his edits reach us silently, so every output stamps the sha256 of all three source
files. If a later run's hashes differ from an earlier one's, the extractions are not
comparable -- that is the stamp working, not a bug.

⚠️ NO GEOMETRY IS INVOLVED. `init_temporal` reads only `Y`: peak slot is `abs().amax(2)
.argmax(1)`, an argmax over slot VALUES. So it is invariant to the 10-slot ordering and the
§5 channel-lookup hazard does not reach this artifact. We do not load a dictionary, an
anchor_shift, or his SpikeSet.

⚠️ MODE IS bandpass_cmr, DELIBERATELY, AND THIS IS THE SECOND DOCUMENTED EXCEPTION TO THE
RAW DEFAULT. User decision 2026-09-18. Two reasons, both about comparability: his np1_raw /
c45 extractions ran on bandpass 300-6000 + CMR (his "raw" means not-TPCA, not unfiltered),
and our own tensor baseline `uo_exp_M16_R4_s10_P2c35` is M=16 on bandpass_cmr -- which is
the only object this codebook can be read against. Our true raw carries ~76x the
per-channel DC sd (358 uV vs 4.7), and while `Y - Y.mean(-1)` removes a constant offset it
does not remove slow within-window shoulders, which would move both `t_ref` and the k-means
partition. Pass `--mode raw` to extract the other arm; nothing here forbids it.

⚠️ THE SAMPLE IS DRAWN ACROSS ALL 12 SESSIONS, NOT OFF THE FRONT OF THE POOL. His loader
iterates one session, so taking the first `cap` spikes is a uniform sample there. Our pooled
rows are in SESSION ORDER, so the same code would have fit the codebook on session 1 alone.
We draw a seeded uniform subsample over all 49.4M pooled rows, read it sorted for memmap
locality, then shuffle in RAM -- because `init_temporal` itself caps `measure_t_ref` at the
first 20k spikes it sees.

TIME SPLIT (2026-09-27, NEXT_MODEL_ACTION.md). `--split-dir <manifest> --split-block train`
draws the `--cap` sample from that block's pooled-12 rows only, e.g. the first 80% of
2019-11-21. `--sessions` is then ignored: split rows are pooled-12 rows, so all 12 sessions
are loaded and the manifest's pool size is verified. The source now defaults to the pinned
copy `vendor/nn4_v4_43c256bc4b42/` (`--his-src` to override); its v4_init.py, slt_temporal.py
and diagnostics.py hash-match the files the deployed codebook was extracted with.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import sltnn_np2_adapter as AD                                        # noqa: E402

V4 = AD.SLT_ICLR / "NN" / "v4"                  # his LIVE tree (drifts)
VENDOR = HERE.parent / "vendor" / "nn4_v4_43c256bc4b42"
KS_CODE = AD.KS_CODE


def _sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_his_extraction(src: Path = VENDOR):
    """Import his v4 extraction read-only. Returns (init_temporal, codebook_report, hashes).

    His v4 dir carries `sltnn -> ../v3/exp/sltnn`, so putting the dir on sys.path makes
    `slt_temporal`, `diagnostics` and `sltnn.data` importable. All three are pure
    numpy/torch; none imports a `spiketensor`, so OUR fork stays the only one loaded
    (adapter docstring: the two forks cannot coexist in one interpreter).
    """
    src = Path(src).resolve()
    if not (src / "v4_init.py").is_file():
        raise SystemExit(f"his v4 source not found: {src}")
    sys.path.insert(0, str(src))
    import v4_init, diagnostics, slt_temporal                         # noqa: E402,E401
    for mod in (v4_init, diagnostics, slt_temporal):
        if src not in Path(mod.__file__).resolve().parents:
            raise SystemExit(f"{mod.__name__} imported from {mod.__file__}, not from {src}")
    hashes = {f: _sha256(src / f) for f in
              ("v4_init.py", "slt_temporal.py", "diagnostics.py", "sltnn/data.py")}
    return v4_init.init_temporal, diagnostics.codebook_report, hashes


class RamBatches:
    """Re-iterable (Y, None, None) batches from an in-RAM tensor.

    `init_temporal` walks the loader TWICE (measure_t_ref, then peak_traces), so this has to
    be re-iterable, not a generator. It also caps the first pass at 20k spikes, which is why
    the rows are shuffled before they get here.
    """

    def __init__(self, Y: torch.Tensor, batch: int):
        self.Y, self.batch = Y, batch

    def __iter__(self):
        for i in range(0, len(self.Y), self.batch):
            yield self.Y[i:i + self.batch], None, None


def draw_sample(rec, cap: int, seed: int, read_chunk: int, verbose: bool = True,
                candidates: np.ndarray | None = None):
    """`cap` pooled rows drawn uniformly over ALL sessions (or over `candidates`, a sorted
    array of pooled rows such as a split block), on the SLT array contract.

    Returned rows are SHUFFLED. They are read sorted (memmap locality) and permuted after,
    so both of `init_temporal`'s passes see a well-mixed sample.
    """
    n = int(rec.waveforms.shape[0])
    rng = np.random.default_rng(seed)
    if candidates is None:
        take = min(cap, n) if cap else n
        rows = np.sort(rng.choice(n, size=take, replace=False)) if take < n else np.arange(n)
    else:
        m = len(candidates)
        take = min(cap, m) if cap else m
        rows = (np.sort(rng.choice(candidates, size=take, replace=False)) if take < m
                else np.asarray(candidates))

    Y = torch.empty((len(rows), 10, 90), dtype=torch.float32)
    for i in range(0, len(rows), read_chunk):
        sl = rows[i:i + read_chunk]
        Y[i:i + len(sl)] = AD.waveform_batch(rec, sl, "cpu")   # /100.0 then per-chan DC
        if verbose and (i // read_chunk) % 10 == 0:
            print(f"  read {min(i + len(sl), len(rows)):,}/{len(rows):,}", flush=True)

    perm = torch.from_numpy(rng.permutation(len(rows)))
    per_sess = np.bincount(rec.session_idx[rows], minlength=len(rec.sessions)).tolist()
    return Y[perm], rows[perm.numpy()], per_sess


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    # ⚠️ bandpass_cmr, not raw -- the module docstring records why. Do not "fix" this back
    # to the project default without reading it; raw is a different arm, not a correction.
    ap.add_argument("--animal", default="AL032", choices=["AL032", "AL031"],
                    help="which animal's frozen population to load (default AL032; added 2026-09-30)")
    ap.add_argument("--mode", default="bandpass_cmr", choices=["bandpass_cmr", "raw"],
                    help="preprocessing arm (default bandpass_cmr -- see module docstring)")
    ap.add_argument("--sessions", nargs="*", default=None,
                    help="default: all 12, chronological")
    ap.add_argument("--M", type=int, default=16)
    # 11/5 is his 44/20 scaled to M=16. `assign` is frozen for the life of the codebook, so
    # this split is permanent; the COMMON polarity is measured, never assumed.
    ap.add_argument("--k-common", type=int, default=11)
    ap.add_argument("--k-rare", type=int, default=5)
    ap.add_argument("--cone-deg", type=float, default=35.0,
                    help="35 matches P2c35 in both his reference fit and our tensor M16 run")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cap", type=int, default=200_000,
                    help="spikes to fit on; 200k matches his runs. ~3.6 kB each in RAM.")
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--read-chunk", type=int, default=8192)
    ap.add_argument("--all-spikes", action="store_true",
                    help="drop the frozen 3367-good-unit restriction (PLAN sec 8: do not "
                         "use for anything that will be compared against a frozen-pop run)")
    ap.add_argument("--out", default=None, help="default runs/codebook_<mode>_M<M>_c<cone>")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--his-src", default=str(VENDOR))
    ap.add_argument("--split-dir", default=None,
                    help="make_time_split_al032.py manifest; sample only --split-block rows")
    ap.add_argument("--split-block", default="train", choices=("train", "val", "test"))
    a = ap.parse_args()

    if a.k_common + a.k_rare != a.M:
        raise SystemExit(f"--k-common {a.k_common} + --k-rare {a.k_rare} != --M {a.M}")

    init_temporal, codebook_report, hashes = load_his_extraction(Path(a.his_src))
    print("his v4 extraction, sha256:")
    for f, h in hashes.items():
        print(f"  {f:18s} {h[:16]}")

    sys.path.insert(0, str(KS_CODE))
    import ksfrozen_pooled_data as KP

    split = None
    if a.split_dir:
        if a.all_spikes:
            raise SystemExit("--split-dir rows are good-unit rows; drop --all-spikes")
        a.sessions = None                     # split rows are pooled-12 rows
    rec = KP.load_ksfrozen_pooled(sessions=a.sessions, mode=a.mode,
                                  good_units_only=not a.all_spikes, animal=a.animal)
    n_pool = int(rec.waveforms.shape[0])
    if a.split_dir:
        from make_time_split_al032 import load_split                      # noqa: E402
        split = load_split(a.split_dir, verify_n_pooled=n_pool)
        print(f"split {split['manifest'].get('session') or '+'.join(split['manifest'].get('sessions', []))} fp "
              f"{split['manifest']['fingerprint'][:16]}: sampling the "
              f"{a.split_block!r} block ({len(split[a.split_block]):,} rows)", flush=True)
    print(f"\npooled: {rec.name}\n  {n_pool:,} spikes over {len(rec.sessions)} sessions, "
          f"mode={a.mode}", flush=True)

    print(f"\ndrawing {min(a.cap, n_pool):,} spikes (seeded uniform over " + (f"the {a.split_block} block)" if split else "ALL sessions)"),
          flush=True)
    Y, rows, per_sess = draw_sample(rec, a.cap, a.seed, a.read_chunk,
                                    candidates=(split[a.split_block] if split else None))
    print("  per-session: " + " ".join(f"{c:,}" for c in per_sess), flush=True)

    loader = RamBatches(Y, a.batch)
    print(f"\ninit_temporal: M={a.M} ({a.k_common} common / {a.k_rare} rare), "
          f"cone {a.cone_deg} deg, seed {a.seed}", flush=True)
    om, phi, assign, t_ref, meta = init_temporal(
        loader, a.M, a.cone_deg, a.seed, a.device,
        cap=None, k_common=a.k_common, k_rare=a.k_rare)      # cap=None: already subsampled

    rep = codebook_report(om, phi, cos_max=float(np.cos(np.radians(a.cone_deg))),
                          assign=assign)

    tag = a.out or f"codebook_{a.mode}_M{a.M}_c{int(a.cone_deg)}"
    out = HERE.parent / "runs" / tag if not Path(tag).is_absolute() else Path(tag)
    out.mkdir(parents=True, exist_ok=True)

    prov = {
        "created": "extract_codebook_al032.py",
        "source": "am15577 NN/v4 init_temporal, imported unmodified",
        "source_sha256": hashes,
        "mode": a.mode, "sessions": list(rec.sessions), "n_pooled": n_pool,
        "n_fit": int(len(Y)), "per_session_fit": per_sess,
        "good_units_only": bool(not a.all_spikes),
        "M": a.M, "k_common": a.k_common, "k_rare": a.k_rare,
        "cone_deg": a.cone_deg, "seed": a.seed, "t_ref": int(t_ref),
        "numpy_version": np.__version__, "torch_version": torch.__version__,
        "python": sys.executable,
        "his_src": str(Path(a.his_src).resolve()),
        "split_dir": (str(Path(a.split_dir).resolve()) if split else None),
        "split_fingerprint": (split["manifest"]["fingerprint"] if split else None),
        "split_block": (a.split_block if split else None),
        **meta,
    }

    # his schema, so his v4_train.py --init can read it unchanged
    torch.save({"omega": om, "phi": phi, "assign": assign, "t_ref": t_ref,
                "cone_deg": a.cone_deg, "seed": a.seed, **meta, "provenance": prov},
               out / "temporal_init.pt")
    # ours, for the tensor/SLT side which reads npz
    np.savez(out / "codebook.npz",
             omega=om.numpy().astype(np.float32), phi=phi.numpy().astype(np.float32),
             assign=assign.numpy().astype(np.int64), t_ref=np.int64(t_ref),
             cone_deg=np.float32(a.cone_deg), fit_rows=rows.astype(np.int64),
             provenance_json=np.asarray(json.dumps(prov, sort_keys=True, default=str)))
    (out / "codebook.json").write_text(json.dumps({**prov, **rep}, indent=1, default=str))

    print(f"\nt_ref {t_ref} · pools +{meta['n_pool'][0]:,} / -{meta['n_pool'][1]:,} · "
          f"common = {meta['common_polarity']} · atoms per mother {meta['k_per_mother']}")
    print(f"eff_rank {rep['eff_rank']:.2f}/{a.M} · compound {rep['n_compound']} · "
          f"near-dup pairs {rep['n_near_duplicate_pairs']} · "
          f"mean|cos| {rep['mean_abs_cos']:.3f} · "
          f"cone-clamped {rep.get('cone_clamped_frac', float('nan')):.3f}")
    print(f"\nwrote {out}/  (temporal_init.pt · codebook.npz · codebook.json)")


if __name__ == "__main__":
    main()
