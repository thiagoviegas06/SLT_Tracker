#!/usr/bin/env python3
"""Localize our frozen-KS AL032 spikes with one of am15577's SLT-NN v3 ablation arms.

Writes `mpart_<cfgtag>_<k>of<N>.npz` in the SAME schema as `eval_ksfrozen_chunk.py`, so
`multipole_parts.PartSet`, `join_multipole_to_units.py`, `cache_session_atom_maps.py` and
every plot script read it with no changes.

    python run_sltnn_al032.py --arm ref_s1 --chunk 0 --n-chunks 12
    python run_sltnn_al032.py --arm e6_centroid_s1 --limit 200000 --chunk 0 --n-chunks 12

⚠️ TRANSFER, NOT A RE-FIT. Every weight, the 512-site dictionary and the 64-row codebook are
his, trained on single-shank NP1.0 (`dataset1_p1`). Only the geometry-dependent tensors are
rebuilt for NP2.0 -- see `sltnn_np2_adapter` for what that means and what it does not fix.
The run log prints the geometry shift; read it before reading the numbers.

⚠️ `--arm ref_s1` is the ablation REFERENCE, not the best arm. `NN/v3/exp/RESULTS.md` finds
centroid frame better by +0.029 bar_r (`e6_centroid_s1`) and integer lag better by +0.030
dom_r (`e2_intlag_s1`), every arm is n=1, and seed variance dominates the head sweep. Do not
select on VE: corr(VE, barycentric drift) = -0.544 over his 32 scored arms.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
KS_CODE = Path("/scratch/tjv235/lab_research/fall_2026/ICLR_push/kilosort/ks_localization/code")
for _p in (_HERE, KS_CODE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import ksfrozen_pooled_data as KP                                     # noqa: E402
import run_ksfrozen_multipole as RM                                   # noqa: E402
import sltnn_np2_adapter as AD                                        # noqa: E402

# Own output root. Deliberately NOT ks_localization/runs_multipole: these are transferred-NN
# localizations, not tensor-SLT ones, and must never be mistaken for a Step-4 arm.
DEFAULT_OUT = _HERE.parent / "runs"
ARMS_ROOT = AD.SLT_ICLR / "NN" / "v3" / "exp" / "runs"


def resolve_ckpt(arm: str, which: str = "best.pt") -> Path:
    """`ref_s1` -> runs/ref_s1/best.pt; an explicit path is passed through."""
    p = Path(arm)
    if p.exists() and p.is_file():
        return p
    cand = ARMS_ROOT / arm / which
    if not cand.exists():
        avail = sorted(d.name for d in ARMS_ROOT.iterdir() if (d / which).exists()) \
            if ARMS_ROOT.exists() else []
        raise SystemExit(f"no checkpoint at {cand}\n  available arms: {', '.join(avail)}")
    return cand


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default=None, help="arm name under NN/v3/exp/runs, or a .pt path")
    # ⚠️ The v4 path relocalizes with one of OUR NN4 checkpoints instead of one of his
    # trained v3 arms. Everything downstream -- NNLS, the schema, PartSet compatibility --
    # is shared, because V4Net is v3's architecture with a swappable Omega and returns the
    # same keys. Only the model/dictionary/Omega setup differs. PLAN §12.8.
    ap.add_argument("--v4-ckpt", dest="v4_ckpt", default=None,
                    help="relocalize with an NN4 checkpoint (train_nn4_al032.py ckpt.pt) "
                         "instead of a v3 arm; mutually exclusive with --arm")
    ap.add_argument("--dict-tag", dest="dict_tag", default=None,
                    help="spatial dictionary; v4 default comes from the checkpoint")
    ap.add_argument("--which", default="best.pt", help="best.pt (default) | last.pt | step*.pt")
    ap.add_argument("--chunk", type=int, default=None)
    ap.add_argument("--n-chunks", dest="n_chunks", type=int, default=None)
    ap.add_argument("--sessions", nargs="*", default=None)
    ap.add_argument("--animal", default="AL032", choices=["AL032", "AL031", "AL036"],
                    help="which animal's frozen population to load (default AL032; added 2026-09-30)")
    ap.add_argument("--mode", default="bandpass_cmr",
                    help="staged preprocessing arm. ⚠️ THIS ARM IS A DELIBERATE EXCEPTION to "
                         "the project-wide raw default (2026-09-18). His network was trained "
                         "on bandpass 300-6000 + global median CMR -- his 'raw' tag means "
                         "'not TPCA-denoised', NOT 'unfiltered' (sltnn/data.py; measured "
                         "per-channel DC sd: his 1.48 uV, our bandpass_cmr 4.68 uV, our raw "
                         "358 uV). Matching his input is the point of a transfer arm. "
                         "See AL032_NN_PLAN.md sec 9.2.")
    ap.add_argument("--all-spikes", dest="good_units_only", action="store_false", default=True)
    ap.add_argument("--shank", type=int, default=-1, help="-1 = whole probe")
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--nnls-sweeps", dest="nnls_sweeps", type=int, default=None,
                    help="override the checkpoint's 12. His ms_score needs 60 before the "
                         "leave-one-out gain statistic is above its own solver noise.")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--tag", default=None, help="cfgtag override (default nnv3_<arm>)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--limit", type=int, default=0, help="SMOKE: stop after N spikes")
    ap.add_argument("--no-loo", dest="loo", action="store_false", default=True,
                    help="skip the leave-one-out refit. It is R extra NNLS solves per batch "
                         "and dominates runtime; leaving it out zeroes `leaveout_delta`, "
                         "which his ms_score significance test needs.")
    ap.add_argument("--progress", action="store_true")
    ap.add_argument("--his-src", dest="his_src", default=None,
                    help="pinned NN4 source dir for --v4-ckpt. Default: the checkpoint's own "
                         "provenance['his_src'] if it records one, else his LIVE tree")
    ap.add_argument("--live-his", dest="live_his", action="store_true",
                    help="force his LIVE tree even if the checkpoint records a pinned source")
    args = ap.parse_args()

    if args.chunk is None or args.n_chunks is None:
        raise SystemExit("give --chunk and --n-chunks")
    if not (0 <= args.chunk < args.n_chunks):
        raise SystemExit(f"--chunk {args.chunk} out of range for --n-chunks {args.n_chunks}")

    t0 = time.perf_counter()
    if bool(args.arm) == bool(args.v4_ckpt):
        raise SystemExit("give exactly one of --arm (v3 transfer) or --v4-ckpt (NN4 refit)")
    is_v4 = bool(args.v4_ckpt)
    if is_v4:
        ckpt = Path(args.v4_ckpt)
        if not ckpt.exists():
            raise SystemExit(f"no such checkpoint: {ckpt}")
        arm_name = ckpt.parent.name
        cfgtag = args.tag or f"nnv4_{arm_name}"
    else:
        ckpt = resolve_ckpt(args.arm, args.which)
        arm_name = Path(args.arm).parent.name if Path(args.arm).is_file() else args.arm
        cfgtag = args.tag or f"nnv3_{arm_name}"

    # ---- pooled recording ------------------------------------------------------
    shank = None if args.shank < 0 else args.shank
    rec = KP.load_ksfrozen_pooled(sessions=args.sessions, mode=args.mode,
                                  good_units_only=args.good_units_only, shank=shank,
                                  animal=args.animal)
    label = RM.rec_label(rec)
    print(f"pooled: {rec.name}  {rec.n_spikes:,} spikes  shank={rec.shank}  "
          f"sessions={len(rec.sessions)}  good_only={rec.good_units_only}", flush=True)

    # ---- the three probe-dependent tensors -------------------------------------
    if is_v4:
        # The dictionary must be the one the network was TRAINED against -- `pos = cpos[idn]`
        # is a one-hot into it, so a different one re-labels every source. load_v4_arm
        # asserts the tag; default it from the checkpoint so the common case cannot be got
        # wrong. No reference-Omega / anchor_shift check here: an NN4 checkpoint carries OUR
        # Omega, fitted on AL032, so there is no transfer to police (§12.8).
        _ck = torch.load(str(ckpt), map_location="cpu", weights_only=False)
        dtag = args.dict_tag or str(_ck.get("dictionary_tag") or AD.DICT_TAG)
        # ⚠️ The preprocessing arm is NOT a free choice either. theta_NN was fitted on one
        # input distribution and "raw" vs "bandpass_cmr" differ by ~76x in per-channel DC sd
        # on this animal (§9.2), so relocalizing under the other mode silently evaluates the
        # weights off-distribution -- and, because pooled row indices do not align across
        # modes, the result cannot even be joined back on `spike_index`. Refuse instead.
        _ck_mode = str((_ck.get("provenance") or {}).get("mode") or "")
        if _ck_mode and _ck_mode != args.mode:
            raise SystemExit(
                f"checkpoint was trained on mode={_ck_mode!r} but --mode is {args.mode!r}. "
                f"Relocalize under the training mode, or pass --mode {_ck_mode} explicitly.")
        # The source the weights were TRAINED with (train_nn4_al032.py --his-src records it).
        # His live tree has drifted from it at least twice, so default to the recorded one.
        his_src = None if args.live_his else (
            args.his_src or (_ck.get("provenance") or {}).get("his_src"))
        if his_src and not Path(his_src).is_dir():
            raise SystemExit(f"pinned NN4 source not found: {his_src}")
        print(f"NN4 source: {his_src or 'LIVE (no pinned source recorded)'}", flush=True)
        del _ck
        dic = AD.build_np2_dictionary(rec, dtag, device="cpu")
        lookup = AD.resolve_channel_lookup(rec)
        geo = AD.geometry_report(rec.channel_locations, lookup)
        model, cfg, info = AD.load_v4_arm(ckpt, dic, device=args.device,
                                          nnls_sweeps=args.nnls_sweeps, his_src=his_src,
                                          animal=args.animal)
    else:
        omega, ash_ref = AD.load_omega_and_shift()
        dic = AD.build_np2_dictionary(rec, args.dict_tag or AD.DICT_TAG, device="cpu")
        if not np.allclose(np.asarray(dic.anchor_shift), ash_ref, atol=1e-5):
            raise SystemExit("anchor_shift from the dictionary differs from the reference "
                             "fit's; the two were expected to be the same (both ~0) -- "
                             "stopping")
        # the stored lookup is the authority; see AD.resolve_channel_lookup
        lookup = AD.resolve_channel_lookup(rec)
        geo = AD.geometry_report(rec.channel_locations, lookup)

        model, cfg, info = AD.load_arm(ckpt, dic, omega, device=args.device,
                                       nnls_sweeps=args.nnls_sweeps)
    geom_all = torch.as_tensor(
        AD.encoder_geometry(rec.channel_locations, lookup, cfg.geom_mode)
    ).to(args.device)

    # nMSE on the same scale as every other run in this tree (run_ksfrozen_multipole's
    # VAR patch), so a NN chunk is directly comparable with a tensor chunk.
    var = RM.measure_var(rec)
    print(f"measured VAR = {var:.6e}", flush=True)

    # ---- this chunk's rows -----------------------------------------------------
    edges = np.linspace(0, rec.n_spikes, args.n_chunks + 1).astype(np.int64)
    start, stop = int(edges[args.chunk]), int(edges[args.chunk + 1])
    if args.limit:
        stop = min(stop, start + args.limit)
        print(f"  --limit {args.limit}: rows {start:,}..{stop:,} (SMOKE)", flush=True)
    eval_idx = np.arange(start, stop, dtype=np.int64)
    n, R, M, C, T = len(eval_idx), cfg.R, cfg.M, cfg.C, cfg.T
    print(f"chunk {args.chunk}/{args.n_chunks}: rows {start:,}..{stop:,}  "
          f"{n:,} spikes  device {args.device}", flush=True)

    IDN = np.zeros((n, R), np.int32)
    AMP = np.zeros((n, R), np.float32)
    TAU = np.zeros((n, R), np.float32)
    ATOM = np.zeros((n, R), np.int16)
    LOO = np.zeros((n, R), np.float32)
    CAP = np.zeros(n, np.float32)
    SSE = np.zeros(n, np.float32)
    COND = np.zeros(n, np.float32)
    tot_sse = tot_y2 = 0.0

    AD.add_nn_to_path()
    from sltnn import amplitude as A                                    # noqa: E402

    with torch.no_grad():
        for b0 in range(0, n, args.batch):
            rows = eval_idx[b0:b0 + args.batch]
            Y = AD.waveform_batch(rec, rows, args.device)
            ch = torch.as_tensor(rec.spike_channels[rows].astype(np.int64),
                                 device=args.device)
            o = model(Y, ch, geom_all[ch])

            G, rhs, amp = o["G"], o["rhs"], o["amp"]
            cap = A.captured_energy(amp, G, rhs)
            sse = A.sse_from_captured(Y, cap)
            sl = slice(b0, b0 + len(rows))
            CAP[sl] = cap.cpu().numpy()
            SSE[sl] = sse.cpu().numpy()
            tot_sse += float(sse.double().sum())
            tot_y2 += float((Y.double() ** 2).sum())

            if args.loo:        # true leave-one-out WITH refit (his export's statistic)
                for r in range(R):
                    keep = torch.ones(R, device=args.device, dtype=torch.bool)
                    keep[r] = False
                    Gk, rk = G[:, keep][:, :, keep], rhs[:, keep]
                    ak = A.nnls(Gk, rk, sweeps=cfg.nnls_sweeps)
                    LOO[sl, r] = (cap - A.captured_energy(ak, Gk, rk)).cpu().numpy()

            Gm = A.masked_gram(G, amp > 0)
            ev = torch.linalg.eigvalsh(0.5 * (Gm + Gm.transpose(1, 2)))
            COND[sl] = (ev[:, -1] / ev[:, 0].clamp_min(1e-9)).cpu().numpy()

            IDN[sl] = o["idx_n"].cpu().numpy()
            AMP[sl] = amp.cpu().numpy()
            TAU[sl] = o["tau"].cpu().numpy()
            ATOM[sl] = o["atom"].cpu().numpy().astype(np.int16)
            if args.progress and (b0 // args.batch) % 200 == 0:
                print(f"    {min(b0 + args.batch, n):,}/{n:,} "
                      f"{time.perf_counter() - t0:.0f}s", flush=True)

    # ---- assemble the mpart schema ---------------------------------------------
    # v3 always emits R slots; a slot is INACTIVE where its non-negative amplitude solved
    # to zero. That is the same convention `unified.evaluate` uses, so support_size,
    # source_index == -1 and the barycentre all mean what they mean elsewhere.
    active = AMP > 0
    dead = ~active.any(1)
    if dead.any():
        # his export's slot-0 exemption, so every spike carries a position
        AMP[dead, 0] = 1e-6
        active = AMP > 0
        print(f"  {int(dead.sum()):,} spikes had no positive amplitude; slot 0 exempted",
              flush=True)

    src = IDN.astype(np.int32).copy()
    src[~active] = -1
    pos = dic.source_positions(src, rec.spike_channels[eval_idx], rec.anchors)
    amp = AMP * active
    tot = amp.sum(1, keepdims=True)
    w = amp / np.maximum(tot, 1e-12)
    dom = np.take_along_axis(pos, np.argmax(amp, 1)[:, None, None].repeat(3, 2), 1)[:, 0]
    bary = (np.where(active[:, :, None], np.nan_to_num(pos), 0.0) * w[:, :, None]).sum(1)

    coeff = np.zeros((n, R, M), np.float32)
    ii, rr = np.nonzero(active)
    coeff[ii, rr, ATOM[ii, rr].astype(np.int64)] = amp[ii, rr]

    nmse = tot_sse / (n * C * T) / var
    ve = 1.0 - tot_sse / max(tot_y2, 1e-12)

    state = {
        "spike_index": eval_idx.astype(np.int64),
        "source_index": src,
        "source_pos": pos.astype(np.float32),
        "source_coeff": coeff,
        "source_amp": amp.astype(np.float32),
        "source_weight": w.astype(np.float32),
        "support_size": active.sum(1).astype(np.int32),
        "condition": COND.astype(np.float32),
        "leaveout_delta": LOO.astype(np.float32),
        "leaveout_valid": np.asarray(bool(args.loo)),
        "captured": CAP.astype(np.float32),
        "sse": SSE.astype(np.float32),
        "pos_dominant": dom.astype(np.float32),
        "pos_barycenter": bary.astype(np.float32),
        "source_temporal_atom": ATOM.astype(np.int16),
        # ⚠️ v3's lag is continuous and up to +-45; int16 is the reference schema, so the
        # float is carried alongside. Analyse source_shift_float.
        "source_shift": np.round(TAU).astype(np.int16),
        "source_shift_float": TAU.astype(np.float32),
        "pair_separation": RM._min_pair_separation(pos, active).astype(np.float32),
        # chunk bookkeeping -- same names PartSet reads
        "chunk": np.asarray(args.chunk), "n_chunks": np.asarray(args.n_chunks),
        "start": np.asarray(start), "stop": np.asarray(stop),
        "n_total": np.asarray(rec.n_spikes),
        "cfgtag": np.asarray(cfgtag), "R": np.asarray(R), "M": np.asarray(M),
        "kernel": np.asarray(str(dic.metadata.get("kernel", ""))),
        "dictionary_tag": np.asarray(dic.tag),
        "dictionary_fingerprint": np.asarray(dic.fingerprint()),
        "nmse_chunk": np.asarray(float(nmse)),
        "ve_chunk": np.asarray(float(ve)),
        "var": np.asarray(var),
        # provenance: this is a TRANSFERRED network, and the log must say so
        "model": np.asarray(f"sltnn_v4:{arm_name}" if is_v4
                             else f"sltnn_v3:{arm_name}"),
        "model_ckpt": np.asarray(str(ckpt)),
        "model_cfg_json": np.asarray(json.dumps(info, sort_keys=True, default=str)),
        "geometry_json": np.asarray(json.dumps(geo, sort_keys=True)),
        "numpy_version": np.asarray(np.__version__),
        "channel_lookup_sha256": np.asarray(
            __import__("hashlib").sha256(
                np.ascontiguousarray(lookup, np.int64).view(np.uint8)).hexdigest()),
        "args_json": np.asarray(json.dumps({k: v for k, v in vars(args).items()
                                            if not isinstance(v, Path)},
                                           sort_keys=True, default=str)),
    }

    out_dir = args.out / label / f"parts_{cfgtag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    part = out_dir / f"mpart_{cfgtag}_{args.chunk:03d}of{args.n_chunks:03d}.npz"
    np.savez_compressed(part, **state)
    print(f"\nnMSE(chunk) {nmse:.5f}  VE {ve:.5f}  "
          f"support_mean {float(state['support_size'].mean()):.2f}/{R}  "
          f"{time.perf_counter() - t0:.0f}s", flush=True)
    print(f"wrote {part}", flush=True)


if __name__ == "__main__":
    main()
