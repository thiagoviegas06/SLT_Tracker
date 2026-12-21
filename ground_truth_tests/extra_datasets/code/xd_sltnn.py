"""Per-spike SLT breakdowns for the extra datasets, for UnitMatch + SLT and pyDANT + SLT (2026-11-06).

Same network and code path as the AL032 SLT parts (al032_NN/code/run_sltnn_al032.py --v4-ckpt): the NN4 checkpoint
al032_NN/runs/scale_s1to12_502030_search_s1/best.pt (fitted on AL032; the 'nnv4_scale_s1to12_502030_search_s1' parts
the AL032 UnitMatch + SLT / pyDANT + SLT runs used), its own dictionary tag and pinned source, sltnn_np2_adapter's
dictionary / encoder geometry / waveform contract. Cross-probe use as for AL031 (load_v4_arm(animal != "AL032"):
per-probe index tables rebuilt for this NP1.0 geometry, every learned weight loaded unchanged). Nothing is re-fit.
Input: the snippets of xd_stage.py (both tests), converted to microvolts (MEArec snippets are already uV; extra-motion
snippets are int16 counts x 2.34375 uV), i.e. the AL032 staged contract (waveform_batch divides by 100, removes DC).
Leave-one-out refits are skipped (diagnostic only, unused by the trackers).
Output next to each snippets.npz: slt_nnv4.npz (source_temporal_atom (n,R) int16, source_weight (n,R), source_amp,
ve) in snippet row order.
usage: python xd_sltnn.py <task> [--device cuda]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
ICLR = Path("/scratch/tjv235/lab_research/fall_2026/ICLR_push")
for p in (ICLR / "al032_NN" / "code", ICLR / "kilosort" / "ks_localization" / "code"):
    sys.path.insert(0, str(p))
import xd_config as C  # noqa: E402
import xd_relabel as XR  # noqa: E402
import ksfrozen_pooled_data as KP  # noqa: E402,F401  (puts spiketensor on the path)
import sltnn_np2_adapter as AD  # noqa: E402
from spiketensor.data import Recording  # noqa: E402

CKPT = ICLR / "al032_NN" / "runs" / "scale_s1to12_502030_search_s1" / "best.pt"
UV_PER_COUNT = 0.6 / 512 / 500 * 1e6


def make_rec(z, t):
    W = z["waveforms"].astype(np.float32)
    if t["kind"] == "extra":
        W = W * np.float32(UV_PER_COUNT)
    ch = np.asarray(z["channel_locations"], np.float64)[:, :2]
    import ks_neighborhood as N
    _, anchors = N.build_neighborhood(ch, "distance")
    n = len(W)
    rec = Recording(name=f"xd_{t['rec']}_{t['part']}", waveforms=W, spike_times=z["spike_times30"].astype(np.int64),
                    spike_channels=z["peak_channel"].astype(np.int64), channel_locations=ch, fs=30000.0,
                    waveform_scale=100.0, mp_xyz=np.zeros((n, 3)), mp_alpha=np.zeros(n),
                    channel_lookup=np.asarray(z["channel_lookup"], np.int32), anchors=anchors.astype(np.float64),
                    has_gt_motion=False, channel_order="distance")
    rec.sessions, rec.mode, rec.good_units_only, rec.shank, rec.animal = [rec.name], "bandpass_cmr", True, "all", "XD"
    return rec


def run(snip, t, device, batch=1024):
    out = snip.parent / "slt_nnv4.npz"
    if out.exists():
        print(f"[slt] exists: {out}"); return
    t0 = time.time()
    z = np.load(snip)
    rec = make_rec(z, t)
    ck = torch.load(str(CKPT), map_location="cpu", weights_only=False)
    dtag = str(ck.get("dictionary_tag") or AD.DICT_TAG)
    mode = str((ck.get("provenance") or {}).get("mode") or "")
    assert mode in ("", "bandpass_cmr"), mode
    his_src = (ck.get("provenance") or {}).get("his_src")
    del ck
    dic = AD.build_np2_dictionary(rec, dtag, device="cpu", verbose=False)
    lookup = AD.resolve_channel_lookup(rec, store=snip.parent / "channel_slot_ids.npy", verbose=False)
    model, cfg, info = AD.load_v4_arm(CKPT, dic, device=device, his_src=his_src, animal="XD", verbose=False)
    geom_all = torch.as_tensor(AD.encoder_geometry(rec.channel_locations, lookup, cfg.geom_mode)).to(device)
    AD.add_nn_to_path()
    from sltnn import amplitude as A  # noqa: E402
    n, R = len(rec.spike_channels), cfg.R
    AMP = np.zeros((n, R), np.float32); ATOM = np.zeros((n, R), np.int16)
    sse_t = y2_t = 0.0
    with torch.no_grad():
        for b0 in range(0, n, batch):
            rows = np.arange(b0, min(b0 + batch, n))
            Y = AD.waveform_batch(rec, rows, device)
            ch = torch.as_tensor(rec.spike_channels[rows], device=device)
            o = model(Y, ch, geom_all[ch])
            cap = A.captured_energy(o["amp"], o["G"], o["rhs"])
            sse_t += float(A.sse_from_captured(Y, cap).double().sum()); y2_t += float((Y.double() ** 2).sum())
            AMP[rows] = o["amp"].cpu().numpy(); ATOM[rows] = o["atom"].cpu().numpy().astype(np.int16)
            if (b0 // batch) % 100 == 0:
                print(f"[slt] {t['rec']} {t['part']} {snip.parent.parent.parent.parent.name}: {rows[-1] + 1:,}/{n:,} "
                      f"({time.time() - t0:.0f}s)", flush=True)
    active = AMP > 0
    dead = ~active.any(1)
    AMP[dead, 0] = 1e-6; active = AMP > 0
    amp = AMP * active
    w = amp / np.maximum(amp.sum(1, keepdims=True), 1e-12)
    atom = np.where(active, ATOM, -1).astype(np.int16)
    ve = 1.0 - sse_t / max(y2_t, 1e-12)
    np.savez_compressed(out, source_temporal_atom=atom, source_weight=w.astype(np.float32), source_amp=amp,
                        ve=np.asarray(ve), R=np.asarray(R), M=np.asarray(cfg.M), ckpt=np.asarray(str(CKPT)),
                        dictionary_tag=np.asarray(dic.tag), model_cfg_json=np.asarray(json.dumps(info, default=str)))
    print(f"[slt] {t['rec']} {t['part']}: {n:,} spikes, VE {ve:.3f}, support {active.sum(1).mean():.2f}/{R} "
          f"({time.time() - t0:.0f}s) -> {out}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", type=int)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    t = C.task(a.task)
    for snip in (C.run_dir(t) / "stage" / "snippets.npz", XR.run_dir(t) / "stage" / "snippets.npz"):
        if snip.exists():
            run(snip, t, a.device)


if __name__ == "__main__":
    main()
