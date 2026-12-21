"""Relabelled test: SLT inputs for UnitMatch + SLT and pyDANT + SLT.

The relabelled units ARE the original good units, so their per-spike SLT fits exist directly (network
nnv4_scale_s1to12_502030_search_s1, the same one hs_tracker_inputs.py uses). Per day: split each unit's SLT spikes
at the recording midpoint (h1 / h2); within each half, CV 0 / 1 = first / second half of its SLT spikes in time
(= quarters, like the waveforms).
Writes relabel/slt/<day>.npz (UnitMatch, unit order = relabel/dant_input/<day>/units.csv = UnitMatch order) and
relabel/dant_input/<day>/SLT_similarity_matrix_wgtsqrt_fisherz.npy, plus relabel/dant_settings/slt_<day>.json.
usage: python rl_slt.py [days...]
"""
from __future__ import annotations

import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import hs_config as C  # noqa: E402

ROOT = "/scratch/tjv235/lab_research/fall_2026/ICLR_push"
sys.path.insert(0, f"{ROOT}/kilosort/ks_localization/code")
sys.path.insert(0, f"{ROOT}/al032_NN/code")
import ksfrozen_pooled_data as KP  # noqa: E402
from export_dominant_matrices import fisher_matrix  # noqa: E402

NET = "nnv4_scale_s1to12_502030_search_s1"   # AL032's network applied cross-animal (AL036 never seen) (as hs_tracker_inputs.py)
PARTS = f"{ROOT}/al036_NN/runs/ksfrozen_al036_15sess_bandpass_cmr_good_shankall/parts_{NET}"
JOIN = f"{ROOT}/al036_NN/runs/ksfrozen_al036_15sess_bandpass_cmr_good_shankall/ksjoin_al036_15sess_good.npz"  # AL036
RL = C.ROOT / "relabel"
M = 16


def main(days):
    J = np.load(JOIN, allow_pickle=True)
    jsess = [str(s) for s in J["sessions"]]
    n_rows = int(J["session_idx"].shape[0])
    gu = np.full(n_rows, -1, np.int64); cvr = np.zeros(n_rows, np.int8)
    units, g0 = {}, 0
    for day in days:
        s = f"{C.ANIMAL}_{day}"
        U = pd.read_csv(RL / "dant_input" / day / "units.csv"); units[day] = (U, g0)
        rec = KP.load_ksfrozen_pooled(sessions=[s], mode="bandpass_cmr", good_units_only=True, animal=C.ANIMAL)
        si = jsess.index(s); a, b = int(J["boundaries"][si]), int(J["boundaries"][si + 1])
        jev = J["event_rows"][a:b].astype(np.int64); o = np.argsort(jev)
        ev = np.asarray(rec.event_rows, np.int64)
        pos = np.clip(np.searchsorted(jev[o], ev), 0, len(jev) - 1)
        hit = jev[o][pos] == ev
        prow = np.where(hit, a + o[pos], -1)
        mid = C.window(s, "h2")[0]
        t = np.asarray(rec.spike_times, np.int64); cl = np.asarray(rec.cluster_id, np.int64)
        for r in U.itertuples():
            m = (cl == r.orig_cluster) & (prow >= 0) & ((t >= mid) if r.half == "h2" else (t < mid))
            rows = prow[m][np.argsort(t[m], kind="stable")]
            gu[rows] = g0 + r.dant_index; cvr[rows[(len(rows) + 1) // 2:]] = 1
        g0 += len(U)
        print(f"[rl-slt] {s}: {len(U)} units, {int(hit.sum()):,} SLT spikes", flush=True)
    hw = np.zeros(g0 * M); hcv = np.zeros(g0 * 2 * M)
    for f in sorted(glob.glob(f"{PARTS}/mpart_*of*.npz")):
        with np.load(f) as d:
            si = d["spike_index"].astype(np.int64); g = gu[si]; k = g >= 0
            if not k.any():
                continue
            atom = d["source_temporal_atom"][k].astype(np.int64); w = d["source_weight"][k].astype(np.float64)
        g, cv = g[k], cvr[si[k]].astype(np.int64); act = atom >= 0; R = atom.shape[1]
        gr, cr = np.repeat(g, R)[act.ravel()], np.repeat(cv, R)[act.ravel()]
        at, wf = atom.ravel()[act.ravel()], w.ravel()[act.ravel()]
        hw += np.bincount(gr * M + at, weights=wf, minlength=g0 * M)
        hcv += np.bincount((gr * 2 + cr) * M + at, weights=wf, minlength=g0 * 2 * M)
        print(f"  {os.path.basename(f)}", flush=True)
    hw = hw.reshape(g0, M); hcv = hcv.reshape(g0, 2, M)
    (RL / "slt").mkdir(exist_ok=True); (RL / "dant_settings").mkdir(exist_ok=True)
    base = json.load(open(C.ROOT / "trackers" / "dant_settings" / "plain.json"))
    for day in days:
        U, a = units[day]; n = len(U); H = hw[a:a + n]; Hc = hcv[a:a + n]
        valid = (Hc.sum(2) > 0).all(1)
        if not valid.all():
            print(f"[rl-slt] {day}: {int((~valid).sum())} units lack SLT in a quarter -> neutral (uniform) histogram")
            Hc[~valid] = np.where(Hc[~valid].sum(1, keepdims=True) > 0, Hc[~valid], 1.0)
        p = Hc / Hc.sum(2, keepdims=True); e = np.sqrt(p); e /= np.linalg.norm(e, axis=2, keepdims=True)
        np.savez(RL / "slt" / f"{day}.npz", weighted_sqrt_cosine_embedding_cv=e.astype(np.float32),
                 session_id=(U.half == "h2").astype(np.int64).values, original_ids=U.relabel_id.values)
        np.save(RL / "dant_input" / day / "SLT_similarity_matrix_wgtsqrt_fisherz.npy", fisher_matrix(H).astype(np.float32))
        s = json.loads(json.dumps(base)); s["clustering"]["features"] = ["Waveform", "AutoCorr", "SLT"]
        s["clustering"]["slt_similarity_path"] = str(RL / "dant_input" / day / "SLT_similarity_matrix_wgtsqrt_fisherz.npy")
        json.dump(s, open(RL / "dant_settings" / f"slt_{day}.json", "w"), indent=1)
        cvs = np.einsum("ij,ij->i", e[:, 0], e[:, 1])
        print(f"[rl-slt] {day}: {n} units, CV same-unit BC median {np.median(cvs):.3f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or C.DAYS)
