"""SLT inputs for UnitMatch + SLT and pyDANT + SLT on the extra datasets, both tests (recipe of
HalfSession_GT/code/hs_tracker_inputs.py): per unit, the weighted atom histogram of its spikes' SLT breakdowns
(xd_sltnn.py: source_temporal_atom, source_weight; R = 4 sources from M = 16 atoms), over the snippets of that unit
(<= 1000 per unit and part, xd_stage.py).
  UnitMatch : CV halves = first / second half of the unit's snippets in time; L1 -> sqrt -> L2 per half
              -> <root>/slt/<rec>.npz (weighted_sqrt_cosine_embedding_cv, session_id, original_ids in UM unit order)
  pyDANT    : export_dominant_matrices.fisher_matrix(whole-part histogram) in pyDANT unit order
              -> <root>/dant_input/<rec>/SLT_similarity_matrix_wgtsqrt_fisherz.npy, <root>/dant_settings/slt_<rec>.json
Roots: trackers/ (re-sort test) and relabel/trackers/ (relabelled test).
usage: python xd_slt_inputs.py
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, "/scratch/tjv235/lab_research/fall_2026/ICLR_push/al032_NN/code")
import xd_config as C  # noqa: E402
import xd_gt as X  # noqa: E402
import xd_relabel as XR  # noqa: E402
from export_dominant_matrices import fisher_matrix  # noqa: E402

M = 16
PLAIN = Path("/scratch/tjv235/lab_research/fall_2026/ICLR_push/SLT_Tracker/HalfSession_GT/trackers/dant_settings/plain.json")


def hists(stage, units):
    z = np.load(stage / "snippets.npz"); s = np.load(stage / "slt_nnv4.npz")
    cl, atom, w = z["cluster_id"], s["source_temporal_atom"].astype(np.int64), s["source_weight"].astype(np.float64)
    H, Hcv = np.zeros((len(units), M)), np.zeros((len(units), 2, M))
    for i, u in enumerate(units):
        r = np.flatnonzero(cl == u)            # snippets are time-sorted
        cv = np.zeros(len(r), int); cv[(len(r) + 1) // 2:] = 1
        a, ww = atom[r], w[r]; act = a >= 0
        cvr = np.broadcast_to(cv[:, None], a.shape)
        H[i] = np.bincount(a[act], weights=ww[act], minlength=M)
        Hcv[i] = np.bincount(cvr[act] * M + a[act], weights=ww[act], minlength=2 * M).reshape(2, M)
    return H, Hcv


def main():
    plain = json.loads(PLAIN.read_text())
    for root, stage_of, recs in ((C.ROOT / "trackers", lambda t: C.run_dir(t) / "stage",
                                  [r for r in XR.recs() if (C.ROOT / "trackers" / "units" / f"{r}.csv").exists()]),
                                 (XR.TRR, lambda t: XR.run_dir(t) / "stage", XR.recs())):
        (root / "slt").mkdir(exist_ok=True); (root / "dant_settings").mkdir(exist_ok=True)
        for rec in recs:
            T = X.pairs_of(rec)
            U = pd.read_csv(root / "units" / f"{rec}.csv")
            Hs, Hcvs, sid, oid = [], [], [], []
            for hi, (h, t) in enumerate(zip(("h1", "h2"), T)):
                ids = U.cluster_id[U.half == h].values
                H, Hcv = hists(stage_of(t), ids)
                Hs.append(H); Hcvs.append(Hcv); sid += [hi] * len(ids); oid += list(ids)
            H, Hcv = np.concatenate(Hs), np.concatenate(Hcvs)
            assert (H.sum(1) > 0).all() and (Hcv.sum(2) > 0).all(), f"{rec}: unit without SLT mass"
            p = Hcv / Hcv.sum(2, keepdims=True); e = np.sqrt(p); e /= np.linalg.norm(e, axis=2, keepdims=True)
            np.savez(root / "slt" / f"{rec}.npz", weighted_sqrt_cosine_embedding_cv=e.astype(np.float32),
                     weighted_valid_cv=np.ones((len(H), 2), bool), session_id=np.array(sid, np.int64),
                     original_ids=np.array(oid, np.int64))
            dd = root / "dant_input" / rec
            du = pd.read_csv(dd / "units.csv")
            assert du.cluster_id.tolist() == oid and (du.half == np.where(np.array(sid) == 0, "h1", "h2")).all()
            np.save(dd / "SLT_similarity_matrix_wgtsqrt_fisherz.npy", fisher_matrix(H).astype(np.float32))
            st = copy.deepcopy(plain)
            st["clustering"]["features"] = ["Waveform", "AutoCorr", "SLT"]
            st["clustering"]["slt_similarity_path"] = str(dd / "SLT_similarity_matrix_wgtsqrt_fisherz.npy")
            (root / "dant_settings" / f"slt_{rec}.json").write_text(json.dumps(st, indent=1))
            same = np.einsum("ij,ij->i", e[:, 0], e[:, 1])
            print(f"[slt-in] {root.name}/{rec}: {len(H)} units, same-unit CV Bhattacharyya median {np.median(same):.3f}",
                  flush=True)


if __name__ == "__main__":
    main()
