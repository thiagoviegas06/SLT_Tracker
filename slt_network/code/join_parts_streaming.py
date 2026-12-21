"""Low-memory twin of `join_multipole_to_units.py --parts`: one part in memory at a time.

    python code/join_parts_streaming.py --parts <parts_dir> --join-npz <ksjoin.npz> \
        --codebook <codebook.pt> --out runs/multipole_unit_atoms_all12 [--verify-against <npz>]

Why: the original gathers all 49.4 M rows x R sources before counting, which needs more
memory than an interactive session has (killed at ~7.7 GB, 2026-09-29). The histograms are
sums over spikes, so they can be accumulated part by part. Everything that depends on the
whole recording -- each spike's unit and its CV half (first / second half of that unit's
own spikes in time order) -- is a function of the pooled row alone and is computed once up
front from ksjoin, with the SAME `cv_halves` imported from join_multipole_to_units.py.

Writes the same `pooled_spike_codebook_M<M>.npz` schema (same keys, dtypes, meanings) into
<out>/<cfgtag>/, so build_multipole_slt_similarity.py and every other consumer is a drop-in.
`--verify-against` compares every array against an existing file written by the original
join (e.g. the submitted network's) and fails on any difference beyond float round-off.

Requires a COMPLETE part set (all rows); for partial sets use the original with
--allow-incomplete.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from join_multipole_to_units import load_frozen_axis, cv_halves, KSCODE   # noqa: E402
sys.path.insert(0, str(KSCODE))
from multipole_parts import PartSet                                        # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parts", required=True)
    ap.add_argument("--join-npz", required=True)
    ap.add_argument("--codebook", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--verify-against", default=None)
    ap.add_argument("--base-run", default=None,
                    help="UnitMatch run whose ClusInfo.pickle defines the unit axis (default: AL032's)")
    ap.add_argument("--n-units", type=int, default=None,
                    help="expected unit count on that axis (default: AL032's 3367; added 2026-09-30)")
    a = ap.parse_args()

    ps = PartSet(a.parts, require_complete=True)
    print(f"[parts] {ps!r}", flush=True)
    with np.load(ps.parts[0]["file"], allow_pickle=True) as d:
        M = int(d["M"]); R = int(d["R"]); kernel = str(d["kernel"])
        aj = json.loads(str(d["args_json"]))
    omega = np.asarray(torch.load(a.codebook, map_location="cpu", weights_only=False)["omega"], np.float32)
    assert omega.shape[0] == M, (omega.shape, M)

    if a.base_run:
        sid, oid, _ = load_frozen_axis(a.base_run, a.n_units)
    else:
        sid, oid, _ = load_frozen_axis()
    U = sid.size
    j = np.load(a.join_npz, allow_pickle=True)
    session_idx, cluster_id = j["session_idx"], j["cluster_id"]
    assert len(session_idx) == ps.n_total
    # pooled row -> unit, exactly as the original (searchsorted on session * scale + cluster)
    key_scale = int(max(int(oid.max()), int(cluster_id.max()))) + 1
    axis_key = sid.astype(np.int64) * key_scale + oid.astype(np.int64)
    order = np.argsort(axis_key, kind="stable")
    ks = axis_key[order]
    row_key = session_idx.astype(np.int64) * key_scale + cluster_id.astype(np.int64)
    pos = np.clip(np.searchsorted(ks, row_key), 0, len(ks) - 1)
    hit = ks[pos] == row_key
    if not hit.all():
        raise RuntimeError(f"{int((~hit).sum())} pooled rows are not on the frozen good-unit axis")
    unit_of_row = order[pos].astype(np.int64)
    del row_key, pos, hit
    cv_of_row = cv_halves(unit_of_row, U)            # same function, same row order as the original
    sess_of_row = session_idx
    print(f"[axis] {U} units, {len(unit_of_row):,} rows mapped", flush=True)

    hist = np.zeros(U * M, np.int64); hist_w = np.zeros(U * M)
    hist_cv = np.zeros(U * 2 * M, np.int64); hist_w_cv = np.zeros(U * 2 * M)
    n_sess = int(sid.max()) + 1
    sess_atom = np.zeros((n_sess, M), np.int64)
    cap_sum = np.zeros(U); sup_sum = np.zeros(U)
    n_eval = 0
    for p in ps.parts:
        with np.load(p["file"], allow_pickle=True) as d:
            si = d["spike_index"].astype(np.int64)
            atom = d["source_temporal_atom"].astype(np.int64)
            amp = d["source_amp"].astype(np.float64)
            weight = d["source_weight"].astype(np.float64)
            cap = d["captured"].astype(np.float64); sup = d["support_size"].astype(np.float64)
        n_eval += len(si)
        unit = unit_of_row[si]; cv = cv_of_row[si].astype(np.int64)
        active = atom >= 0
        dom = atom[np.arange(len(atom)), np.argmax(np.where(active, amp, -np.inf), 1)]
        ha = active.any(1)
        hist += np.bincount(unit[ha] * M + dom[ha], minlength=U * M)
        hist_cv += np.bincount((unit[ha] * 2 + cv[ha]) * M + dom[ha], minlength=U * 2 * M)
        af = active.ravel()
        ur = np.repeat(unit, R)[af]; cr = np.repeat(cv, R)[af]
        at = atom.ravel()[af]; wf = weight.ravel()[af]
        hist_w += np.bincount(ur * M + at, weights=wf, minlength=U * M)
        hist_w_cv += np.bincount((ur * 2 + cr) * M + at, weights=wf, minlength=U * 2 * M)
        np.add.at(sess_atom, (sess_of_row[si][ha], dom[ha]), 1)
        cap_sum += np.bincount(unit[ha], weights=cap[ha], minlength=U)
        sup_sum += np.bincount(unit[ha], weights=sup[ha], minlength=U)
        print(f"  part {p['k']:>2}: {len(si):,} spikes", flush=True)

    hist = hist.reshape(U, M); hist_w = hist_w.reshape(U, M)
    hist_cv = hist_cv.reshape(U, 2, M); hist_w_cv = hist_w_cv.reshape(U, 2, M)
    n_spikes = hist.sum(1)
    p_ = hist / np.maximum(n_spikes, 1)[:, None]
    dominant = np.argsort(-hist, axis=1)[:, 0]
    frac_dominant = p_[np.arange(U), dominant]
    pw = hist_w / np.maximum(hist_w.sum(1, keepdims=True), 1e-12)
    frac_dominant_w = pw[np.arange(U), np.argmax(hist_w, axis=1)]
    dominant_cv = np.argmax(hist_cv, axis=2)
    cv_has_both = (hist_cv.sum(2) > 0).all(1)
    cov = n_spikes > 0
    mean_captured = np.full(U, np.nan); mean_captured[cov] = cap_sum[cov] / n_spikes[cov]
    mean_support = np.full(U, np.nan); mean_support[cov] = sup_sum[cov] / n_spikes[cov]
    cv_ceiling = float((dominant_cv[cv_has_both, 0] == dominant_cv[cv_has_both, 1]).mean())
    joint = sess_atom / max(sess_atom.sum(), 1)
    sess_acc = float(joint.max(axis=0).sum())
    print(f"[result] atoms used {len(np.unique(dominant[cov]))}/{M} | units covered {int(cov.sum())}/{U} | "
          f"CV1/CV2 ceiling {cv_ceiling:.3f} | session-from-atom {sess_acc:.3f}", flush=True)

    cfgtag = ps.cfgtag
    cfg_dir = os.path.join(a.out, cfgtag)
    os.makedirs(cfg_dir, exist_ok=True)
    out_npz = os.path.join(cfg_dir, f"pooled_spike_codebook_M{M}.npz")
    arrays = dict(
        omega=omega, hist=hist, dominant=dominant, frac_dominant=frac_dominant,
        hist_cv=hist_cv, dominant_cv=dominant_cv, cv_has_both=cv_has_both,
        hist_weighted_cv=hist_w_cv, n_spikes=n_spikes, n_spikes_cv=hist_cv.sum(2),
        session_atom_counts=sess_atom, session_id=sid, original_ids=oid,
        max_shift=np.asarray(aj.get("max_shift", "n/a")), mode=np.asarray(str(aj.get("mode", ""))),
        substrate=np.asarray(f"multipole_R{R}_{kernel}_M{M}_frozenks_gooduints"),
        hist_weighted=hist_w, frac_dominant_weighted=frac_dominant_w,
        mean_captured=mean_captured, mean_support=mean_support,
        R=np.asarray(R), kernel=np.asarray(kernel), cfgtag=np.asarray(cfgtag))

    if a.verify_against:
        ref = np.load(a.verify_against, allow_pickle=True)
        bad = []
        for k, v in arrays.items():
            if k not in ref.files or k in ("max_shift", "mode", "substrate", "cfgtag", "omega"):
                continue
            r = ref[k]
            if v.dtype.kind == "f" or r.dtype.kind == "f":
                ok = np.allclose(v, r, rtol=1e-9, atol=1e-9, equal_nan=True)
            else:
                ok = np.array_equal(v, r)
            if not ok:
                bad.append(k)
        print(f"[verify] against {a.verify_against}: "
              + ("ALL ARRAYS MATCH" if not bad else f"MISMATCH in {bad}"), flush=True)
        if bad:
            raise SystemExit(1)
        return                                     # verification run: write nothing
    if os.path.exists(out_npz):
        raise SystemExit(f"{out_npz} exists; not overwriting")
    np.savez_compressed(out_npz, **arrays)
    json.dump({"cfgtag": cfgtag, "R": R, "M": M, "n_spikes_evaluated": n_eval,
               "units_covered": int(cov.sum()), "cv_ceiling": cv_ceiling,
               "session_from_atom_acc": sess_acc, "writer": "join_parts_streaming.py",
               "out_npz": out_npz}, open(os.path.join(cfg_dir, "summary.json"), "w"), indent=2)
    print(f"wrote {out_npz}", flush=True)


if __name__ == "__main__":
    main()
