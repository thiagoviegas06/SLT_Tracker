"""UnitMatch on one extra-dataset recording's two independently sorted parts (two unrelated sessions), without or
with SLT. Copy of HalfSession_GT/code/hs_um.py; differences: ExtraDatasets_GT/trackers root, ks dirs
trackers/um_input/<rec>h1|h2/ks, and single-shank NP1 probes (1 shank expected, not 4).

Same pipeline as DANT/unitmatch_sltnn/code/run_unitmatch_al032_sltnn.py (shankfix setup, extract_metric_scores,
naive Bayes, UniqueIDs), with the SLT score built the same way (CV Bhattacharyya -> Hellinger -> re_scale) from
trackers/slt/<day>.npz instead of the frozen 3367-unit axis.
  --mode none : UnitMatch's six scores        --mode add : + SLT as a seventh score (as the 'add' runs)
usage: python xd_um.py <rec> --mode none|add
"""
import os
import sys
import json
import argparse

ICLR = "/scratch/tjv235/lab_research/fall_2026/ICLR_push"
sys.path.insert(0, f"{ICLR}/DANT/unitmatch_shankfix/code")
import run_unitmatch_al032_shankfix as shankfix  # noqa: E402  (UnitMatchPy must load before pandas)
import UnitMatchPy.bayes_functions as bf  # noqa: E402
import UnitMatchPy.utils as util  # noqa: E402
import UnitMatchPy.overlord as ov  # noqa: E402
import UnitMatchPy.metric_functions as mf  # noqa: E402
import UnitMatchPy.save_utils as su  # noqa: E402
import UnitMatchPy.assign_unique_id as aid  # noqa: E402
import UnitMatchPy.default_params as default_params  # noqa: E402
import numpy as np  # noqa: E402

TR = "/scratch/tjv235/lab_research/fall_2026/ICLR_push/SLT_Tracker/ExtraDatasets_GT/trackers"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("day")
    ap.add_argument("--mode", choices=["none", "add"], required=True)
    ap.add_argument("--root", default=TR, help="input/output root (trackers/ or relabel/)")
    a = ap.parse_args()
    TR_ = a.root
    out = os.path.join(TR_, "runs", f"um_{a.mode}", a.day)
    os.makedirs(out, exist_ok=True)
    ks_dirs = [os.path.join(TR_, "um_input", f"{a.day}{h}", "ks") for h in ("h1", "h2")]
    param = default_params.get_default_param(param={"KS_dirs": ks_dirs})
    wave_paths, unit_label_paths, channel_pos = util.paths_from_KS(ks_dirs, param=param)
    param = util.get_probe_geometry(channel_pos[0][:, 1:], param, verbose=True)
    if param["no_shanks"] != 1:
        raise RuntimeError(f"expected 1 shank, got {param['no_shanks']}")
    waveform, session_id, session_switch, within_session, good_units, param = util.load_good_waveforms(
        wave_paths, unit_label_paths, param, good_units_only=True)
    clus_info = {"good_units": good_units, "session_switch": session_switch, "session_id": session_id,
                 "original_ids": np.concatenate(good_units)}
    sid = np.asarray(session_id).ravel().astype(np.int64)
    oid = np.asarray(clus_info["original_ids"]).ravel().astype(np.int64)

    extra = None
    if a.mode == "add":
        z = np.load(os.path.join(TR_, "slt", f"{a.day}.npz"))
        if not (np.array_equal(z["original_ids"], oid) and np.array_equal(z["session_id"], sid)):
            raise RuntimeError("SLT unit axis does not match UnitMatch's unit order")
        emb = z["weighted_sqrt_cosine_embedding_cv"].astype(np.float64)
        bc = np.clip(emb[:, 0] @ emb[:, 1].T, 0.0, 1.0)
        slt = mf.re_scale(np.sqrt(1.0 - bc))
        np.save(os.path.join(out, "SLT_score.npy"), slt.astype(np.float32))
        extra = {"slt_nn_score": slt}

    props = ov.extract_parameters(waveform, channel_pos, clus_info, param)
    total_score, candidate_pairs, scores_to_include, predictors = ov.extract_metric_scores(
        props, session_switch, within_session, param, niter=2, extra_scores=extra)
    prior_match = 1 - (param["n_expected_matches"] / param["n_units"] ** 2)
    priors = np.array((prior_match, 1 - prior_match))
    labels = candidate_pairs.astype(int)
    cond = np.unique(labels)
    kernels = bf.get_parameter_kernels(scores_to_include, labels, cond, param, add_one=1)
    prob = bf.apply_naive_bayes(kernels, priors, predictors, param, cond)[:, 1].reshape(param["n_units"], param["n_units"])
    thr = param["match_threshold"]
    output_threshold = (prob > thr).astype(float)
    UIDs = aid.assign_unique_id(prob, param, clus_info)
    np.savez(os.path.join(out, "UniqueIDs.npz"), intermediate=np.asarray(UIDs[1]).astype(np.int32),
             session_id=sid.astype(np.int32), original_ids=oid)
    su.save_to_output(out, scores_to_include, np.argwhere(output_threshold == 1), prob, props["avg_centroid"],
                      props["avg_waveform"], props["avg_waveform_per_tp"], props["max_site"], total_score,
                      output_threshold, clus_info, param, UIDs=UIDs, matches_curated=None, save_match_table=False)
    json.dump(dict(day=a.day, mode=a.mode, scores=list(scores_to_include), n_units=int(param["n_units"]),
                   match_threshold=float(thr)), open(os.path.join(out, "summary.json"), "w"), indent=1)
    print(f"[um] {a.day} {a.mode}: {param['n_units']} units, scores {list(scores_to_include)} -> {out}")


if __name__ == "__main__":
    main()
