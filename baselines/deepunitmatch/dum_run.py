"""DeepUnitMatch (Agarwal et al. 2026, UnitMatchPy/DeepUnitMatch) on one half-session test pair, without or with SLT.

Follows the official demo (UnitMatchPy/Demo Notebooks/DeepUnitMatch.ipynb): UnitMatch's waveform loading ->
DeepUnitMatch snippets -> network similarity -> putative matches (test.get_matches, dist_thresh 50) -> drift-corrected
UnitMatch centroid distance -> naive Bayes on {similarity, distance} -> match probability. "+ SLT" adds the SLT score
as a third naive-Bayes input, built exactly as in hs_um.py / xd_um.py (CV Bhattacharyya -> Hellinger -> re_scale).

Two changes to the demo, both for our inputs:
  * shank labels: DeepUnitMatch assigns shanks by rounding x to 100 um, which splits one shank's two columns
    (e.g. iblsorter x = 27/59, or 250/282) into different "shanks" and then rejects those pairs. We remap x per shank
    to shank*1000 + (x - shank's min x) in the copy of the channel positions given to DeepUnitMatch only; distances
    within a shank are unchanged. UnitMatch's own distance uses the original positions.
  * unit order: inference runs with the explicit UnitMatch unit order (after DeepUnitMatch's waveform filter).
n_xchannelpos is read from the probe (2 for NP2.0, 4 for NP1.0).

Outputs (same layout as the UnitMatch runs, so the scorers read them the same way, top-1 per h1 unit, P > 0.5):
  <root>/runs/<tag>_<arm>/<day>/{MatchProb.npy, UniqueIDs.npz, Similarity.npy, summary.json}
  tag = dum (default checkpoint, trained on all 18 mice incl. AL031/AL032/AL036) or dum6 (model_m6_2: AL031, AV008,
  CB018, CB020, EB014, JF084 only, i.e. never saw AL032 or AL036).
usage: python dum_run.py --test al_resort|al_relabel|xd_resort|xd_relabel|a31_resort|a31_relabel|a36_resort|a36_relabel [--arms none add] [--ckpt default|m6_2|m6_1] <day> [...]
  AL031 (a31_resort): held-out model = --ckpt m6_1 (written as dum6_*, like m6_2 elsewhere).
"""
import os
import sys
import json
import shutil
import argparse
import tempfile

ICLR = "/scratch/tjv235/lab_research/fall_2026/ICLR_push"
sys.path.insert(0, f"{ICLR}/DANT/unitmatch_shankfix/code")
import run_unitmatch_al032_shankfix as shankfix  # noqa: E402  (UnitMatchPy must load before pandas)
import UnitMatchPy.bayes_functions as bf  # noqa: E402
import UnitMatchPy.utils as util  # noqa: E402
import UnitMatchPy.overlord as ov  # noqa: E402
import UnitMatchPy.metric_functions as mf  # noqa: E402
import UnitMatchPy.default_params as default_params  # noqa: E402
import numpy as np  # noqa: E402

DUM = f"{ICLR}/kilosort/UnitMatch/UnitMatchPy/DeepUnitMatch"
sys.path.insert(0, os.path.dirname(DUM))
sys.path.insert(0, DUM)
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from DeepUnitMatch.utils import param_fun, helpers  # noqa: E402
from DeepUnitMatch.testing import test  # noqa: E402
from utils.losses import clip_sim  # noqa: E402
from utils.npdataset import NeuropixelsDataset_cortexlab, ValidationExperimentBatchSampler  # noqa: E402

ST = f"{ICLR}/SLT_Tracker"
TESTS = {  # root, ks dir pattern, expected shanks
    "al_resort": (f"{ST}/HalfSession_GT/trackers", "um_input/AL032_{day}{h}/ks", 4),
    "al_relabel": (f"{ST}/HalfSession_GT/relabel", "um_input/AL032_{day}{h}/ks", 4),
    "xd_resort": (f"{ST}/ExtraDatasets_GT/trackers", "um_input/{day}{h}/ks", 1),
    "xd_relabel": (f"{ST}/ExtraDatasets_GT/relabel/trackers", "um_input/{day}{h}/ks", 1),
    "a31_resort": (f"{ST}/AL031_GT/trackers", "um_input/AL031_{day}{h}/ks", 1),     # 2026-11-12, use --ckpt m6_1
    "a31_relabel": (f"{ST}/AL031_GT/relabel", "um_input/AL031_{day}{h}/ks", 1),
    "a36_resort": (f"{ST}/AL036_GT/trackers", "um_input/AL036_{day}{h}/ks", 4),     # 2026-11-13, use --ckpt m6_2
    "a36_relabel": (f"{ST}/AL036_GT/relabel", "um_input/AL036_{day}{h}/ks", 4),
}
CKPT = {"default": f"{DUM}/utils/model",
        "m6_2": f"{DUM}/ExtraModels/exclude_mice_exp/6_mice/model_m6_2/after_ae_and_finetune/ckpt_epoch_49",
        "m6_1": f"{DUM}/ExtraModels/exclude_mice_exp/6_mice/model_m6_1/after_ae_and_finetune/ckpt_epoch_49"}
# dum6 = "DeepUnitMatch, held-out model" in the scorers: m6_2 for AL032 / AL036, m6_1 for AL031 (m6_2 saw AL031;
# m6_1 = AL036, AV008, AV021, CB015, FT033, FT039, so never AL031)
TAG = {"default": "dum", "m6_2": "dum6", "m6_1": "dum6"}


def shank_remap(pos2d):
    """x -> shank*1000 + (x - shank min x); shanks = groups of x positions separated by > 100 um."""
    x = pos2d[:, 0].astype(float)
    ux = np.unique(x)
    br = np.r_[0, np.cumsum(np.diff(ux) > 100)]
    sh_of = dict(zip(ux, br))
    sh = np.array([sh_of[v] for v in x])
    out = pos2d.astype(float).copy()
    for k in np.unique(sh):
        out[sh == k, 0] = k * 1000 + (x[sh == k] - x[sh == k].min())
    n_x = len(ux) // (br.max() + 1)
    return out, int(br.max() + 1), n_x


def inference(model, data_dir, order):
    ds = NeuropixelsDataset_cortexlab(data_dir, unit_order=order)
    loader = DataLoader(ds, batch_sampler=ValidationExperimentBatchSampler(ds, shuffle=False))
    rows = []
    with torch.no_grad():
        for est_i, *_ in loader:
            e = model(est_i)
            rows.append(np.hstack([clip_sim(e, model(cand_j)).cpu().numpy() for _, cand_j, *_ in loader]))
    return np.vstack(rows)


def run(test_name, day, arms, ckpt):
    root, pat, n_sh = TESTS[test_name]
    outs = {arm: os.path.join(root, "runs", f"{TAG[ckpt]}_{arm}", day) for arm in arms}
    arms = [arm for arm in arms if not os.path.isfile(os.path.join(outs[arm], "MatchProb.npy"))]
    if not arms:
        print(f"[dum] {test_name} {day} {ckpt}: exists, skipped", flush=True); return
    ks_dirs = [os.path.join(root, pat.format(day=day, h=h)) for h in ("h1", "h2")]
    param = default_params.get_default_param(param={"KS_dirs": ks_dirs})
    wave_paths, unit_label_paths, channel_pos = util.paths_from_KS(ks_dirs, param=param)
    param = util.get_probe_geometry(channel_pos[0][:, 1:], param, verbose=False)
    if param["no_shanks"] != n_sh:
        raise RuntimeError(f"expected {n_sh} shanks, got {param['no_shanks']}")
    waveform, session_id, session_switch, within_session, good_units, param = util.load_good_waveforms(
        wave_paths, unit_label_paths, param, good_units_only=True)
    param["good_units"] = good_units
    n_in = len(waveform)

    pos_dum, n_sh_dum, n_x = shank_remap(channel_pos[0][:, 1:])
    if n_sh_dum != n_sh:
        raise RuntimeError(f"shank remap found {n_sh_dum} shanks")
    tmp = tempfile.mkdtemp(prefix=f"dum_{test_name}_{day}_", dir=os.environ.get("DUM_TMP", None))
    try:
        unit_ids = np.concatenate(good_units).squeeze()
        dparam = dict(param, n_xchannelpos=n_x)
        _, _, kept = param_fun.get_snippets(waveform, [pos_dum] * len(ks_dirs), session_id, save_path=tmp,
                                            unit_ids=unit_ids, param=dparam)
        if len(kept) < len(waveform):
            waveform, session_id, session_switch, within_session, good_units, param = util.filter_units_by_index(
                waveform, session_id, session_switch, good_units, kept, param)
            param["good_units"] = good_units
        sid = np.asarray(session_id).ravel().astype(np.int64)
        oid = np.concatenate(good_units).ravel().astype(np.int64)
        data_dir = os.path.join(tmp, "processed_waveforms")
        model = test.load_trained_model(device="cpu", read_path=CKPT[ckpt])
        model.eval()
        sim = inference(model, data_dir, [list(map(int, np.ravel(g))) for g in good_units])
        if sim.shape != (len(sid), len(sid)):
            raise RuntimeError(f"similarity {sim.shape} vs {len(sid)} units")
        self_top = float(np.mean([np.argmax(np.where(sid == sid[i], sim[i], -np.inf)) == i for i in range(len(sid))]))

        clus_info = {"good_units": good_units, "session_switch": session_switch, "session_id": sid,
                     "original_ids": oid}
        props = ov.extract_parameters(waveform, channel_pos, clus_info, param)
        n = len(sid)
        df = helpers.create_dataframe([good_units[0], good_units[1]], sim, session_list=[0, 1])
        matches = test.get_matches(df, sim, sid, data_dir, dist_thresh=50)
        labels = np.eye(n)
        for (r1, r2), g in matches.groupby(by=["RecSes1", "RecSes2"]):
            labels[np.ix_(sid == r1, sid == r2)] = g["match"].values.reshape(
                len(good_units[r1]), len(good_units[r2])).astype(int)
        n_putative = int(labels[np.ix_(sid == 0, sid == 1)].sum())
        sw = np.array([0, int((sid == 0).sum()), n])
        wtp = mf.drift_correct_session_pair(labels.astype(bool), sw, props["avg_centroid"],
                                            props["avg_waveform_per_tp"], 0, param)
        wtp = mf.flip_dim(wtp, param, n)
        centroid_dist, _ = mf.centroid_metrics(mf.get_Euclidean_dist(wtp, param, n), param)
        base = {"similarity": sim, "distance": centroid_dist}
        probs = {}
        for arm in arms:
          scores = dict(base)
          if arm == "add":
            z = np.load(os.path.join(root, "slt", f"{day}.npz"))
            zi = {(int(s), int(o)): k for k, (s, o) in enumerate(zip(z["session_id"].ravel(), z["original_ids"].ravel()))}
            idx = np.array([zi[(int(s), int(o))] for s, o in zip(sid, oid)])
            emb = z["weighted_sqrt_cosine_embedding_cv"].astype(np.float64)[idx]
            bc = np.clip(emb[:, 0] @ emb[:, 1].T, 0.0, 1.0)
            scores["slt"] = mf.re_scale(np.sqrt(1.0 - bc))
          priors = np.array([1 - 2 / n, 2 / n])
          kernels = bf.get_parameter_kernels(scores, labels, np.unique(labels), param)
          pred = np.stack(list(scores.values()), axis=2)
          probs[arm] = (bf.apply_naive_bayes(kernels, priors, pred, param, np.unique(labels))[:, 1].reshape(n, n), list(scores))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    for arm, (prob, score_names) in probs.items():
      out = outs[arm]
      os.makedirs(out, exist_ok=True)
      np.save(os.path.join(out, "MatchProb.npy"), prob.astype(np.float32))
      np.save(os.path.join(out, "Similarity.npy"), sim.astype(np.float32))
      np.savez(os.path.join(out, "UniqueIDs.npz"), session_id=sid.astype(np.int32), original_ids=oid)
      summ = dict(test=test_name, day=day, arm=arm, ckpt=ckpt, ckpt_path=CKPT[ckpt], n_units_in=n_in, n_units=n,
                n_dropped_by_snippets=n_in - n, n_xchannelpos=n_x, putative_matches=n_putative,
                self_top1_within_session=round(self_top, 4), scores=score_names)
      json.dump(summ, open(os.path.join(out, "summary.json"), "w"), indent=1, default=lambda v: v.item() if hasattr(v, "item") else str(v))
      print(f"[dum] {summ}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("days", nargs="+")
    ap.add_argument("--test", choices=list(TESTS), required=True)
    ap.add_argument("--arms", nargs="+", choices=["none", "add"], default=["none", "add"])
    ap.add_argument("--ckpt", choices=list(CKPT), default="default")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    for d in a.days:
        try:
            run(a.test, d, a.arms, a.ckpt)
        except Exception as e:  # keep going; the log names the failure
            import traceback; traceback.print_exc(); print(f"[dum] FAILED {a.test} {d} {a.ckpt}: {e}", flush=True)


if __name__ == "__main__":
    main()
