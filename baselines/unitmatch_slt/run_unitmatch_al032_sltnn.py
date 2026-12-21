# UnitMatch over all 12 AL032 sessions (correct 4-shank geometry) with the SLT-NN
# feature from the pyDANT NN hybrid (runs/slt_dant_nn_hybrid_staged) added as a
# seventh naive-Bayes score.
#
# THE FEATURE. The same representation DANT clusters on: weighted_sqrt_cosine from
# nnv4_nn4_al032_frozen, i.e. the Bhattacharyya coefficient between two units'
# L1-normalized, source-weighted SLT atom-usage vectors
# (dant_al032/code/build_multipole_slt_similarity.py). Two changes make it a UnitMatch
# score rather than a DANT feature:
#
#   1. CROSS-VALIDATED. UnitMatch scores row i from unit i's first CV half and column j
#      from unit j's second half, so the diagonal is a genuine held-out self-match that
#      get_threshold() uses to find the match / non-match crossing. DANT's matrix is
#      full-data with the diagonal forced to 1; here we use the stored
#      weighted_sqrt_cosine_embedding_cv (first/second half of each unit's OWN spikes
#      in time order -- join_multipole_to_units.py cv_halves) and take
#      BC[i, j] = <emb_cv[i, 0], emb_cv[j, 1]>.
#   2. RESCALED FOR 0.01 BINS. Raw BC is squashed against 1 (diag median 0.9995,
#      off-diag median 0.94), so nearly every true match would fall in the top one or
#      two kernel bins. We take the Hellinger distance sqrt(1 - BC) and pass it through
#      UnitMatch's own metric_functions.re_scale (99th-percentile distance -> 0,
#      minimum -> 1), the same mapping the built-in simple metrics use.
#
# The SLT feature is drift-invariant (atom identity, no position), so it is computed
# once and is not touched by UnitMatch's drift correction -- like amp_score.
#
# MODES (--slt-mode):
#   add         SLT enters scores_to_include through extract_metric_scores(extra_scores=)
#               -- so it shapes total_score, hence the pseudo-labels, the prior and the
#               drift-correction candidate pairs, AND is a Bayes likelihood. The analogue
#               of the DANT hybrid, where SLT takes part in clustering.
#   bayes_only  UnitMatch's six scores alone build total_score / labels / drift; SLT is
#               appended only as an extra likelihood in the Bayes step. Isolates what the
#               feature adds to the classifier without letting it pick its own labels.
#   none        No SLT. Must reproduce unitmatch_shankfix/runs/al032_all12_shankfix
#               exactly -- the fidelity control for this driver.
#
# NOTHING in the UnitMatch tree or the shankfix run is modified.
#
# IMPORTANT (env quirk): UnitMatchPy must be imported BEFORE pandas/matplotlib in
# my_writable_env (sqlite3 / libicu CXXABI clash). The shankfix module does that on
# import, so it is imported first here. Do not reorder.

import os
import sys
import json
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "unitmatch_shankfix", "code"))

# --- UnitMatchPy FIRST (via the shankfix module; see env note above) ---
import run_unitmatch_al032_shankfix as shankfix
import UnitMatchPy.bayes_functions as bf
import UnitMatchPy.utils as util
import UnitMatchPy.overlord as ov
import UnitMatchPy.metric_functions as mf
import UnitMatchPy.save_utils as su
import UnitMatchPy.assign_unique_id as aid
import UnitMatchPy.default_params as default_params

# --- everything else AFTER ---
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEFAULT_SLT = ("/scratch/tjv235/lab_research/fall_2026/ICLR_push/DANT/dant_al032/runs/"
               "multipole_unit_atoms/nnv4_nn4_al032_frozen/slt_similarity_M16.npz")
DEFAULT_FAMILY = "weighted_sqrt_cosine"   # the gate-4 winner DANT used
SCORE_NAME = "slt_nn_score"


def build_slt_score(slt_path, family, session_id, original_ids, rows=None):
    """Cross-validated, UnitMatch-scaled SLT score on UnitMatch's unit axis."""
    with np.load(slt_path, allow_pickle=False) as s:
        emb = s[f"{family}_embedding_cv"].astype(np.float64)       # (n, 2, M)
        # validity is stored per histogram family ('weighted', 'dominant'), not per metric
        valid = s[f"{family.split('_', 1)[0]}_valid_cv"].all(axis=1)
        slt_sid = s["session_id"].astype(np.int64)
        slt_oid = s["original_ids"].astype(np.int64)

    # A run over a SUBSET of the sessions (--days) sees only those sessions' units; the SLT
    # npz is always on the full 3367-unit axis, so cut it to `rows` (their pooled indices,
    # computed in main() from the days) before the checks.
    if rows is not None:
        rows = np.asarray(rows)
        emb, valid, slt_sid, slt_oid = emb[rows], valid[rows], slt_sid[rows], slt_oid[rows]
    # The SLT npz and UnitMatch must be on the same unit axis, in the same order. Session ids
    # are compared by rank, since UnitMatch numbers the chosen sessions consecutively.
    rank = lambda x: np.unique(x, return_inverse=True)[1]
    if not (np.array_equal(slt_oid, original_ids)
            and np.array_equal(rank(slt_sid), rank(session_id))):
        raise RuntimeError("SLT unit axis does not match UnitMatch's good-unit order")
    if not valid.all():
        raise RuntimeError(f"{int((~valid).sum())} units lack SLT mass in a CV half")

    # Embeddings are L2-normalized sqrt-probabilities, so this dot product is the
    # Bhattacharyya coefficient between unit i's half 0 and unit j's half 1.
    bc = np.clip(emb[:, 0] @ emb[:, 1].T, 0.0, 1.0)
    hellinger = np.sqrt(1.0 - bc)
    score = mf.re_scale(hellinger)
    return score, bc


def summarize(prob, session_id, threshold, uids):
    cross = session_id[:, None] != session_id[None, :]
    hit = prob > threshold
    return dict(
        n_pairs_above_threshold=int(hit.sum()),
        n_cross_session_pairs=int((hit & cross).sum()),
        n_within_session_offdiag_pairs=int((hit & ~cross).sum() - np.diag(hit).sum()),
        diag_above_threshold_frac=float(np.diag(hit).mean()),
        n_intermediate_uids=int(np.unique(uids[1]).size),
        n_liberal_uids=int(np.unique(uids[0]).size),
        n_conservative_uids=int(np.unique(uids[2]).size),
    )


def main():
    ap = argparse.ArgumentParser(description="UnitMatch + SLT-NN score on AL032.")
    ap.add_argument("--animal", default="AL032", choices=sorted(shankfix.ANIMALS))
    ap.add_argument("--base", default=None)
    ap.add_argument("--days", nargs="+", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--slt", default=DEFAULT_SLT, help="slt_similarity_M*.npz")
    ap.add_argument("--slt-family", default=DEFAULT_FAMILY,
                    help="embedding family inside --slt (default weighted_sqrt_cosine)")
    ap.add_argument("--slt-mode", choices=["add", "bayes_only", "none"], default="add")
    ap.add_argument("--match-threshold", type=float, default=None)
    args = ap.parse_args()
    A = shankfix.ANIMALS[args.animal]
    args.base = args.base or A["base"]
    args.days = args.days or A["days"]

    os.makedirs(args.out, exist_ok=True)
    ks_dirs = shankfix.build_ks_dirs(args.base, args.days, args.animal)
    print(f"[UM-SLT] {len(ks_dirs)} sessions, slt_mode={args.slt_mode}")

    # ---- setup: identical to the shankfix 'fixed' arm ----
    param = default_params.get_default_param(param={"KS_dirs": ks_dirs})
    wave_paths, unit_label_paths, channel_pos = util.paths_from_KS(ks_dirs, param=param)
    param = util.get_probe_geometry(channel_pos[0][:, 1:], param, verbose=True)
    if param["no_shanks"] != A["n_shanks"]:
        raise RuntimeError(f"expected {A['n_shanks']} shanks, got {param['no_shanks']}")

    waveform, session_id, session_switch, within_session, good_units, param = (
        util.load_good_waveforms(wave_paths, unit_label_paths, param, good_units_only=True)
    )
    # --days may be any subset of AL032_DAYS, in recording order (two-session tracking
    # tests). The SLT npz is cut to the same units via their pooled rows.
    try:
        di = [A["days"].index(d) for d in args.days]
    except ValueError:
        raise SystemExit(f"--days must be {args.animal} session dates, got {args.days}")
    if di != sorted(di):
        raise SystemExit(f"--days must be in recording order, got {args.days}")
    counts = A["expected"]
    if [len(g) for g in good_units] != [counts[d] for d in di]:
        raise RuntimeError("unit population differs from the shankfix run")
    off = np.concatenate([[0], np.cumsum(counts)])
    slt_rows = np.concatenate([np.arange(off[d], off[d + 1]) for d in di])

    clus_info = {
        "good_units": good_units,
        "session_switch": session_switch,
        "session_id": session_id,
        "original_ids": np.concatenate(good_units),
    }
    sid_flat = np.asarray(session_id).ravel().astype(np.int64)
    oid_flat = np.asarray(clus_info["original_ids"]).ravel().astype(np.int64)

    extra_scores = None
    slt_score = None
    if args.slt_mode != "none":
        slt_score, bc = build_slt_score(args.slt, args.slt_family, sid_flat, oid_flat, rows=slt_rows)
        np.save(os.path.join(args.out, "SLT_NN_score.npy"), slt_score.astype(np.float32))
        off = ~np.eye(len(sid_flat), dtype=bool)
        q = lambda x: [round(float(v), 4) for v in np.quantile(x, [0.1, 0.5, 0.9])]
        print(f"[UM-SLT] score diag q10/50/90 {q(np.diag(slt_score))}  "
              f"offdiag {q(slt_score[off])}")
        if args.slt_mode == "add":
            extra_scores = {SCORE_NAME: slt_score}

    # ---- STEP 1-4 ----
    extracted_wave_properties = ov.extract_parameters(waveform, channel_pos, clus_info, param)
    total_score, candidate_pairs, scores_to_include, predictors = ov.extract_metric_scores(
        extracted_wave_properties, session_switch, within_session, param, niter=2,
        extra_scores=extra_scores,
    )
    if args.slt_mode == "bayes_only":
        # Labels / prior / drift already fixed by the six built-in scores; add SLT as a
        # likelihood only. Dict order and predictor order must agree for the kernels.
        scores_to_include[SCORE_NAME] = slt_score
        predictors = np.concatenate((predictors, slt_score[:, :, None]), axis=2)
    print(f"[UM-SLT] scores: {list(scores_to_include)}  "
          f"n_expected_matches={param['n_expected_matches']}")

    # ---- STEP 5: naive Bayes ----
    prior_match = 1 - (param["n_expected_matches"] / param["n_units"] ** 2)
    priors = np.array((prior_match, 1 - prior_match))
    labels = candidate_pairs.astype(int)
    cond = np.unique(labels)
    parameter_kernels = bf.get_parameter_kernels(scores_to_include, labels, cond, param, add_one=1)
    probability = bf.apply_naive_bayes(parameter_kernels, priors, predictors, param, cond)
    output_prob_matrix = probability[:, 1].reshape(param["n_units"], param["n_units"])
    np.save(os.path.join(args.out, "ParameterKernels.npy"), parameter_kernels)

    match_threshold = (args.match_threshold if args.match_threshold is not None
                       else param["match_threshold"])
    util.evaluate_output(output_prob_matrix, param, within_session, session_switch,
                         match_threshold=match_threshold)
    output_threshold = (output_prob_matrix > match_threshold).astype(float)

    plt.figure(figsize=(6, 6))
    plt.imshow(output_threshold, cmap="Greys")
    plt.title(f"AL032 UnitMatch + SLT-NN ({args.slt_mode})")
    plt.savefig(os.path.join(args.out, "match_matrix.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # ---- STEP 6: UniqueIDs + save ----
    matches = np.argwhere(output_threshold == 1)
    UIDs = aid.assign_unique_id(output_prob_matrix, param, clus_info)
    np.savez(
        os.path.join(args.out, "UniqueIDs.npz"),
        liberal=np.asarray(UIDs[0]).astype(np.int32),
        intermediate=np.asarray(UIDs[1]).astype(np.int32),
        conservative=np.asarray(UIDs[2]).astype(np.int32),
        original=np.asarray(UIDs[3]).astype(np.int32),
        session_id=sid_flat.astype(np.int32),
        original_ids=oid_flat,
        match_threshold=np.float64(param.get("match_threshold", np.nan)),
    )

    summary = dict(
        slt_mode=args.slt_mode, slt=args.slt if slt_score is not None else None,
        slt_family=args.slt_family if slt_score is not None else None,
        scores=list(scores_to_include), n_units=int(param["n_units"]),
        n_expected_matches=int(param["n_expected_matches"]),
        match_threshold=float(match_threshold),
        command=" ".join([sys.executable] + sys.argv),
        **summarize(output_prob_matrix, sid_flat, match_threshold, UIDs),
    )
    with open(os.path.join(args.out, "sltnn_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))

    su.save_to_output(
        args.out, scores_to_include, matches, output_prob_matrix,
        extracted_wave_properties["avg_centroid"],
        extracted_wave_properties["avg_waveform"],
        extracted_wave_properties["avg_waveform_per_tp"],
        extracted_wave_properties["max_site"],
        total_score, output_threshold, clus_info, param,
        UIDs=UIDs, matches_curated=None, save_match_table=True,
    )
    print(f"[UM-SLT] DONE. Outputs in {args.out}")


if __name__ == "__main__":
    main()
