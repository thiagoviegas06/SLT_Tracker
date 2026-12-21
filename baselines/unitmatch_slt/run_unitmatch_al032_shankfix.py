# UnitMatch over ALL 12 AL032 chronic sessions with the CORRECT four-shank probe
# geometry -- the control run for the `no_shanks = 1` defect documented in
# AL032_unitmatch_pipeline_audit.md and DANT_INPUT_CONSTRUCTION.md.
#
# This file is a copy of unitmatch_al032/code/run_unitmatch_al032.py. The ONLY
# algorithmic difference is the argument passed to get_probe_geometry (marked
# "SHANK FIX" below); everything else -- unit selection, waveform loading, metrics,
# niter, Bayes, threshold, UniqueID assignment -- is byte-for-byte the baseline, so
# any difference in the output is attributable to probe geometry alone.
#
# THE DEFECT, precisely (traced in UnitMatchPy, not inferred):
#   paths_from_KS() pads channel positions to 3-D by inserting a column of ONES at
#   index 0, giving (1, x, y). The baseline then called
#       get_probe_geometry(channel_pos[0], param)
#   which reads column 0 -- the constant 1 -- as x, finds one unique value, and sets
#   no_shanks = 1, shank_dist = 90.
#
#   That is not a cosmetic mislabel. With no_shanks == 1:
#     * metric_functions.test_matches_per_shank() skips its whole body and returns
#       True, so per-shank drift correction is enabled with a single "shank";
#     * apply_drift_correction_per_shank() then estimates the drift from only those
#       pairs with 0 < centroid_x < shank_dist = 90 um -- i.e. SHANK 0 ONLY
#       (1061 / 3367 units = 31.5% for AL032);
#     * shank_ID_per_session() returns an all-zero shank id, so that shank-0 drift
#       is applied to EVERY unit on ALL FOUR shanks.
#   Note centroid index 1 is the real x (index 0 is the padded constant), so the
#   shank banding logic itself is correct once no_shanks/shank_dist are right.
#
#   With the fix: no_shanks = 4, shank_dist = 180 um. Bands (0,180), (180,360),
#   (360,540), (540,720) contain 1061 / 568 / 922 / 816 units respectively, with
#   ZERO units falling outside a band, so each shank gets its own drift estimate.
#
# NOTHING in the existing UnitMatch tree is modified: this lives in its own
# directory, writes to its own runs/ folder, and patches no installed package.
#
# IMPORTANT (env quirk, inherited from the baseline): in my_writable_env,
# `libicui18n.so.78` needs CXXABI_1.3.15 which no available libstdc++ provides.
# sqlite3 (pulled in by UnitMatchPy.utils) only imports cleanly when loaded BEFORE
# pandas/matplotlib. So UnitMatchPy modules are imported FIRST here, on purpose.
# Do not reorder these imports.

import os
import sys
import json
import argparse

# --- UnitMatchPy FIRST (see env note above) ---
import UnitMatchPy.bayes_functions as bf
import UnitMatchPy.utils as util
import UnitMatchPy.overlord as ov
import UnitMatchPy.save_utils as su
import UnitMatchPy.assign_unique_id as aid
import UnitMatchPy.default_params as default_params

# --- everything else AFTER ---
import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless: no display on the compute node
import matplotlib.pyplot as plt

# 12 AL032 chronic days, in recording order.
AL032_DAYS = [
    "2019-11-21", "2019-11-22", "2019-12-03", "2019-12-13",
    "2020-01-07", "2020-01-16", "2020-02-04", "2020-02-19",
    "2020-03-06", "2020-03-19", "2020-03-31", "2020-06-03",
]
DEFAULT_BASE = "/scratch/am15577/UnitMatch/Data/AL032_raw_neuropixels_with_ks"
EXPECTED_GOOD_PER_SESSION = [279, 265, 266, 239, 307, 290, 310, 260, 290, 301, 345, 215]

# Second animal (added 2026-09-30). `--animal AL032` (the default) is the run above, unchanged.
# AL031 is single-shank NP2.0, so both shank modes give no_shanks=1 there.
ANIMALS = {
    "AL032": dict(base=DEFAULT_BASE, days=AL032_DAYS, expected=EXPECTED_GOOD_PER_SESSION,
                  n_shanks=4),
    "AL031": dict(base="/scratch/am15577/UnitMatch/Data/AL031_raw_neuropixels_with_ks",
                  days=["2019-12-02", "2019-12-03", "2019-12-13", "2020-01-07", "2020-01-16",
                        "2020-02-04", "2020-02-19", "2020-03-06", "2020-03-31", "2020-06-03",
                        "2020-07-01", "2020-08-04", "2020-08-05"],
                  expected=[58, 60, 49, 46, 54, 77, 87, 108, 115, 92, 57, 61, 65], n_shanks=1),
    # 2026-11-13: AL036 (4-shank, as AL032), 15 sessions; 2020-02-19 left out (single-shank layout that day)
    "AL036": dict(base="/scratch/tjv235/AL036",
                  days=["2020-02-14", "2020-02-20", "2020-02-24", "2020-02-25", "2020-02-27", "2020-03-05",
                        "2020-03-11", "2020-03-19", "2020-03-31", "2020-04-15", "2020-05-15", "2020-06-03",
                        "2020-07-01", "2020-08-04", "2020-08-05"],
                  expected=[213, 137, 203, 179, 152, 87, 166, 143, 131, 116, 90, 68, 96, 109, 106], n_shanks=4),
}


def build_ks_dirs(base, days, animal="AL032"):
    ks_dirs = []
    for d in days:
        p = os.path.join(base, f"{animal}_{d}", "ks")
        if not os.path.isdir(p):
            raise FileNotFoundError(f"KS dir not found: {p}")
        ks_dirs.append(p)
    return ks_dirs


def shank_report(avg_centroid, session_id, param, tag):
    """Per-shank unit counts using UnitMatch's own banding rule (centroid index 1 = x)."""
    n_shanks = int(param["no_shanks"])
    shank_dist = float(param["shank_dist"])
    x = np.nanmean(avg_centroid, axis=2)[1]
    assigned = np.zeros(x.size, dtype=int)      # matches shank_ID_per_session's init
    in_band = np.zeros(x.size, dtype=bool)
    lo = 0.0
    for i in range(n_shanks):
        hi = lo + shank_dist
        m = (x < hi) & (x > lo)
        assigned[m] = i
        in_band |= m
        lo = hi
    print(f"[geom:{tag}] no_shanks={n_shanks} shank_dist={shank_dist} "
          f"x=[{np.nanmin(x):.1f},{np.nanmax(x):.1f}]")
    per_shank = {}
    for i in range(n_shanks):
        m = assigned == i
        per_shank[i] = dict(
            n_units=int(m.sum()),
            per_session=[int(((session_id == s) & m).sum()) for s in range(param["n_sessions"])],
        )
        print(f"[geom:{tag}]   shank {i}: {int(m.sum()):5d} units  "
              f"per-session={per_shank[i]['per_session']}")
    n_out = int((~in_band).sum())
    print(f"[geom:{tag}]   units outside every band (default to shank 0): {n_out}")
    return dict(tag=tag, no_shanks=n_shanks, shank_dist=shank_dist,
                x_min=float(np.nanmin(x)), x_max=float(np.nanmax(x)),
                n_units_outside_bands=n_out, per_shank=per_shank)


def main():
    ap = argparse.ArgumentParser(
        description="UnitMatch across all AL032 sessions with corrected 4-shank geometry.")
    ap.add_argument("--animal", default="AL032", choices=sorted(ANIMALS))
    ap.add_argument("--base", default=None,
                    help="Base dir holding <animal>_<date>/ks folders (default: the animal's).")
    ap.add_argument("--days", nargs="+", default=None,
                    help="Session dates (default: all of the animal's chronic days).")
    ap.add_argument("--out", required=True, help="Output/save directory.")
    ap.add_argument("--match-threshold", type=float, default=None,
                    help="Override match probability threshold (default: param value, 0.5).")
    ap.add_argument("--shank-mode", choices=["fixed", "baseline"], default="fixed",
                    help="'fixed' = correct 4-shank geometry (default); "
                         "'baseline' = reproduce the no_shanks=1 defect, for A/B testing.")
    args = ap.parse_args()
    A = ANIMALS[args.animal]
    args.base = args.base or A["base"]
    args.days = args.days or A["days"]

    os.makedirs(args.out, exist_ok=True)
    ks_dirs = build_ks_dirs(args.base, args.days, args.animal)
    print(f"[UnitMatch] {len(ks_dirs)} {args.animal} sessions:")
    for p in ks_dirs:
        print("   ", p)
    print(f"[UnitMatch] shank_mode = {args.shank_mode}")

    # ---- setup + paths ----
    param = {"KS_dirs": ks_dirs}
    param = default_params.get_default_param(param=param)
    wave_paths, unit_label_paths, channel_pos = util.paths_from_KS(ks_dirs, param=param)

    # ============================ SHANK FIX ============================
    # paths_from_KS returns channel_pos[i] as (n_channel, 3) = (1, x, y): a constant
    # column of ones is inserted at index 0 to make the positions nominally 3-D.
    # get_probe_geometry() reads column 0 as x, so it must be handed the REAL
    # (x, y) columns. The baseline passed the padded array and therefore measured
    # the constant column, collapsing the probe to a single shank.
    if args.shank_mode == "fixed":
        param = util.get_probe_geometry(channel_pos[0][:, 1:], param, verbose=True)
    else:
        param = util.get_probe_geometry(channel_pos[0], param, verbose=True)
    # ===================================================================
    print(f"[UnitMatch] no_shanks={param['no_shanks']} shank_dist={param['shank_dist']}")
    if args.shank_mode == "fixed" and param["no_shanks"] != A["n_shanks"]:
        raise RuntimeError(
            f"expected {A['n_shanks']} shanks for {args.animal}, got {param['no_shanks']}")

    # ---- STEP 0: load good units ----
    waveform, session_id, session_switch, within_session, good_units, param = (
        util.load_good_waveforms(wave_paths, unit_label_paths, param, good_units_only=True)
    )
    print(f"[UnitMatch] n_units (good, pooled) = {param['n_units']} "
          f"across {param['n_sessions']} sessions")
    print(f"[UnitMatch] good units per session = {[len(g) for g in good_units]}")
    if args.days == A["days"] and [len(g) for g in good_units] != A["expected"]:
        raise RuntimeError("unit population differs from the baseline run -- refusing to "
                           "produce a non-comparable control.")

    clus_info = {
        "good_units": good_units,
        "session_switch": session_switch,
        "session_id": session_id,
        "original_ids": np.concatenate(good_units),
    }

    # ---- STEP 1: waveform parameters ----
    extracted_wave_properties = ov.extract_parameters(
        waveform, channel_pos, clus_info, param
    )

    # Snapshot the shank layout BEFORE drift correction mutates avg_centroid in place.
    geom_pre = shank_report(extracted_wave_properties["avg_centroid"].copy(),
                            np.asarray(session_id).ravel(), param, "pre-drift")

    # ---- STEP 2-4: metric scores (also sets param['n_expected_matches']) ----
    total_score, candidate_pairs, scores_to_include, predictors = ov.extract_metric_scores(
        extracted_wave_properties, session_switch, within_session, param, niter=2
    )

    geom_post = shank_report(extracted_wave_properties["avg_centroid"],
                             np.asarray(session_id).ravel(), param, "post-drift")

    # ---- STEP 5: naive-Bayes probability ----
    prior_match = 1 - (param["n_expected_matches"] / param["n_units"] ** 2)
    priors = np.array((prior_match, 1 - prior_match))
    labels = candidate_pairs.astype(int)
    cond = np.unique(labels)
    parameter_kernels = bf.get_parameter_kernels(scores_to_include, labels, cond, param, add_one=1)
    probability = bf.apply_naive_bayes(parameter_kernels, priors, predictors, param, cond)
    output_prob_matrix = probability[:, 1].reshape(param["n_units"], param["n_units"])

    match_threshold = args.match_threshold if args.match_threshold is not None else param["match_threshold"]
    print(f"[UnitMatch] match_threshold = {match_threshold}")
    util.evaluate_output(output_prob_matrix, param, within_session, session_switch,
                         match_threshold=match_threshold)

    output_threshold = np.zeros_like(output_prob_matrix)
    output_threshold[output_prob_matrix > match_threshold] = 1

    # quick diagnostic heatmap
    plt.figure(figsize=(6, 6))
    plt.imshow(output_threshold, cmap="Greys")
    plt.title(f"AL032 all-session thresholded matches ({args.shank_mode} geometry)")
    plt.savefig(os.path.join(args.out, "match_matrix.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # ---- STEP 6: UniqueIDs + save ----
    matches = np.argwhere(output_threshold == 1)
    UIDs = aid.assign_unique_id(output_prob_matrix, param, clus_info)

    session_id_flat = np.asarray(clus_info["session_id"]).ravel()
    np.savez(
        os.path.join(args.out, "UniqueIDs.npz"),
        liberal=np.asarray(UIDs[0]).astype(np.int32),
        intermediate=np.asarray(UIDs[1]).astype(np.int32),
        conservative=np.asarray(UIDs[2]).astype(np.int32),
        original=np.asarray(UIDs[3]).astype(np.int32),
        session_id=session_id_flat.astype(np.int32),
        original_ids=np.asarray(clus_info["original_ids"]).ravel().astype(np.int64),
        match_threshold=np.float64(param.get("match_threshold", np.nan)),
    )
    print(f"[UnitMatch] persisted UniqueIDs.npz "
          f"({np.unique(UIDs[1]).size} intermediate IDs)")

    with open(os.path.join(args.out, "geometry_diagnostics.json"), "w") as f:
        json.dump(dict(shank_mode=args.shank_mode,
                       no_shanks=int(param["no_shanks"]),
                       shank_dist=float(param["shank_dist"]),
                       min_new_shank_distance=float(param["min_new_shank_distance"]),
                       n_xchannelpos=int(param["n_xchannelpos"]),
                       units_per_shank_thrs=int(param["units_per_shank_thrs"]),
                       command=" ".join([sys.executable] + sys.argv),
                       pre_drift=geom_pre, post_drift=geom_post), f, indent=2)

    su.save_to_output(
        args.out,
        scores_to_include,
        matches,
        output_prob_matrix,
        extracted_wave_properties["avg_centroid"],
        extracted_wave_properties["avg_waveform"],
        extracted_wave_properties["avg_waveform_per_tp"],
        extracted_wave_properties["max_site"],
        total_score,
        output_threshold,
        clus_info,
        param,
        UIDs=UIDs,
        matches_curated=None,
        save_match_table=True,
    )
    print(f"[UnitMatch] DONE. Outputs in {args.out}")


if __name__ == "__main__":
    main()
