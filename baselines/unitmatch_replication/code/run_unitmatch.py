# Track single units across chronic sessions with UnitMatch (Python), generalized
# from unitmatch_al032/code/run_unitmatch_al032.py to work for any mouse in the
# figshare "Tracking neurons across days with high-density probes" dataset
# (AL032, AV008, CB016, EB019, JF067).
#
# Non-interactive driver (no GUI) that follows the documented UMPy_example.ipynb flow:
#   load good waveforms -> extract params -> metric scores -> naive-Bayes match
#   -> threshold -> assign UniqueIDs -> save match table.
#
# Each session lives as a (Py)Kilosort/Phy dir at <base>/<mouse>/<date>/Probe0/<label>,
# already carrying a BombCell-extracted RawWaveforms/ folder (spikewidth x nChannels x 2),
# which paths_from_KS() picks up automatically -- no re-extraction needed. Unlike the
# AL032_raw_neuropixels_with_ks layout (fixed "ks" subfolder name), this dataset's
# per-date Probe0 subfolder label varies by mouse (e.g. "1", "IMRO_1", "4", "5"), so
# it is auto-discovered rather than hardcoded.
#
# IMPORTANT (env quirk): in my_writable_env, `libicui18n.so.78` needs CXXABI_1.3.15
# which no available libstdc++ provides. sqlite3 (pulled in by UnitMatchPy.utils)
# only imports cleanly when loaded BEFORE pandas/matplotlib. So UnitMatchPy modules
# are imported FIRST here, on purpose. Do not reorder these imports.

import os
import sys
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

DEFAULT_BASE = "/scratch/tjv235/lab_research/fall_2026/data"

# Default 2-day chronic sessions per mouse, in recording order (from the
# figshare dataset's per-mouse date folders).
MOUSE_DAYS = {
    "AL032": ["2019-11-21", "2019-11-22"],
    "AV008": ["2022-03-12", "2022-03-13"],
    "CB016": ["2021-09-28", "2021-09-29"],
    "EB019": ["2022-07-21", "2022-07-22"],
    "JF067": ["2022-02-14", "2022-02-15"],
}


def resolve_probe_dir(mouse_dir, date):
    """<base>/<mouse>/<date>/Probe0/<label> -- label varies by mouse, so
    auto-discover it instead of hardcoding (AL032/CB016/EB019 use "1",
    AV008 uses "IMRO_1", JF067 uses "4"/"5")."""
    probe0 = os.path.join(mouse_dir, date, "Probe0")
    if not os.path.isdir(probe0):
        raise FileNotFoundError(f"Probe0 dir not found: {probe0}")
    labels = sorted(
        d for d in os.listdir(probe0) if os.path.isdir(os.path.join(probe0, d))
    )
    if len(labels) != 1:
        raise RuntimeError(
            f"Expected exactly one subfolder under {probe0}, found {labels}"
        )
    return os.path.join(probe0, labels[0])


def build_ks_dirs(base, mouse, days):
    mouse_dir = os.path.join(base, mouse)
    ks_dirs = []
    for d in days:
        p = resolve_probe_dir(mouse_dir, d)
        if not os.path.isfile(os.path.join(p, "channel_positions.npy")):
            raise FileNotFoundError(f"channel_positions.npy not found in KS dir: {p}")
        ks_dirs.append(p)
    return ks_dirs


def main():
    ap = argparse.ArgumentParser(
        description="Run UnitMatch across a mouse's chronic sessions."
    )
    ap.add_argument("--mouse", required=True, choices=sorted(MOUSE_DAYS),
                    help="Mouse ID (selects default --days if not given).")
    ap.add_argument("--base", default=DEFAULT_BASE,
                    help="Base dir holding <mouse>/<date>/Probe0/<label> folders.")
    ap.add_argument("--days", nargs="+", default=None,
                    help="Session dates (default: this mouse's 2 chronic days).")
    ap.add_argument("--out", required=True, help="Output/save directory.")
    ap.add_argument("--match-threshold", type=float, default=None,
                    help="Override match probability threshold (default: param value, 0.5).")
    ap.add_argument("--bombcell-labels", default=None,
                    help="Dir of reconstructed BombCell labels laid out as "
                         "<dir>/<mouse>/<date>/cluster_bc_unitType.tsv (see "
                         "make_bombcell_labels.py). Required to match the paper: the "
                         "dataset's own cluster_group.tsv is just Kilosort labels.")
    args = ap.parse_args()

    days = args.days if args.days is not None else MOUSE_DAYS[args.mouse]

    os.makedirs(args.out, exist_ok=True)
    ks_dirs = build_ks_dirs(args.base, args.mouse, days)
    print(f"[UnitMatch] {args.mouse}: {len(ks_dirs)} sessions:")
    for p in ks_dirs:
        print("   ", p)

    # ---- setup + paths ----
    param = {"KS_dirs": ks_dirs}
    param = default_params.get_default_param(param=param)
    if args.bombcell_labels:
        # paths_from_KS derives wave_paths from custom_bombcell_paths unless raw waveform
        # paths are also given, so pass both explicitly.
        raw_wave_paths = [os.path.join(p, "RawWaveforms") for p in ks_dirs]
        bc_paths = [
            os.path.join(args.bombcell_labels, args.mouse, d, "cluster_bc_unitType.tsv")
            for d in days
        ]
        for p in bc_paths:
            if not os.path.isfile(p):
                raise FileNotFoundError(f"BombCell labels not found: {p}")
        wave_paths, unit_label_paths, channel_pos = util.paths_from_KS(
            ks_dirs, param=param,
            custom_raw_waveform_paths=raw_wave_paths,
            custom_bombcell_paths=bc_paths,
        )
    else:
        wave_paths, unit_label_paths, channel_pos = util.paths_from_KS(ks_dirs, param=param)
    print(f"[UnitMatch] unit labels: {unit_label_paths[0]}")
    param = util.get_probe_geometry(channel_pos[0], param)

    # ---- STEP 0: load good units ----
    waveform, session_id, session_switch, within_session, good_units, param = (
        util.load_good_waveforms(wave_paths, unit_label_paths, param, good_units_only=True)
    )
    print(f"[UnitMatch] n_units (good, pooled) = {param['n_units']} "
          f"across {param['n_sessions']} sessions")
    print(f"[UnitMatch] good units per session = {[len(g) for g in good_units]}")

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

    # ---- STEP 2-4: metric scores (also sets param['n_expected_matches']) ----
    total_score, candidate_pairs, scores_to_include, predictors = ov.extract_metric_scores(
        extracted_wave_properties, session_switch, within_session, param, niter=2
    )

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
    plt.title(f"{args.mouse} thresholded matches")
    plt.savefig(os.path.join(args.out, "match_matrix.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # ---- STEP 6: UniqueIDs + save ----
    matches = np.argwhere(output_threshold == 1)
    UIDs = aid.assign_unique_id(output_prob_matrix, param, clus_info)

    # Persist the UniqueID array directly so downstream analysis never has to
    # recompute it from MatchProb.npy. UIDs = [liberal, intermediate,
    # conservative, original]; intermediate is our primary tier for chronic.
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
