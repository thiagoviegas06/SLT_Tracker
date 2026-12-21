"""Pooled frozen-KS Recording over all 12 AL032 sessions (multipole Step 2).

Builds ONE `spiketensor.data.Recording` that virtually concatenates the 12 per-session
waveform memmaps staged by `stage_ksfrozen_waveforms.py`, so `unified.fit` learns ONE
shared codebook `omega` across every session. That shared codebook is the point: with a
per-session fit each session lives in its own `a_s`, and a codebook with M > Q could
encode *which session* a spike came from -- the confound `fit_pooled_spike_codebook.py`
had to test for. Pooling removes it by construction (re-measure it anyway; PLAN §5.2).

Modelled on `slt_track/code/al032_data.py`'s `ConcatWaveforms`, but over the FROZEN-KS
substrate: the spikes are Kilosort's own, carrying `cluster_id`, so the per-spike output
joins to the 3367-unit population. `al032_data.py` cannot be reused -- its ROOT is a
different detector's spikes (3,876,495 on 2019-11-21 vs the frozen 4,690,624 localized)
which carry no KS cluster ids.

Waveforms are 12 x ~17 GB memmaps, ~248 GB total. They are NEVER materialized:
`ConcatWaveforms` presents them as one (N, 10, 90) array and dispatches fancy-indexing to
the right underlying memmap. `unified.fit` only ever touches `rec.waveforms[idx]`.

Spike population (user decision, 2026-09-14): **the 3367 Kilosort-good units only** --
"the same units used for unitmatch and dant". Of the 68,995,340 KS spikes, 49,378,637
(71.6%) belong to those units; the other 19.6 M are mua/noise clusters UnitMatch and
pyDANT never see, and letting them shape the codebook would mean comparing arms fit on
different populations. `good_units_only=False` restores the all-spikes population the
existing frozen-KS lattice (R=1) runs used. Either way it is just a `row_index` into
ConcatWaveforms, so the filter costs nothing and the choice stays reversible.

Sidecars for the Step-5 join (not part of the fit):
    rec.sessions     list of session ids, in pooled order
    rec.sizes        per-session spike counts (after any filtering)
    rec.boundaries   cumulative offsets, len 13
    rec.event_rows   (N,) int64, row into that session's FULL frozen event table
    rec.session_idx  (N,) int64, which session each pooled spike came from
    rec.cluster_id   (N,) int64, the FROZEN KS cluster of each pooled spike

Registers loader key "ksfrozen_al032_12sess" into spiketensor.data.LOADERS on import.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

import ks_frozen_data as F
import ks_neighborhood as N

SLT_REPO = N.SLT_REPO
if SLT_REPO not in sys.path:
    sys.path.insert(0, SLT_REPO)

from spiketensor import data as D                      # noqa: E402
from spiketensor.data import Recording                 # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
RUNS_WAVEFORMS = os.path.join(os.path.dirname(_HERE), "runs_waveforms")
RUNS_LOCALIZATIONS = os.path.join(os.path.dirname(_HERE), "runs")
DATA_ROOT = "/scratch/am15577/UnitMatch/Data/AL032_raw_neuropixels_with_ks"
WAVEFORM_SCALE = 100.0     # metadata; SLT's load_batch uses a literal /100 regardless

# Chronological, and IDENTICAL to prepare_dant_inputs.AL032_DAYS -- the pooled order every
# other arm asserts. Do not reorder.
AL032_DAYS = [
    "2019-11-21", "2019-11-22", "2019-12-03", "2019-12-13",
    "2020-01-07", "2020-01-16", "2020-02-04", "2020-02-19",
    "2020-03-06", "2020-03-19", "2020-03-31", "2020-06-03",
]
SESSIONS = [f"AL032_{d}" for d in AL032_DAYS]
N_GOOD_UNITS = 3367        # asserted when good_units_only=True

# Second animal (added 2026-09-30). AL031: single-shank NP2.0 (imDatPrb_type=21), 13 sessions,
# staged by al031_NN/batch_files/stage_ksfrozen_waveforms_al031.sbatch (--no-reference --good-only).
# `animal="AL032"` (the default) reproduces every earlier call byte-for-byte.
AL031_DAYS = [
    "2019-12-02", "2019-12-03", "2019-12-13", "2020-01-07", "2020-01-16", "2020-02-04",
    "2020-02-19", "2020-03-06", "2020-03-31", "2020-06-03", "2020-07-01", "2020-08-04",
    "2020-08-05",
]
AL036_DAYS = [
    "2020-02-14", "2020-02-20", "2020-02-24", "2020-02-25", "2020-02-27", "2020-03-05", "2020-03-11",
    "2020-03-19", "2020-03-31", "2020-04-15", "2020-05-15", "2020-06-03", "2020-07-01", "2020-08-04",
    "2020-08-05",
]
ANIMALS = {
    "AL032": {"data_root": DATA_ROOT, "sessions": SESSIONS, "n_good_units": N_GOOD_UNITS,
              "waveforms_root": RUNS_WAVEFORMS},
    "AL031": {"data_root": "/scratch/am15577/UnitMatch/Data/AL031_raw_neuropixels_with_ks",
              "sessions": [f"AL031_{d}" for d in AL031_DAYS], "n_good_units": 929,
              "waveforms_root": "/scratch/tjv235/lab_research/fall_2026/ICLR_push/al031_NN/waveforms"},
    # Third animal (added 2026-11-13). AL036: 4-shank NP2.0 (type 24), as AL032. 15 of its 16 sessions: 2020-02-19
    # was recorded on shank 0 only (384 channels, y 3600-6465), a different layout, so it cannot be pooled.
    # Staged by al036_NN/batch_files/stage_ksfrozen_waveforms_al036.sbatch (--no-reference --good-only).
    "AL036": {"data_root": "/scratch/tjv235/AL036",
              "sessions": [f"AL036_{d}" for d in AL036_DAYS], "n_good_units": 1996,
              "waveforms_root": "/scratch/tjv235/lab_research/fall_2026/ICLR_push/al036_NN/waveforms"},
}


class ConcatWaveforms:
    """Virtual concatenation of several (Ni, 10, 90) memmaps as one (sum Ni, 10, 90) array.

    Supports only the access pattern load_batch needs: `wf[idx]` with an integer array,
    returning a materialized ndarray, plus `.shape` / `.dtype` / `len`. Lifted from
    `slt_track/code/al032_data.py` (same contract, different substrate).
    """

    def __init__(self, paths, row_index=None):
        self.paths = [str(p) for p in paths]
        self.mm = [np.load(p, mmap_mode="r") for p in self.paths]
        # row_index[s] = which original rows of memmap s are included, in order
        if row_index is None:
            row_index = [np.arange(int(m.shape[0])) for m in self.mm]
        self.rows = [np.asarray(r, dtype=np.int64) for r in row_index]
        ns = [len(r) for r in self.rows]
        self.cum = np.concatenate([[0], np.cumsum(ns)]).astype(np.int64)
        self.dtype = self.mm[0].dtype
        self.shape = (int(self.cum[-1]), int(self.mm[0].shape[1]), int(self.mm[0].shape[2]))

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, idx):
        idx = np.asarray(idx)
        out = np.empty((len(idx),) + self.shape[1:], self.dtype)
        seg = np.searchsorted(self.cum, idx, side="right") - 1
        for s in range(len(self.mm)):
            m = seg == s
            if m.any():
                local = self.rows[s][idx[m] - self.cum[s]]     # filtered -> original row
                out[m] = self.mm[s][local]
        return out


def good_units_for_session(ks_dir) -> np.ndarray:
    """The session's Kilosort-'good' cluster ids, in cluster_group.tsv row order.

    Reproduces `prepare_dant_inputs.good_units_for_session`, which in turn reproduces
    `UnitMatchPy.utils.load_good_waveforms()`. Kept as an independent implementation
    rather than an import because `prepare_dant_inputs` lives in another tree; the
    3367 total is asserted by the caller, which catches any divergence.
    """
    if os.path.exists(os.path.join(ks_dir, "cluster_bc_unitType.tsv")):
        raise RuntimeError(
            f"{ks_dir} has cluster_bc_unitType.tsv; the baseline used cluster_group.tsv")
    path = os.path.join(ks_dir, "cluster_group.tsv")
    rows = [ln.rstrip("\n").split("\t") for ln in open(path)][1:]
    return np.array([int(r[0]) for r in rows if r[1] == "good"], dtype=np.int64)


def _session_meta(session: str, mode: str, waveforms_root: str):
    d = os.path.join(waveforms_root, session)
    meta_path = os.path.join(d, f"recmeta_{mode}.json")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(
            f"{meta_path} missing -- run Step 1 (stage_ksfrozen_waveforms.sbatch) first")
    return json.load(open(meta_path)), d


def _session_positions(session: str, mode: str, event_rows: np.ndarray, ev,
                       localizations_root: str | None = None) -> np.ndarray:
    """(k, 3) SLT positions for `event_rows` of `session`, global um, NaN where not localized.

    `event_rows` indexes the session's FULL frozen event table, which is exactly how
    `run_localization.py` stores `slt_x/y/z` (`slt[ok_rows] = xyz_ok` over `ev.n_events`
    rows). So the join is a direct take, not a match -- but it is only valid if the file was
    written against THIS event table, so that is asserted on all three keys rather than
    assumed. Substrate drift between the localization run and now would otherwise silently
    pair each spike with another spike's position.
    """
    root = localizations_root or RUNS_LOCALIZATIONS
    path = os.path.join(root, session, mode, f"localizations_{mode}.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} missing -- with_positions=True needs run_localization.py output for "
            f"{session}/{mode}")
    z = np.load(path, allow_pickle=True)

    if len(z["slt_x"]) != int(ev.n_events):
        raise RuntimeError(
            f"{session}: localizations have {len(z['slt_x'])} rows but the frozen event "
            f"table has {ev.n_events} -- substrate drift, refusing to join")
    for key, mine in (("peak_channel", ev.peak_channel),
                      ("cluster_id", ev.cluster_id),
                      ("sample_index", ev.sample_index)):
        if not np.array_equal(np.asarray(z[key]).astype(np.int64),
                              np.asarray(mine).astype(np.int64)):
            raise RuntimeError(
                f"{session}: localizations disagree with the frozen event table on "
                f"'{key}' -- the file was written against a different event table")

    xyz = np.stack([z["slt_x"], z["slt_y"], z["slt_z"]], axis=1).astype(np.float64)
    return xyz[event_rows]


def load_ksfrozen_pooled(sessions=None, mode: str = "bandpass_cmr",
                         waveforms_root: str | None = None,
                         data_root: str | None = None,
                         good_units_only: bool = True,
                         shank: int | None = None,
                         with_positions: bool = False,
                         localizations_root: str | None = None,
                         animal: str = "AL032") -> Recording:
    """Pooled frozen-KS Recording over `sessions` (default: all 12, chronological).

    good_units_only : DEFAULT True -- restrict to spikes of the 3367 Kilosort-good units,
                      the population UnitMatch/pyDANT see. False = every staged ok spike,
                      matching the existing frozen-KS lattice runs.
    shank           : None = whole probe. Otherwise keep only spikes whose PEAK channel is
                      on that shank. PLAN §5.3 -- confirm no step collapses shanks.
    with_positions  : DEFAULT False -- leaves `mp_xyz` as the historical zero placeholder,
                      so every existing consumer is byte-identical and pays no extra I/O.
                      True joins this session's per-spike SLT positions in (see below).

    ⚠️ `mp_xyz` AND WHY IT IS OPT-IN.  This loader historically filled `mp_xyz` with ZEROS,
    commented "unused by unified.fit" -- true of `unified.fit`, but NOT of
    `fit_learned.init_mu(kind="kmeans")`, which reads it to build its clustering input as
    `mp_xyz - anchors - shift`, i.e. the spike position RELATIVE to its neighbourhood. With
    zeros that becomes MINUS THE ABSOLUTE ANCHOR, which the +-150 um SPAN_XY clip flattens to
    two points for the whole probe; k-means then returns 512 centres piled on those two, and
    only the ~20 atoms that later win an argmax ever move. Every AL032 dictionary fitted
    through this loader carries it (22 distinct sites out of 512). Measured and traced in
    `al032_NN/AL032_NN_PLAN.md` §11.

    ⚠️ WHAT THE POSITIONS ACTUALLY ARE.  `slt_x/y/z` from `run_localization.py` are
    **SLT lattice-fit positions, not monopole triangulation**, despite the field being named
    `mp_xyz`. They are global um, which is all `init_mu` needs, but the substitution is
    deliberate and is recorded here rather than left to be discovered. Note the mild
    circularity: a dictionary fit initialised from positions produced by another dictionary
    fit. It is init-only -- Adam moves mu afterwards -- but it is not nothing.

    ⚠️ NON-FINITE ROWS ARE KEPT AS NaN, not silently zeroed. ~0.2% of one session's events
    have `localization_status != "ok"`. Consumers must drop them; `init_mu` does.
    """
    if animal not in ANIMALS:
        raise ValueError(f"unknown animal {animal!r}; known: {sorted(ANIMALS)}")
    A = ANIMALS[animal]
    sessions = list(sessions) if sessions is not None else list(A["sessions"])
    waveforms_root = waveforms_root or A["waveforms_root"]
    data_root = data_root or A["data_root"]

    ch, fs = None, None
    wf_paths, row_index = [], []
    st_list, sc_list, ev_list, cl_list, sess_list = [], [], [], [], []
    xyz_list = []
    t_offset = 0
    n_good_total = 0

    for si, session in enumerate(sessions):
        meta, d = _session_meta(session, mode, waveforms_root)
        session_dir = os.path.join(data_root, session)
        ev = F.load_frozen_events(session_dir, session_id=session)

        # shared probe geometry -- identical across sessions for a chronic probe (asserted)
        if ch is None:
            ch, fs = ev.channel_locations.astype(np.float64), float(meta["fs"])
        elif not np.array_equal(ch, ev.channel_locations.astype(np.float64)):
            raise RuntimeError(
                f"channel_locations differ ({sessions[0]} vs {session}) -- not the same "
                f"probe geometry; a pooled fit would be meaningless")
        elif float(meta["fs"]) != fs:
            raise RuntimeError(f"fs differs ({sessions[0]}: {fs} vs {session}: {meta['fs']})")

        # the staged rows, straight from Step 1's sidecar (no re-derivation)
        ok_rows = np.load(meta["ok_rows_path"]).astype(np.int64)
        if len(ok_rows) != meta["n_ok"]:
            raise RuntimeError(f"{session}: ok_rows sidecar has {len(ok_rows)} rows, "
                               f"recmeta says n_ok={meta['n_ok']}")
        if int(meta["n_events"]) != int(ev.n_events):
            raise RuntimeError(
                f"{session}: recmeta n_events={meta['n_events']} but the frozen event "
                f"table now has {ev.n_events} -- substrate drift, stopping")

        cluster = ev.cluster_id[ok_rows].astype(np.int64)
        peak_ch = ev.peak_channel[ok_rows].astype(np.int64)
        keep = np.arange(len(ok_rows), dtype=np.int64)          # rows of the staged memmap
        if good_units_only:
            g = good_units_for_session(os.path.join(session_dir, "ks"))
            n_good_total += len(g)
            keep = keep[np.isin(cluster[keep], g)]
        if shank is not None:
            ch_shank = shank_of_channels(ch)
            keep = keep[ch_shank[peak_ch[keep]] == int(shank)]

        st = ev.sample_index[ok_rows][keep].astype(np.int64)
        # offset each session past the previous so pooled time bins stay distinct and
        # monotone across the seams (bookkeeping only; the fit ignores absolute time).
        st_list.append(st + t_offset)
        t_offset += int(ev.sample_index.max()) + 1

        if with_positions:
            xyz_list.append(_session_positions(session, mode, ok_rows[keep], ev,
                                               localizations_root))

        wf_paths.append(meta["waveform_path"])
        row_index.append(keep)
        sc_list.append(peak_ch[keep])
        ev_list.append(ok_rows[keep])
        cl_list.append(cluster[keep])
        sess_list.append(np.full(len(keep), si, np.int64))

    if (good_units_only and len(sessions) == len(A["sessions"])
            and n_good_total != A["n_good_units"]):
        raise RuntimeError(f"good units total {n_good_total} != {A['n_good_units']}; the frozen "
                           f"unit population has drifted")

    lookup, anchors = N.build_neighborhood(ch, "distance")
    sizes = [len(r) for r in row_index]
    n = int(sum(sizes))
    sh = "all" if shank is None else int(shank)
    pop = "good" if good_units_only else "allspikes"

    rec = Recording(
        name=f"ksfrozen_{animal.lower()}_{len(sessions)}sess_{mode}_{pop}_shank{sh}",
        waveforms=ConcatWaveforms(wf_paths, row_index),
        spike_times=np.concatenate(st_list),
        spike_channels=np.concatenate(sc_list),
        channel_locations=ch,
        fs=fs,
        waveform_scale=WAVEFORM_SCALE,
        # ⚠️ NOT "unused" -- fit_learned.init_mu(kind="kmeans") reads this. Zeros here are
        # what produced the 22-site AL032 dictionaries; see the docstring and PLAN §11.
        mp_xyz=(np.concatenate(xyz_list) if with_positions
                else np.zeros((n, 3), np.float64)),
        mp_alpha=np.zeros(n, np.float64),       # channel_offsets, n_spikes,
        channel_lookup=lookup.astype(np.int32),  # spike_channels, waveforms only)
        anchors=anchors.astype(np.float64),
        has_gt_motion=False,
        channel_order="distance",
    )
    rec.sessions = sessions
    rec.mode = mode
    rec.sizes = sizes
    rec.boundaries = np.concatenate([[0], np.cumsum(sizes)]).astype(int).tolist()
    rec.event_rows = np.concatenate(ev_list)
    rec.session_idx = np.concatenate(sess_list)
    rec.cluster_id = np.concatenate(cl_list)
    rec.good_units_only = bool(good_units_only)
    rec.shank = sh
    rec.animal = animal
    return rec


def shank_of_channels(ch: np.ndarray) -> np.ndarray:
    """(C,) shank index per channel, by clustering x into groups (>100 um gap = new shank).

    AL032 is a 4-shank Neuropixels 2.0. Same rule as `slt_track/code/al032_data.py`.
    """
    xs = np.sort(np.unique(ch[:, 0]))
    groups = np.split(xs, np.where(np.diff(xs) > 100.0)[0] + 1)
    x_to_shank = {float(x): s for s, g in enumerate(groups) for x in g}
    return np.array([x_to_shank[float(x)] for x in ch[:, 0]], dtype=np.int64)


D.LOADERS["ksfrozen_al032_12sess"] = load_ksfrozen_pooled
D.LOADERS["ksfrozen_al031_13sess"] = lambda **kw: load_ksfrozen_pooled(animal="AL031", **kw)
D.LOADERS["ksfrozen_al036_15sess"] = lambda **kw: load_ksfrozen_pooled(animal="AL036", **kw)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Build + describe the pooled frozen-KS Recording")
    ap.add_argument("--mode", default="raw")
    ap.add_argument("--all-spikes", dest="good_units_only", action="store_false",
                    default=True, help="fit on every staged ok spike, not just the 3367 good units")
    ap.add_argument("--shank", type=int, default=None)
    ap.add_argument("--sessions", nargs="*", default=None)
    a = ap.parse_args()
    rec = load_ksfrozen_pooled(sessions=a.sessions, mode=a.mode,
                               good_units_only=a.good_units_only, shank=a.shank)
    print(rec.summary())
    print("sizes     ", rec.sizes)
    print("boundaries", rec.boundaries)
    print("n_spikes  ", rec.n_spikes)
    print("clusters  ", len(np.unique(rec.cluster_id)), "distinct (pooled, ids repeat across sessions)")
    print("shanks    ", np.unique(shank_of_channels(rec.channel_locations)[rec.spike_channels],
                                  return_counts=True))
    b = rec.waveforms[np.array([0, 1, rec.n_spikes // 2, rec.n_spikes - 1])]
    print("waveform probe", b.shape, b.dtype, "finite:", bool(np.isfinite(b).all()))
