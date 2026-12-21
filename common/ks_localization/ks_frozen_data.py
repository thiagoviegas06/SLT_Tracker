"""Canonical frozen-KS event table + channel mapping for one session (step 3).

Turns one Kilosort/phy `ks/` output into a table with ONE ROW PER SPIKE, carrying the
frozen identity (spike time + cluster) we must never alter, plus the per-spike peak
channel the extractor (step 4) needs. Nothing here re-detects or re-clusters; every
column is read straight from the KS sort. See PLAN.md Phase 2 (event schema) and step 3.

Channel mapping (four spaces, resolved once and ASSERTED -- PLAN.md "Channel mapping"):

    KS template column (0..383) --channel_map.npy--> raw .cbin AP channel (AP0..383)
                                                  --> channel_positions.npy row

  For AL032 `channel_map` is the identity (verified 2026-09-05), so column j == raw AP
  channel j == position row j. We still compose the map explicitly and assert the
  identity rather than assuming it.

Geometry choice (verified 2026-09-05): we use KS `channel_positions.npy` (shank x-pitch
200 um) as the canonical `channel_locations`, NOT the SpikeGLX-meta geometry the raw
recording reports (x-pitch 250 um). Reasons: (a) it is the geometry KS actually sorted
in, and (b) the SLN/SLT comparison targets live in the SAME array, so localizations stay
comparable. Within-shank neighbour selection (step 1) is identical under either pitch;
only absolute coordinates differ.

Peak channel (verified 2026-09-05): computed per TEMPLATE as the argmax peak-to-peak of
the UNWHITENED template (`templates @ whitening_mat_inv`), then broadcast to spikes via
`spike_templates`. Whitened vs unwhitened peaks disagree on ~18% of templates (mostly by
one 15 um row); the unwhitened (data-space) peak is the physically correct one.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

N_CHANNELS = 384


@dataclass
class FrozenEvents:
    """One session's frozen KS spikes. Arrays are all length n_events (or noted)."""
    session_id: str
    ks_dir: str
    fs: float
    n_events: int
    # per-spike (length n_events)
    sample_index: np.ndarray        # int64, = spike_times
    cluster_id: np.ndarray          # int64, = spike_clusters (FROZEN identity)
    template_id: np.ndarray         # int64, = spike_templates
    amplitude: np.ndarray           # float64, = amplitudes
    peak_channel: np.ndarray        # int64, raw AP channel (0..383)
    # per-template / per-channel bookkeeping
    peak_channel_per_template: np.ndarray   # (n_templates,) int64, raw AP channel
    channel_map: np.ndarray                 # (384,) int32, KS col -> raw AP channel
    channel_locations: np.ndarray           # (384, 2) float64 um (KS channel_positions)

    @property
    def time_seconds(self) -> np.ndarray:
        return self.sample_index / self.fs

    def event_id(self, row: int) -> str:
        return f"{self.session_id}:{int(row)}"

    def event_ids(self) -> np.ndarray:
        """(n_events,) object array of stable ids. Materializes strings -- call only
        when exporting; internally prefer session_id + row index."""
        pre = self.session_id + ":"
        return np.char.add(pre, np.arange(self.n_events).astype(str))

    def summary(self) -> str:
        return (f"{self.session_id}: {self.n_events:,} spikes, "
                f"{self.peak_channel_per_template.shape[0]} templates, "
                f"{len(np.unique(self.cluster_id)):,} clusters, "
                f"peak-ch range {self.peak_channel.min()}..{self.peak_channel.max()}")


# --------------------------------------------------------------------------- #
def _assert_channel_map_identity_ok(channel_map: np.ndarray):
    cm = np.asarray(channel_map).ravel()
    if cm.shape[0] != N_CHANNELS:
        raise AssertionError(f"channel_map has {cm.shape[0]} entries, expected {N_CHANNELS}")
    # must be a bijection onto 0..383 (a valid permutation)
    if not np.array_equal(np.sort(cm), np.arange(N_CHANNELS)):
        raise AssertionError("channel_map is not a permutation of 0..383")
    # AL032: expected identity; assert (composition below still works if it ever isn't)
    if not np.array_equal(cm, np.arange(N_CHANNELS)):
        raise AssertionError("channel_map is not the identity (AL032 expected identity)")


def peak_channels_from_templates(templates: np.ndarray, whitening_mat_inv: np.ndarray,
                                 channel_map: np.ndarray) -> np.ndarray:
    """(n_templates,) raw-AP peak channel per template, from UNWHITENED template ptp.

    templates: (n_templates, n_t, 384) whitened (phy templates.npy).
    whitening_mat_inv: (384, 384), data = whitened @ winv.
    channel_map: (384,) KS column -> raw AP channel.
    """
    unwhit = np.einsum("ktc,cd->ktd", templates, whitening_mat_inv)   # -> data space
    ptp = unwhit.max(axis=1) - unwhit.min(axis=1)                     # (n_templates, 384)
    peak_col = ptp.argmax(axis=1)                                     # KS column index
    return np.asarray(channel_map).ravel()[peak_col].astype(np.int64)  # -> raw AP channel


def load_frozen_events(session_dir: str, session_id: str | None = None,
                       ks_subdir: str = "ks") -> FrozenEvents:
    """Build the canonical event table for one AL032 session directory.

    session_dir: the raw session dir containing `ks/` (and the .cbin, unused here).
    session_id : stable id for event_id prefix; defaults to the dir basename.
    """
    ks = os.path.join(session_dir, ks_subdir)
    if session_id is None:
        session_id = os.path.basename(os.path.normpath(session_dir))

    def L(name):
        return np.load(os.path.join(ks, name))

    spike_times = L("spike_times.npy").ravel().astype(np.int64)
    spike_clusters = L("spike_clusters.npy").ravel().astype(np.int64)
    spike_templates = L("spike_templates.npy").ravel().astype(np.int64)
    amplitudes = L("amplitudes.npy").ravel().astype(np.float64)
    templates = L("templates.npy")                       # (nT, n_t, 384)
    winv = L("whitening_mat_inv.npy")                    # (384, 384)
    channel_map = L("channel_map.npy").ravel().astype(np.int64)
    channel_positions = L("channel_positions.npy").astype(np.float64)

    n = spike_times.shape[0]
    for nm, arr in (("spike_clusters", spike_clusters), ("spike_templates", spike_templates),
                    ("amplitudes", amplitudes)):
        if arr.shape[0] != n:
            raise AssertionError(f"{nm} length {arr.shape[0]} != n_spikes {n}")
    if channel_positions.shape != (N_CHANNELS, 2):
        raise AssertionError(f"channel_positions shape {channel_positions.shape}")
    if templates.shape[2] != N_CHANNELS:
        raise AssertionError(f"templates last dim {templates.shape[2]} != {N_CHANNELS}")

    _assert_channel_map_identity_ok(channel_map)

    peak_per_template = peak_channels_from_templates(templates, winv, channel_map)
    n_templates = peak_per_template.shape[0]
    if spike_templates.max() >= n_templates:
        raise AssertionError(
            f"spike_templates max {spike_templates.max()} >= n_templates {n_templates}")
    peak_channel = peak_per_template[spike_templates]     # (n,) raw AP channel

    fs = _read_fs(ks)

    return FrozenEvents(
        session_id=session_id, ks_dir=ks, fs=fs, n_events=n,
        sample_index=spike_times, cluster_id=spike_clusters, template_id=spike_templates,
        amplitude=amplitudes, peak_channel=peak_channel,
        peak_channel_per_template=peak_per_template,
        channel_map=channel_map.astype(np.int32),
        channel_locations=channel_positions,
    )


def _read_fs(ks_dir: str, default: float = 30000.0) -> float:
    """Sample rate from params.py (`sample_rate = ...`), else default."""
    p = os.path.join(ks_dir, "params.py")
    if os.path.exists(p):
        for line in open(p):
            if "sample_rate" in line and "=" in line:
                try:
                    return float(line.split("=")[1].strip())
                except ValueError:
                    break
    return default
