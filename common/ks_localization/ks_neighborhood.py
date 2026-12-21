"""Channel neighbourhood + anchors for the frozen-KS -> SLT re-localization branch.

This mirrors, exactly, the neighbourhood convention the SLT repo consumes:

    spiketensor.data.neighborhood_lookup(channel_locations, order="distance")

    (repo: /scratch/tjv235/lab_research/fall_2026/ICLR_push/
           code_reconstruction_thiago/repo/spikelocalizationtensor)

Why this module exists (see ks_localization/PLAN.md, Phase 1):

  * SLT does NO signal preprocessing and NO extraction. It consumes a (N, 10, 90)
    waveform tensor whose 10 channel slots must be in the SAME order as the
    Recording's `channel_lookup`, because SLT pairs waveform slot j with
    `channel_lookup[peak, j]` when it builds anchor-relative geometry offsets
    (spiketensor.data.Recording.channel_offsets).

  * For AL032 (NP 4-shank, 20/32 um columns, 15 um rows) we use order="distance":
    `np.argsort(dist)[:n]`. The peak channel is its own nearest neighbour, so it
    lands at slot 0. There is no sliding-window / row-major ordering here -- that
    was an ap7151 construct and is dropped.

The single invariant this module guarantees and the test locks:

    waveform slot j  ==  channel_lookup[peak_channel, j]      (for every spike)

which we get for free by cropping each spike's snippet with
`waveform_slot_channels(channel_lookup, peak_channel)` -- i.e. the extractor and
the lookup are built from the SAME array, so they cannot diverge.
"""
from __future__ import annotations

import numpy as np

# Absolute path to the reference SLT repo (see PLAN.md open-decision #4).
SLT_REPO = (
    "/scratch/tjv235/lab_research/fall_2026/ICLR_push/"
    "code_reconstruction_thiago/repo/spikelocalizationtensor"
)

N_NEIGHBORS = 10


def build_neighborhood(
    channel_locations: np.ndarray,
    order: str = "distance",
    n_neighbors: int = N_NEIGHBORS,
):
    """(C, n) neighbour channel ids in stored-slot order, and (C, 3) anchors (um).

    Faithful re-implementation of spiketensor.data.neighborhood_lookup:

      order="distance"    sel = np.argsort(dist)[:n]        (peak at slot 0)
      order="lexsort_yx"  the same n, re-sorted by (y, x)   (peak NOT at slot 0)

    The anchor is the neighbourhood centroid (mean xy of the selected n channels,
    z=0); it is order-independent, so it matches the SLT loader either way.

    We use plain (stable) np.argsort so exact-distance ties -- common on a regular
    probe -- break identically here and in the extractor, keeping slot order and
    `channel_lookup` in lockstep.
    """
    ch = np.asarray(channel_locations, dtype=np.float64)
    if ch.ndim != 2 or ch.shape[1] < 2:
        raise ValueError(f"channel_locations must be (C, >=2); got {ch.shape}")
    C = ch.shape[0]
    if not 1 <= n_neighbors <= C:
        raise ValueError(f"n_neighbors={n_neighbors} out of range for C={C}")

    lookup = np.zeros((C, n_neighbors), dtype=np.int32)
    anchors = np.zeros((C, 3), dtype=np.float64)
    xy = ch[:, :2]
    for c in range(C):
        d = np.linalg.norm(xy - xy[c], axis=1)
        near = np.argsort(d)[:n_neighbors]          # stable; peak (d=0) first
        if order == "distance":
            sel = near
        elif order == "lexsort_yx":
            loc = xy[near]
            sel = near[np.lexsort((loc[:, 0], loc[:, 1]))]
        else:
            raise ValueError(f"unknown order {order!r}; use 'distance' or 'lexsort_yx'")
        lookup[c] = sel
        anchors[c, :2] = xy[sel].mean(axis=0)
        anchors[c, 2] = 0.0
    return lookup, anchors


def waveform_slot_channels(channel_lookup: np.ndarray, peak_channel: int) -> np.ndarray:
    """The ordered channel ids to crop for a spike on `peak_channel`.

    This is the ONLY thing the extractor should use to pick channels, so the stored
    slot order is `channel_lookup[peak_channel]` by construction -- guaranteeing
    slot j == channel_lookup[peak_channel, j].
    """
    return np.asarray(channel_lookup[int(peak_channel)])


def channel_offsets(channel_lookup: np.ndarray, anchors: np.ndarray,
                    channel_locations: np.ndarray) -> np.ndarray:
    """(C, n, 2) position of each neighbour relative to its anchor, um.

    Same computation as spiketensor.data.Recording.channel_offsets, reproduced here
    so the branch can assert alignment without importing the repo at runtime.
    """
    xy = np.asarray(channel_locations, dtype=np.float64)[:, :2]
    pos = xy[channel_lookup]                                   # (C, n, 2)
    return (pos - np.asarray(anchors)[:, None, :2]).astype(np.float32)


def assert_matches_slt(channel_locations: np.ndarray, order: str = "distance",
                       n_neighbors: int = N_NEIGHBORS) -> None:
    """Assert our build_neighborhood == spiketensor.data.neighborhood_lookup.

    Imports the reference repo lazily (SLT_REPO on sys.path). Raises AssertionError
    on any mismatch of lookup or anchors. Used by the test and safe to call in a
    pre-flight check.
    """
    import sys
    if SLT_REPO not in sys.path:
        sys.path.insert(0, SLT_REPO)
    from spiketensor.data import neighborhood_lookup as slt_lookup  # noqa: E402

    ours_lk, ours_an = build_neighborhood(channel_locations, order, n_neighbors)
    slt_lk, slt_an = slt_lookup(np.asarray(channel_locations, np.float64), order,
                                n_neighbors)
    if not np.array_equal(ours_lk, slt_lk):
        raise AssertionError("channel_lookup differs from spiketensor.data")
    if not np.allclose(ours_an, slt_an, atol=1e-9):
        raise AssertionError("anchors differ from spiketensor.data")
