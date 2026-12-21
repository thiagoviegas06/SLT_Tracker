"""Spike dataset on the SLT's own array contract.

Same contract as `spiketensor.fit.load_batch`, reproduced here so the NN tree does not
import the fork at training time:

    stored  microvolts, bandpass 300-6000 + global median CMR   (raw; TPCA is an ablation)
    model   stored / 100.0, then per-channel per-spike DC removal
    offsets contact positions relative to the neighbourhood centroid, MINUS anchor_shift

⚠️ `anchor_shift` is not optional. The learned dictionary re-anchors on the neighbourhood
centroid and persists the per-channel shift; dropping it silently moves every contact.

⚠️ Everything here is ONE session (`dataset1_p1`). Five more Steinmetz sessions are
exported raw and have never been fitted, by the tensor OR by this model. Any result from a
single session is worth exactly that.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

WAVEFORM_DIVISOR = 100.0


class SpikeSet(Dataset):
    def __init__(self, results_dir, anchor_shift: np.ndarray, indices: np.ndarray | None = None):
        R = Path(results_dir)
        self.wf = np.load(R / "all_spike_waveforms/waveforms_all.npy", mmap_mode="r")
        self.chan = np.load(R / "spike_channels.npy")
        self.times = np.load(R / "spike_times.npy")
        ch = np.load(R / "channel_locations.npy").astype(np.float64)
        lookup, anchors = _lookup(R, ch)
        off = (ch[lookup] - anchors[:, None, :2]).astype(np.float32)
        self.off_all = off - anchor_shift[:, None, :].astype(np.float32)
        self.idx = np.arange(len(self.times)) if indices is None else np.asarray(indices)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        s = int(self.idx[i])
        Y = torch.from_numpy(np.array(self.wf[s], dtype=np.float32)) / WAVEFORM_DIVISOR
        Y = Y - Y.mean(dim=-1, keepdim=True)
        return Y, torch.as_tensor(self.off_all[self.chan[s]]), s

    def split(self, frac=0.9, seed=0):
        """Train/val split by SPIKE. Fit any normaliser on the train half only -- the SLN
        leaked centroid_mean/std over all spikes and it was worth ~19 um in y."""
        rng = np.random.default_rng(seed)
        p = rng.permutation(len(self.idx))
        k = int(frac * len(p))
        return _clone(self, self.idx[p[:k]]), _clone(self, self.idx[p[k:]])


def _clone(ds, idx):
    new = SpikeSet.__new__(SpikeSet)
    new.__dict__.update(ds.__dict__)
    new.idx = idx
    return new


def _lookup(R: Path, ch: np.ndarray, n_neighbors: int = 10):
    """Slot ids EXACTLY as the stored waveforms were written.

    ⚠️ Prefer the persisted `channel_slot_ids.npy`. Recomputing with `np.argsort` over tied
    neighbour distances is UNSTABLE -- 382/384 channels have ties, two environments agreed
    on 32/384 rows, and the mispairing moved 41.8% of slots by up to 80 um. It is invisible
    to validation because corr(slot distance, ptp) is identical under every tie permutation.
    """
    p = R / "channel_slot_ids.npy"
    if p.exists():
        look = np.load(p).astype(np.int64)
    else:
        raise FileNotFoundError(
            f"{p} missing -- refusing to recompute the slot order with an unstable argsort")
    anchors = np.zeros((len(ch), 3))
    anchors[:, :2] = ch[look].mean(1)
    return look, anchors


def collate(batch):
    Y = torch.stack([b[0] for b in batch])
    xy = torch.stack([b[1] for b in batch])
    idx = torch.tensor([b[2] for b in batch])
    return Y, xy, idx
