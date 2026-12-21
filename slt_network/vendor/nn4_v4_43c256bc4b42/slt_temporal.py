"""SLT temporal machinery, VENDORED for NN4.

⚠️ PROVENANCE. These functions are copied VERBATIM from
    SLT_ICLR/spatial_gate_and_mother_spikes/spiketensor/unified.py
(the newest copy — the one whose `init_prototypes` was fixed on 2026-09-09 to use spherical
k-means over real waveforms instead of jittered duplicates of prototype 0, and whose
`init_atoms_cone` picks the polarity pool by the prototype's OWN polarity). They are copied
rather than imported for two reasons:

  1. that directory belongs to the mother-spike campaign and has a live owner with queued
     jobs; NN4 must not be able to change behaviour under it, or be changed by it.
  2. there are at least four diverged `spiketensor` copies in this tree, and
     `collision/base_implementation`'s `init_prototypes` STILL has the duplicate-plus-noise
     P>2 path. Importing "spiketensor" by name is how you silently get the wrong one.

If the upstream copy changes, re-vendor deliberately and re-run `v4_init.py --parity`.
"""
from __future__ import annotations
import numpy as np
import torch


def project_cone(c: torch.Tensor, phi: torch.Tensor, cos_max: float) -> torch.Tensor:
    """Closest unit vector to `c` within the cone of half-angle acos(cos_max) about phi."""
    c = c / c.norm().clamp_min(1e-9)
    if float(c @ phi) < 0:                    # a cone is one-sided: keep the polarity
        c = -c
    cosang = float(c @ phi)
    if cosang >= cos_max:
        return c
    perp = c - cosang * phi
    n = perp.norm()
    if float(n) < 1e-9:
        return phi.clone()
    sin_max = float(np.sqrt(max(1.0 - cos_max ** 2, 0.0)))
    return cos_max * phi + sin_max * (perp / n)


def fix_polarity(protos: torch.Tensor) -> torch.Tensor:
    """Prototype 0 positive-going, 1 negative-going; others as found."""
    out = protos.clone()
    for p in range(len(out)):
        ext = out[p][out[p].abs().argmax()]
        if (ext < 0) == (p % 2 == 0):
            out[p] = -out[p]
    return out / out.norm(dim=1, keepdim=True).clamp_min(1e-9)


def _spherical_kmeans(X, k, seed, iters=25):
    """PORT (am15577): runs on CPU whatever device X arrives on. torch.multinomial
    rejects a CPU Generator against CUDA input, and a device-matched generator would
    draw a DIFFERENT sequence -- so a GPU run would no longer seed identically to a
    CPU one. This is a one-time init over <=n_fit rows x 90 samples; the caller moves
    the result back. Cost is negligible, comparability is not."""
    X = X.detach().to("cpu")
    g = torch.Generator().manual_seed(seed)
    n = len(X)
    if n <= k:
        return X.clone() if n else torch.zeros(k, X.shape[1])
    cs = [X[torch.randint(n, (1,), generator=g).item()]]
    for _ in range(k - 1):
        d = 1.0 - (X @ torch.stack(cs).T).abs().max(1).values
        p = (d.clamp_min(0) ** 2)
        cs.append(X[int(torch.multinomial(p / p.sum().clamp_min(1e-12), 1,
                                          generator=g))])
    Cm = torch.stack(cs)
    for _ in range(iters):
        lab = (X @ Cm.T).argmax(1)
        for j in range(k):
            m = lab == j
            if bool(m.any()):
                v = X[m].mean(0); Cm[j] = v / v.norm().clamp_min(1e-9)
    return Cm


def _peak_align(w: torch.Tensor, peak: torch.Tensor, T: int, t_ref: int) -> torch.Tensor:
    """Peak-align to T//2 by a ZERO-PADDED shift, never a circular roll.

    Aligns each waveform's trough to `t_ref`, NOT to T//2. FIX (am15577): upstream used
    torch.roll here, which WRAPS -- a hard seam at sample 14 in every prototype and
    seeded atom (measured: mean |diff| 7x the local baseline). Zero-padding matches the
    convention shift_bank already uses in this same module.
    """
    out = torch.zeros_like(w)
    for j in range(len(w)):
        s = int(t_ref - peak[j])
        if s >= 0:
            out[j, s:] = w[j, :T - s] if s else w[j]
        else:
            out[j, :T + s] = w[j, -s:]
    return out
