"""The analytic SLT decoder, as a differentiable layer.

This is the piece the network is wrapped AROUND, not a piece the network replaces.
Everything here is a model invariant carried over from `collision/base_implementation`
(see ../../SLT_NN_DESIGN.md sec 6); none of it is a preprocessing convenience:

  * spatial footprints are unit-norm over the C contacts   -> fixes the g <-> a scale
  * temporal atoms are unit-norm over T                    -> fixes the Omega <-> coeff scale
  * shifts ZERO PAD and then renormalise, never wrap       -> energy leaving the window is lost
  * depth uses the IDENTIFIABLE monopole                   -> mu in R^2, z sets the falloff SHAPE
  * amplitudes are non-negative

`shift_fractional` reduces EXACTLY to the reference integer `shift_bank` at integer tau,
which is what makes the NN0 parity check meaningful.
"""
from __future__ import annotations

import torch


def monopole_id(mu_xy: torch.Tensor, z: torch.Tensor,
                contact_xy: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Unit-norm spatial footprint of the IDENTIFIABLE monopole.

        g_c = z / sqrt(||d_c - mu_xy||^2 + z^2)

    mu_xy      (..., 2)      lateral position, anchor-relative um
    z          (...,)        depth; sets the falloff SHAPE, so it is identifiable
    contact_xy (..., C, 2)   contact offsets from the same anchor, um
    returns    (..., C)      unit norm over C

    The ordinary `monopole` kernel carries mu_z AND sigma, but after this normalisation
    the footprint depends on them only through rho = sqrt(mu_z^2 + sigma^2): the two span
    a flat direction and the optimiser slides down it (sigma median 18.3 -> 0.5, 294/512
    atoms pinned on the clamp). Do not offer the network that ridge.
    """
    d2 = ((contact_xy - mu_xy.unsqueeze(-2)) ** 2).sum(-1)          # (..., C)
    g = z.unsqueeze(-1) / torch.sqrt(d2 + z.unsqueeze(-1) ** 2 + eps)
    return g / g.norm(dim=-1, keepdim=True).clamp_min(eps)


def shift_fractional(psi: torch.Tensor, tau: torch.Tensor,
                     eps: float = 1e-8) -> torch.Tensor:
    """Zero-padded, renormalised, differentiable fractional shift.  out[t] = psi[t - tau].

    psi  (..., T)   unit-norm atom
    tau  (...,)     shift in samples, may be fractional and is differentiable
    returns (..., T)

    Sign convention matches `unified.shift_bank` exactly: positive tau DELAYS the atom.
    Linear interpolation is exact at integer tau, so this reduces to the reference bank
    row for integer inputs -- the property NN0 parity relies on. Samples pulled from
    outside [0, T) contribute zero (never wrapped: `torch.roll` leaves a hard seam, mean
    |diff| 7x the local baseline), and the result is renormalised so `captured` stays on
    one scale for every atom, exactly as the bank does.
    """
    T = psi.shape[-1]
    t = torch.arange(T, device=psi.device, dtype=psi.dtype)
    src = t - tau.unsqueeze(-1)                                     # (..., T)
    i0 = torch.floor(src)
    frac = (src - i0).unsqueeze(-2)                                 # (..., 1, T)
    i0 = i0.long()

    def gather(idx):
        ok = (idx >= 0) & (idx < T)
        v = torch.gather(psi, -1, idx.clamp(0, T - 1))
        return v * ok.to(psi.dtype)

    out = gather(i0) * (1.0 - frac.squeeze(-2)) + gather(i0 + 1) * frac.squeeze(-2)
    return out / out.norm(dim=-1, keepdim=True).clamp_min(eps)


def shift_integer(psi: torch.Tensor, tau: torch.Tensor,
                  eps: float = 1e-8) -> torch.Tensor:
    """The reference integer shift, kept as the parity oracle for `shift_fractional`."""
    T = psi.shape[-1]
    t = torch.arange(T, device=psi.device)
    idx = t - tau.unsqueeze(-1).long()
    ok = (idx >= 0) & (idx < T)
    out = torch.gather(psi, -1, idx.clamp(0, T - 1)) * ok.to(psi.dtype)
    return out / out.norm(dim=-1, keepdim=True).clamp_min(eps)


def components(mu_xy, z, psi, contact_xy):
    """Per-source unit spatial and temporal factors.

    mu_xy (B,R,2) · z (B,R) · psi (B,R,T) already shifted · contact_xy (B,C,2)
    returns h (B,R,C), psi (B,R,T)
    """
    h = monopole_id(mu_xy, z, contact_xy.unsqueeze(1))
    return h, psi


def reconstruct(h: torch.Tensor, psi: torch.Tensor, amp: torch.Tensor) -> torch.Tensor:
    """Yhat (B,C,T) = sum_r amp_r * outer(h_r, psi_r)."""
    return torch.einsum("brc,brt,br->bct", h, psi, amp)


def dc_remove(Y: torch.Tensor) -> torch.Tensor:
    """Per-channel per-spike DC removal -- MANDATORY, not a convenience.

    65.5% of raw waveform energy is per-channel per-spike DC offset and 89.1% of spikes
    carry BOTH signs of it across their 10 contacts. With g >= 0 and one shared time
    course per source, the model cannot produce channel-dependent sign, so the DC must
    go. It also more than halves the separable-model floor (free rank-1 nMSE 0.2285 raw
    -> 0.1029 DC-removed).
    """
    return Y - Y.mean(dim=-1, keepdim=True)


def monopole_zsig(mu_xy: torch.Tensor, z: torch.Tensor, sigma: torch.Tensor,
                  contact_xy: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """EXP 43B: the LEGACY monopole with z and sigma carried SEPARATELY.

        g_c = sigma / sqrt(||d_c - mu_xy||^2 + z^2 + sigma^2)

    ⚠️ This is deliberately the NON-identifiable kernel. After the unit-norm over C the
    footprint depends on (z, sigma) only through rho = sqrt(z^2 + sigma^2) -- exactly the
    ridge `monopole_id` exists to remove (see its docstring). It is provided so 43B can test
    whether the redundant parameterisation trains stably, and so (z, sigma) drift at constant
    rho_eff can be measured rather than argued.
    """
    d2 = ((contact_xy - mu_xy.unsqueeze(-2)) ** 2).sum(-1)
    g = sigma.unsqueeze(-1) / torch.sqrt(d2 + (z ** 2 + sigma ** 2).unsqueeze(-1) + eps)
    return g / g.norm(dim=-1, keepdim=True).clamp_min(eps)
