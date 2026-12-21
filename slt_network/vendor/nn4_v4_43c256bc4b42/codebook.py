"""NN4 slow learning: trusted sources teach Omega, Omega teaches phi (spec 12-22).

The whole file runs under no_grad. It never touches theta_NN and never touches the spatial
dictionary -- it consumes a forward pass and returns a candidate temporal state, which
`propose_and_accept` then tests and either installs or rolls back.

The learning hierarchy, and the order matters:

    session spikes -> trusted inferred sources -> Omega -> phi

phi is NOT predicted by the Transformer. It is the leading right singular vector of the atoms
assigned to it, which is what makes the mothers a summary of the codebook rather than a second
free parameter set.
"""
from __future__ import annotations

import numpy as np
import torch

from slt_temporal import project_cone, fix_polarity
from sltnn import amplitude as A
from sltnn import decoder as Dec


# --------------------------------------------------------------- trusted sources (spec 12)
@torch.no_grad()
def loo_gain(out, sweeps: int = 60) -> torch.Tensor:
    """G_r = C_full - C_{-r}, leave-one-out WITH REFIT of the surviving amplitudes.

    ⚠️ `sweeps` defaults to 60, NOT the model's 12. At 12 the refit is incomplete often
    enough that a nominally non-negative gain comes out NEGATIVE on 0.19% of sources, worst
    -1.07e-02 -- larger than any threshold we would sweep. 60 sweeps takes it to 0.09% and
    -1.5e-03. The model itself keeps 12; this is a diagnostic and can afford the cost.

    The spec writes G_r = L_{-r} - L_full (error increase). Since L = ||Y||^2 - C, that is
    exactly C_full - C_{-r}. Same quantity, same sign, no conversion needed.
    """
    G, rhs, amp = out["G"], out["rhs"], out["amp"]
    R = amp.shape[1]
    cap = A.captured_energy(amp, G, rhs)
    gains = torch.zeros_like(amp)
    for r in range(R):
        keep = torch.ones(R, dtype=torch.bool, device=G.device)
        keep[r] = False
        Gk, rk = G[:, keep][:, :, keep], rhs[:, keep]
        ak = A.nnls(Gk, rk, sweeps=sweeps)
        gains[:, r] = cap - A.captured_energy(ak, Gk, rk)
    return gains


@torch.no_grad()
def trusted_mask(gains: torch.Tensor, amp: torch.Tensor, mode: str,
                 gamma: float = 0.2) -> torch.Tensor:
    """Which sources may teach Omega. (B,R) bool. The three arms of spec 28.

      all       every active source, SLT parity                       -> NN4-A
      dominant  r* = argmax_r G_r only, no threshold hyperparameter   -> NN4-B  (baseline)
      vr        v_r = G_r / max_j G_j > gamma                         -> NN4-C

    A source with amp <= 0 never teaches under any arm: NNLS zeroed it, so it explains
    nothing and its "evidence" would be whatever the other sources left behind.
    """
    active = amp > 0
    if mode == "all":
        return active
    if mode == "dominant":
        m = torch.zeros_like(active)
        safe = gains.masked_fill(~active, float("-inf"))
        m[torch.arange(len(gains), device=gains.device), safe.argmax(1)] = True
        return m & active
    if mode == "vr":
        top = gains.amax(1, keepdim=True).clamp_min(1e-12)
        return ((gains / top) > gamma) & active
    raise ValueError(f"unknown trusted-source mode {mode!r}")


# --------------------------------------------------------------- evidence (spec 13-16)
@torch.no_grad()
def accumulate(Y, out, trusted, M: int, C=None, W=None, counts=None):
    """Add this batch's trusted sources into the per-atom accumulators.

    For each trusted source r of spike s, in order (spec 13-16):

        Y_r      = Y - sum_{j != r} a_j h_j     the signal r is responsible for
        u_r      = g_r^T Y_r                    collapse SPACE, keep time   (90,)
        utilde_r = S_{-tau_r} u_r               undo r's own lag, ZERO-PADDED
        C[q_r]  += a_r * utilde_r               into the atom r actually chose

    Un-shifting before accumulating is what stops two spikes that used the same atom at
    different lags from smearing its learned shape into a broader, blunter waveform.
    """
    B, Cc, T = Y.shape
    dev = Y.device
    if C is None:
        C = torch.zeros(M, T, dtype=torch.float64, device=dev)
        W = torch.zeros(M, dtype=torch.float64, device=dev)
        counts = torch.zeros(M, dtype=torch.long, device=dev)

    g, psi, amp, tau, atom = (out["g_src"], out["psi_src"], out["amp"],
                              out["tau"], out["atom"])
    R = amp.shape[1]
    # full model: (B,C,T) = sum_r a_r (g_r outer psi_r)
    full = torch.einsum("brc,brt,br->bct", g, psi, amp)
    for r in range(R):
        sel = trusted[:, r]
        if not bool(sel.any()):
            continue
        # spec 13: remove everything the OTHER sources explain, not everything the model does
        own = torch.einsum("bc,bt,b->bct", g[sel, r], psi[sel, r], amp[sel, r])
        Y_r = Y[sel] - (full[sel] - own)
        u = torch.einsum("bc,bct->bt", g[sel, r], Y_r)            # spec 14
        u = Dec.shift_fractional(u.unsqueeze(1), -tau[sel, r].unsqueeze(1)).squeeze(1)
        w = amp[sel, r].double()                                   # spec 16: SLT amplitude
        q = atom[sel, r].long()
        C.index_add_(0, q, u.double() * w[:, None])
        W.index_add_(0, q, w)
        counts.index_add_(0, q, torch.ones_like(q))
    return C, W, counts


# --------------------------------------------------------------- proposals (spec 17-21)
@torch.no_grad()
def propose_omega(C, counts, omega_old, phi, assign, cos_max):
    """Omega_q^prop proportional to C_q, unit-normalised, projected into its mother's cone.

    ⚠️ spec 17: an atom that received NO trusted assignments KEEPS ITS INCUMBENT. Do not
    invent an update from an empty accumulator -- under dominant-only teaching some atoms
    legitimately get no evidence in a period, and normalising a zero vector would hand them
    an arbitrary direction (and then the cone projection would make it look deliberate).
    """
    new = omega_old.clone()
    for q in range(len(omega_old)):
        if int(counts[q]) == 0 or float(C[q].norm()) <= 0:
            continue
        v = C[q].float()
        new[q] = project_cone(v / v.norm().clamp_min(1e-9), phi[assign[q]], cos_max)
    return new


@torch.no_grad()
def refit_phi(omega_new, W, assign, phi_old):
    """phi_p = leading right singular vector of its own atoms, weighted by usage (spec 18),
    then SIGN-ANCHORED to the incumbent (spec 19).

    ⚠️ The sign anchor is not cosmetic. V_1 and -V_1 are equally valid singular vectors, but
    a_r >= 0 makes them inequivalent to the generative model, and `fix_polarity`'s
    global-extremum test does NOT pin orientation for a biphasic shape -- upstream measured a
    prototype landing 146 deg from its predecessor and still passing. Every atom in that
    group then fails `c @ phi < 0` inside project_cone, gets negated, and under nonneg=True
    can no longer represent its spikes: the proposal scores worse every iteration and the
    codebook never learns at all.
    """
    new = phi_old.clone()
    for p in range(len(phi_old)):
        grp = torch.nonzero(assign == p, as_tuple=False).squeeze(1)
        if len(grp) == 0:
            continue
        Wg = (omega_new[grp] * W[grp].float().clamp_min(1e-9)[:, None]).double()
        if float(Wg.abs().sum()) <= 0:
            continue
        _, _, Vh = torch.linalg.svd(Wg, full_matrices=False)
        new[p] = Vh[0].float()
    new = fix_polarity(new)
    flip = (new * phi_old).sum(1) < 0
    new[flip] = -new[flip]
    return new


@torch.no_grad()
def interp_state(omega_old, omega_prop, phi_old, phi_prop, assign, cos_max, alpha):
    """One backtracking rung. Omega and phi move TOGETHER and the cone is enforced against
    phi^alpha, never phi^prop (spec 21).

    ⚠️ Enforcing against phi^prop is a real bug upstream fixed: alpha -> 0 then does NOT
    recover the incumbent, it returns project_cone(omega_old, NEW phi). Measured on M=36 the
    refit mother rotates 28.98 deg, putting 14 of 36 incumbent atoms outside a 35 deg cone;
    they are hard-clamped to the cone edge and add a floor of +0.0169 nMSE that never
    vanishes with alpha. No step is ever small enough to accept because no step is ever
    actually small.
    """
    phi_a = (1 - alpha) * phi_old + alpha * phi_prop
    phi_a = phi_a / phi_a.norm(dim=1, keepdim=True).clamp_min(1e-9)
    om_a = (1 - alpha) * omega_old + alpha * omega_prop
    om_a = torch.stack([project_cone(om_a[q], phi_a[assign[q]], cos_max)
                        for q in range(len(om_a))])
    return om_a, phi_a
