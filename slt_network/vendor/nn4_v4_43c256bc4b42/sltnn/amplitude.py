"""The analytic amplitude solve, kept from the SLT.

The network does NOT predict amplitudes. It proposes the support -- (x,y,z), atom, lag,
gate -- and this layer solves for `a` given that support. Three reasons, all measured:

  * it preserves the exact interaction between overlapping sources. Under the P=2 cone
    prior the codebook Gram is strongly non-orthogonal (mean |off-diag| 0.711 trained,
    0.735 IBL global; 97.5%+ of pairs above 0.5), so ALL sources interact in the refit.
    A network predicting amplitudes independently cannot represent that coupling.
  * it stops the network hiding footprint errors in arbitrary amplitudes.
  * there is no payoff in replacing it: `_nnls` is 12 sweeps of projected Gauss-Seidel,
    approximate, and measured against the enumerable exact optimum it moves VE by ~1e-4
    (raw shortlist) or ~1e-7 (staged) and NEVER changes the selected support.

`nnls` reproduces `unified._nnls` sweep for sweep so NN0 parity is exact.
"""
from __future__ import annotations

import torch


def gram_rhs(h: torch.Tensor, psi: torch.Tensor, Y: torch.Tensor):
    """Support Gram and right-hand side.

    h   (B,R,C) unit-norm spatial footprints
    psi (B,R,T) unit-norm shifted atoms
    Y   (B,C,T) DC-removed waveform
    returns G (B,R,R), rhs (B,R)

    The Gram factorises as a HADAMARD PRODUCT of a spatial and a temporal Gram,

        G_ij = (g_i . g_j) * (psi_i . psi_j) = Gs * Gt,

    so it never touches the time axis in the solver's inner loop. That factorisation is
    the SLT's main efficiency property and is preserved here deliberately.
    """
    Gs = torch.einsum("brc,bsc->brs", h, h)
    Gt = torch.einsum("brt,bst->brs", psi, psi)
    G = Gs * Gt
    rhs = torch.einsum("brc,bct,brt->br", h, Y, psi)
    return G, rhs


def nnls(G: torch.Tensor, rhs: torch.Tensor, sweeps: int = 12) -> torch.Tensor:
    """Batched non-negative least squares by projected Gauss-Seidel.

    Bit-for-bit the same iteration as `unified._nnls`: 12 sweeps, no convergence test,
    diagonal clamped at 1e-9. Left at 12 deliberately -- the shortfall is 3-4 orders
    below every effect it could be confused with, and changing it would break
    comparability with every fit on disk.
    """
    b, k = rhs.shape
    a = torch.zeros_like(rhs)
    diag = torch.diagonal(G, dim1=-2, dim2=-1).clamp_min(1e-9)
    for _ in range(sweeps):
        for j in range(k):
            resid = rhs[:, j] - torch.einsum("bk,bk->b", G[:, j, :], a) + G[:, j, j] * a[:, j]
            a = a.clone()
            a[:, j] = (resid / diag[:, j]).clamp_min(0.0)
    return a


def ridge_solve(G: torch.Tensor, rhs: torch.Tensor, ridge: float = 1e-6) -> torch.Tensor:
    """Signed least squares, for the free/multi-V branch. Not used by the one-hot model."""
    n = G.shape[-1]
    eye = torch.eye(n, dtype=G.dtype, device=G.device)[None]
    return torch.linalg.solve(G + ridge * eye, rhs.unsqueeze(-1)).squeeze(-1)


def captured_energy(a: torch.Tensor, G: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """captured = 2 a.rhs - a G a, the reference's own expression."""
    return 2.0 * (a * rhs).sum(-1) - torch.einsum("br,brs,bs->b", a, G, a)


def sse_from_captured(Y: torch.Tensor, captured: torch.Tensor) -> torch.Tensor:
    """||Y - Yhat||^2 without ever forming Yhat."""
    return (Y * Y).sum((-2, -1)) - captured


def masked_gram(G: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
    """Zero inactive rows/cols and put a unit diagonal there.

    Matches the reference: inactive slots solve to zero and contribute nothing, so a
    spike with support k < R scores exactly as if the model had only k sources.
    """
    m = active.to(G.dtype)
    G = G * m.unsqueeze(-1) * m.unsqueeze(-2)
    eye = torch.eye(G.shape[-1], dtype=G.dtype, device=G.device)[None]
    return G + eye * (1.0 - m).unsqueeze(-1)
