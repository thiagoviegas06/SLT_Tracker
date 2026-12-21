"""NN4 inference network — v3's architecture, with a SWAPPABLE temporal codebook.

⚠️ This file is `../v3/exp/exp_model.py` with exactly two changes, and no others. NN4's whole
point is that the codebook learns while the *architecture* does not, so any drift here would
confound the experiment.

  1. `omega` is registered as a plain buffer that `set_codebook()` replaces in place. In v3 it
     was a frozen constant baked in at construction. It is STILL not an nn.Parameter and never
     receives a gradient -- the slow loop in codebook.py replaces it between training phases
     (spec 23). `phi` (the two mothers) and `assign` (atom -> mother, q mod 2, never updated)
     ride along so a checkpoint reconstructs the decoder on its own (spec 25).
  2. `forward()` additionally returns `g` and `psi` per source, which the codebook update needs
     for the spatial projection (spec 14) and the un-shift (spec 15). v3 returned only the
     stacked `h`/`psi` used by the Gram; these are the same tensors, exposed.

The spatial dictionary stays exactly as v3 had it: frozen footprints, frozen candidate_pos,
one-hot selection out of 512 (spec 6). Stage 1 never runs again after it is done.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from sltnn import amplitude as A
from sltnn import decoder as Dec

if torch.cuda.is_available():          # flash SDPA fails at seq_len=10 on H100
    try:
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    except Exception:
        pass


class _STEClip(torch.autograd.Function):
    """Clip in the forward pass, identity in the backward pass.

    ⚠️⚠️ DO NOT write this as the usual one-liner `x + (x.clamp(lo, hi) - x).detach()`.
    That form is exact only while |x| stays near the bound. Once the head runs away it is
    catastrophic cancellation in float32: at x = 4.5e4 with a bound of 45 the forward value
    is 4.5e4 + (-44955), which keeps ~0.004 of error, and by x ~ 1e6 the returned tau is
    garbage and the gradient explodes with it (observed: g_raw 5.4e6 against a true loss
    slope that never exceeds 0.025, run ins45_steclip_s3, diverging from step 4709).
    tanh HIDES this, because sech^2 -> 0 damps whatever comes back -- so the bug only
    appears in the arm it invalidates. Returning the clamp directly has no subtraction and
    no cancellation at any magnitude.
    """

    @staticmethod
    def forward(ctx, x, lo, hi):
        return x.clamp(lo, hi)

    @staticmethod
    def backward(ctx, g):
        return g, None, None


@dataclass
class V4Config:
    R: int = 4
    N: int = 512            # frozen spatial atoms -> (x, y, rho)
    M: int = 64             # frozen temporal codebook rows
    T: int = 90
    C: int = 10
    d_model: int = 128
    n_heads: int = 4        # spec sec 5
    n_layers: int = 1       # spec sec 5: ONE encoder block
    d_ff: int = 256
    dropout: float = 0.0
    geom_hidden: int = 32   # spec sec 2: 2 -> 32 -> 128
    geom_scale: float = 50.0   # one fixed PHYSICAL scale, identical for NP1.0 / NP2.0,
                               # so real pitch differences reach the network undistorted
    tau_max: float = 45.0   # E1  lag range
    # ⚠️⚠️ DEFAULT CHANGED 2026-09-20: was True (one tau per CANDIDATE atom, v3 spec sec 9).
    # Replicated at n=3: per-atom tau costs 24.2 effective atoms AND reconstruction.
    #     per-atom  eff 14.5 +- 5.4   VE 0.5512
    #     shared    eff 38.7 +- 1.6   VE 0.5596     every seed better on BOTH
    # Mechanism: a per-candidate shift lets the network re-time a few favourite atoms instead
    # of learning when to use the others, so it never needs to switch. Restricting the RANGE
    # does not help (tau +-10, still per-atom, only reaches 22.6) -- only removing per-atom-ness
    # does. The original 16-arm ablation scored this axis at -0.047 dom_r, inside noise, and
    # kept the bad setting: the read-out could not see a 2.7x codebook collapse.
    lag_per_atom: bool = False   # E3  True = tau_{r,q} per atom | False = one tau_r
    # ⭐ q_mode: how the temporal atom is CHOSEN.
    #   "learned"  argmax of score_q(ctx) -- an MLP infers which atom probably fits
    #   "analytic" argmax of max(<R_r, g (x) S_tau psi_q>, 0)^2 -- MEASURE which atom fits
    # The analytic branch is exactly SLT's own candidate score (unified.py:528-533) restricted
    # to the (n, tau) slice the NN has already chosen. Verified: given SLT's n and tau it
    # reproduces SLT's q on 100.0% of spikes, at 1.62 us/spike vs 67.73 for the full search.
    # No SLT labels are used -- the score is reconstruction improvement, self-supervised.
    #   "search"   argmax over q AND tau JOINTLY, both measured against the residual.
    #              tau stops being a learned variable at all: the NN predicts only n.
    #              Exp 33/34 showed every boundary-side fix (zero-init, tau_max, removing
    #              tanh saturation) fails to stop tau railing, while analytic q reaches
    #              59.8/60.6 effective atoms WHEN tau happens to be sane. So the failing
    #              component is the regression h(Y) -> tau, not the codebook, not NNLS,
    #              and not q. SLT never regresses the lag -- it SEARCHES it. This mode
    #              does the same: (q*, tau*) = argmax_{q,tau} <u, S_tau psi_q>, clamped
    #              at 0, exactly SLT's own criterion extended over the shift axis.
    q_mode: str = "learned"
    # grid spacing for q_mode="search"; the grid is [-tau_max, tau_max] inclusive.
    # 64 atoms x 41 shifts = 2624 candidates/source, a rounding error next to the SLT's
    # full spatial x temporal search.
    tau_grid_step: float = 1.0
    # ⭐ tau_zero_init: zero the FINAL layer of raw_tau so tau == 0 at step 0.
    # The codebook waveforms are already centred, so tau is meant to be a small timing
    # correction -- not a switch that throws a source 45 samples off the spike. With
    # analytic q, 3 of 4 seeds railed tau at +-45 on sources 1-2 (rail occupancy up to
    # 99.8%, sd 0.15), source-1 VE collapsing 0.396 -> 0.060. This tests whether that is a
    # bad-basin problem (zero-init fixes it) or an active optimisation incentive (it does not).
    tau_zero_init: bool = False
    # ⭐⭐ tau_param: HOW tau is bounded. Exp 32 measured the mechanism behind rail episodes:
    #   tau = tau_max * tanh(u)  =>  dtau/du = tau_max * sech^2(u) -> 0 at the boundary.
    # Railing therefore kills the gradient that would bring tau back: on railing sech^2 falls
    # to 0.20x and the parameter gradient to 0.18x; on recovery they rise 3.10x and 3.03x --
    # the two track each other to two digits in both directions. The forced-tau sweep showed
    # the loss minimum is at tau=0 for 10/10 checkpoints INCLUDING every railed one, so the
    # objective never wanted the rail; only the parameterisation kept it there.
    #   "steclip"  tau = clip(tau_max * u, +-tau_max), straight-through  =>  dtau/du = tau_max
    # ⚠️ The tau_max FACTOR is deliberate. Plain clip(u) has dtau/du = 1, which would also
    # change the effective learning rate on the tau head by 45x and make this a two-variable
    # change. With the factor, steclip and tanh agree to first order at u=0 (tanh(u) ~ u) and
    # differ ONLY in whether the gradient survives at the boundary.
    tau_param: str = "tanh"      # "tanh" | "steclip"
    lag_quantise: bool = False   # E2  True = straight-through round to integer samples
    geom_mode: str = "peak"      # E6/E7  "peak" | "centroid" | "none"
    min_sep: float = 0.0         # E13 0 = off
    temp: float = 1.0
    temp_final: float = 0.2
    nnls_sweeps: int = 12
    # ⭐ NN4-CONTINUOUS-SPATIAL ABLATION (not part of the NN4 reference definition).
    # "discrete"   n in {1..512} from the frozen Stage-1 dictionary  <- NN4 reference
    # "continuous" (x, y, rho) predicted directly, as NN2 did        <- the ablation
    # Bounds are NN2's own: span_xy 150 = the dictionary lattice span; rho in [0.5, 60],
    # 0.5 being the sigma-floor value and 60 what a 10-contact neighbourhood can constrain.
    #   "continuous_zsig"  EXP 43B: predict (x, y, z, sigma) and build the footprint with the
    #                       LEGACY monopole  g = sigma / sqrt(dxy^2 + z^2 + sigma^2).
    # ⚠️ This is the same reconstruction FAMILY as 43A, because after the unit-norm the
    # footprint depends on (z, sigma) only through rho = sqrt(z^2 + sigma^2). It is run to
    # test whether the redundant parameterisation trains stably despite that flat direction,
    # NOT because it buys expressiveness. Track z, sigma and rho_eff separately: drift in
    # (z, sigma) at constant rho_eff is direct empirical evidence of non-identifiability.
    spatial_mode: str = "discrete"
    span_xy: float = 150.0
    rho_min: float = 0.5
    rho_max: float = 60.0
    cond_on_n: bool = True  # see the docstring
    cond_dim: int = 64


class V4Net(nn.Module):
    def __init__(self, cfg: V4Config, footprints, candidate_pos, cfg_id_by_channel,
                 omega, phi=None, assign=None):
        super().__init__()
        self.cfg = cfg
        # --- Stage-1 spatial dictionary: FROZEN FOREVER (spec 2). Never an nn.Parameter,
        # never replaced by set_codebook(). NN4 learns which atom to select, not where it is.
        self.register_buffer("foot", torch.as_tensor(footprints, dtype=torch.float32))
        self.register_buffer("cpos", torch.as_tensor(candidate_pos, dtype=torch.float32))
        self.register_buffer("cfg_id", torch.as_tensor(cfg_id_by_channel, dtype=torch.long))
        # --- Stage-2 temporal state: frozen DURING NN training, swapped BETWEEN phases.
        om = torch.as_tensor(omega, dtype=torch.float32)
        self.register_buffer("omega", om / om.norm(dim=-1, keepdim=True).clamp_min(1e-8))
        if phi is None:                       # P=2 mothers (spec 3); real init in v4_init.py
            phi = torch.zeros(2, cfg.T)
        self.register_buffer("phi", torch.as_tensor(phi, dtype=torch.float32))
        if assign is None:                    # c(q) = q mod 2, and NEVER updated (spec 3)
            assign = torch.arange(cfg.M) % len(self.phi)
        self.register_buffer("assign", torch.as_tensor(assign, dtype=torch.long))

        d = cfg.d_model
        self.f_wave = nn.Linear(cfg.T, d)                     # shared across all contacts
        self.f_geom = nn.Sequential(nn.Linear(2, cfg.geom_hidden), nn.GELU(),
                                    nn.Linear(cfg.geom_hidden, d))
        layer = nn.TransformerEncoderLayer(d_model=d, nhead=cfg.n_heads,
                                           dim_feedforward=cfg.d_ff, dropout=cfg.dropout,
                                           activation="gelu", batch_first=True,
                                           norm_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=cfg.n_layers)

        self.queries = nn.Parameter(torch.randn(cfg.R, d) * 0.02)
        self.head = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Linear(d, d), nn.GELU())
        self.score_n = nn.Linear(d, cfg.N)
        self.emb_n = nn.Embedding(cfg.N, cfg.cond_dim)
        if cfg.spatial_mode == "continuous_zsig":
            # 4 outputs: x, y, z, sigma. emb takes (x, y, rho_eff) so the conditioning
            # dimensionality matches the other modes exactly.
            self.head_xyz = nn.Linear(d, 4)
            self.emb_xyz = nn.Linear(3, cfg.cond_dim)
        elif cfg.spatial_mode == "continuous":
            # (x, y, rho) instead of a 512-way choice. `emb_xyz` preserves the CONDITIONAL
            # structure: score_q must still see the spatial decision, or this ablation would
            # silently also remove the q|n conditioning that v3 established matters.
            self.head_xyz = nn.Linear(d, 3)
            self.emb_xyz = nn.Linear(3, cfg.cond_dim)
        cd = cfg.cond_dim if cfg.cond_on_n else 0
        self.score_q = nn.Sequential(nn.Linear(d + cd, d), nn.GELU(), nn.Linear(d, cfg.M))
        self.raw_tau = nn.Sequential(nn.Linear(d + cd, d), nn.GELU(), nn.Linear(d, cfg.M))
        if cfg.tau_zero_init:
            nn.init.zeros_(self.raw_tau[-1].weight); nn.init.zeros_(self.raw_tau[-1].bias)
        self.temp = cfg.temp

    @torch.no_grad()
    def set_codebook(self, omega=None, phi=None):
        """Replace the temporal state between training phases (spec 23).

        In place, so the optimiser's parameter list is untouched -- theta_NN must not be
        reset when the codebook moves. `assign` is deliberately NOT settable: an atom keeps
        its mother for the life of the session.
        """
        if omega is not None:
            om = torch.as_tensor(omega, dtype=torch.float32, device=self.omega.device)
            self.omega.copy_(om / om.norm(dim=-1, keepdim=True).clamp_min(1e-8))
        if phi is not None:
            ph = torch.as_tensor(phi, dtype=torch.float32, device=self.phi.device)
            self.phi.copy_(ph / ph.norm(dim=-1, keepdim=True).clamp_min(1e-8))

    def set_temp(self, t):
        self.temp = float(t)

    def encode(self, Y, geom):
        """(B,C,T) + (B,C,2) -> (B,d). Spec sec 3-5."""
        E = self.f_wave(Y) + self.f_geom(geom / self.cfg.geom_scale)
        return self.enc(E).mean(dim=1)

    def _st(self, logits):
        """Straight-through one-hot: the decoder always sees exactly ONE codebook row,
        never a soft mixture (spec sec 8); the backward pass uses the softmax."""
        w = torch.softmax(logits / max(self.temp, 1e-3), -1)
        idx = logits.argmax(-1)
        hard = torch.zeros_like(w).scatter_(-1, idx.unsqueeze(-1), 1.0)
        return hard + w - w.detach(), idx

    def _psi_bank(self):
        """(M, K, T) every codebook atom at every shift on the grid, plus the grid itself.

        Depends only on omega and tau_max, never on the batch, so it is built once per
        forward and reused by all R sources. omega is a frozen buffer during the fast phase;
        when the codebook moves (slow phase) the next forward rebuilds it.
        """
        cfg = self.cfg
        grid = torch.arange(-cfg.tau_max, cfg.tau_max + 1e-6, cfg.tau_grid_step,
                            device=self.omega.device, dtype=self.omega.dtype)
        M, T, K = self.omega.shape[0], self.omega.shape[1], grid.numel()
        om = self.omega.unsqueeze(1).expand(M, K, T)
        return Dec.shift_fractional(om, grid.unsqueeze(0).expand(M, K)), grid

    def _tau_from_raw(self, u):
        """Map the raw head output to a bounded lag. See V4Config.tau_param."""
        tm = self.cfg.tau_max
        if self.cfg.tau_param == "steclip":
            return _STEClip.apply(tm * u, -tm, tm)
        return tm * torch.tanh(u)

    def forward(self, Y, chan, geom):
        cfg, B = self.cfg, Y.shape[0]
        Hb = self.foot[self.cfg_id[chan]]                      # (B,C,N) frozen footprints
        hY = self.encode(Y, geom)                              # spec sec 6
        bank = self._psi_bank() if cfg.q_mode == "search" else None
        resid, per_slot = Y, []
        gs, psis, idn, idq, taus, xyz, zs = [], [], [], [], [], [], []

        for r in range(cfg.R):
            hR = self.encode(resid, geom)
            z = self.head(torch.cat([hY, hR, self.queries[r].expand(B, -1)], -1))

            if cfg.spatial_mode == "continuous_zsig":
                raw = self.head_xyz(z)
                xy = cfg.span_xy * torch.tanh(raw[:, :2])
                # same bounds as rho in 43A, applied to each of z and sigma separately
                zz = cfg.rho_min + (cfg.rho_max - cfg.rho_min) * torch.sigmoid(raw[:, 2])
                sg = cfg.rho_min + (cfg.rho_max - cfg.rho_min) * torch.sigmoid(raw[:, 3])
                g = Dec.monopole_zsig(xy, zz, sg, geom)
                in_ = torch.zeros(B, dtype=torch.long, device=Y.device)
                rho_eff = torch.sqrt(zz ** 2 + sg ** 2)
                pos_r = torch.cat([xy, rho_eff[:, None]], -1)
                zs.append(torch.stack([zz, sg], -1))
                ctx = torch.cat([z, self.emb_xyz(pos_r)], -1) if cfg.cond_on_n else z
                xyz.append(pos_r)
            elif cfg.spatial_mode == "continuous":
                raw = self.head_xyz(z)
                xy = cfg.span_xy * torch.tanh(raw[:, :2])
                rho = cfg.rho_min + (cfg.rho_max - cfg.rho_min) * torch.sigmoid(raw[:, 2])
                g = Dec.monopole_id(xy, rho, geom)         # unit-norm inside the kernel
                in_ = torch.zeros(B, dtype=torch.long, device=Y.device)   # no atom index
                pos_r = torch.cat([xy, rho[:, None]], -1)
                ctx = torch.cat([z, self.emb_xyz(pos_r)], -1) if cfg.cond_on_n else z
                xyz.append(pos_r)
            else:
                ln = self.score_n(z)                               # spec sec 7
                if cfg.min_sep > 0 and r:      # E13: the SLT's one shipped gate
                    dd = torch.cdist(self.cpos.unsqueeze(0).expand(B, -1, -1),
                                     torch.stack([self.cpos[i] for i in idn], 1))
                    ln = ln.masked_fill((dd < cfg.min_sep).any(-1), float("-inf"))
                wn, in_ = self._st(ln)
                g = torch.einsum("bcn,bn->bc", Hb, wn)             # unit-norm by construction

                ctx = torch.cat([z, wn @ self.emb_n.weight], -1) if cfg.cond_on_n else z
            if cfg.q_mode == "search":
                # ⭐⭐ NO learned tau. Measure every (atom, shift) pair against the residual
                # and take the best -- SLT's criterion, over the shift axis as well.
                psi_bank, tau_grid = bank                                  # (M,K,T), (K,)
                K = tau_grid.numel()
                u = torch.einsum("bc,bct->bt", g, resid)                   # (B,T)
                sc = torch.einsum("bt,mkt->bmk", u, psi_bank).clamp_min(0)
                flat = sc.reshape(B, -1).argmax(1)                         # (B,) over M*K
                psi = psi_bank.reshape(-1, cfg.T)[flat]                    # (B,T)
                iq, tau = flat.div(K, rounding_mode="floor"), tau_grid[flat % K]
                gs.append(g); psis.append(psi); idn.append(in_)
                idq.append(iq); taus.append(tau)
                G_, P_ = torch.stack(gs, 1), torch.stack(psis, 1)
                Gm, rhs = A.gram_rhs(G_, P_, Y)
                a = A.nnls(Gm, rhs, sweeps=cfg.nnls_sweeps)
                per_slot.append(Y - torch.einsum("brc,brt,br->bct", G_, P_, a))
                resid = per_slot[-1]
                continue

            # ⭐ spec sec 9: a continuous lag for EVERY atom, then choose among the
            # already-shifted candidates.
            tau_all = self._tau_from_raw(self.raw_tau(ctx))                # (B,M)
            if not cfg.lag_per_atom:        # E3: one shared lag, broadcast to every atom
                tau_all = tau_all[:, :1].expand(-1, cfg.M)
            if cfg.lag_quantise:            # E2: integer lag, straight-through
                tau_all = tau_all + (tau_all.round() - tau_all).detach()
            psi_all = Dec.shift_fractional(
                self.omega.unsqueeze(0).expand(B, -1, -1), tau_all)        # (B,M,T)
            if cfg.q_mode == "analytic":
                # ⚠️ scored against the CURRENT residual R_r, never the original Y --
                # that is the SLT behaviour this whole line of work has been recovering.
                # g and psi are unit-norm, so max(<R,g(x)psi>,0) IS the optimal non-negative
                # amplitude and its square IS the captured energy: the score is the actual
                # reconstruction improvement, not a proxy.
                u = torch.einsum("bc,bct->bt", g, resid)                   # (B,T)
                sc = torch.einsum("bt,bmt->bm", u, psi_all).clamp_min(0)
                iq = sc.argmax(1)
                # the INDEX is non-differentiable (as with any argmax), but psi still carries
                # gradient to tau through psi_all, and g to the encoder through reconstruction.
                psi = psi_all[torch.arange(B, device=Y.device), iq]
                tau = tau_all[torch.arange(B, device=Y.device), iq]
            else:
                wq, iq = self._st(self.score_q(ctx))                        # (B,M)
                psi = torch.einsum("bm,bmt->bt", wq, psi_all)
                tau = (wq * tau_all).sum(-1)

            gs.append(g); psis.append(psi); idn.append(in_); idq.append(iq); taus.append(tau)
            G_, P_ = torch.stack(gs, 1), torch.stack(psis, 1)
            Gm, rhs = A.gram_rhs(G_, P_, Y)
            a = A.nnls(Gm, rhs, sweeps=cfg.nnls_sweeps)                    # spec sec 11
            per_slot.append(Y - torch.einsum("brc,brt,br->bct", G_, P_, a))
            resid = per_slot[-1]                                           # spec sec 12

        idn = torch.stack(idn, 1)
        pos = (torch.stack(xyz, 1) if cfg.spatial_mode.startswith('continuous')
               else self.cpos[idn])
        return dict(idx_n=idn, atom=torch.stack(idq, 1), tau=torch.stack(taus, 1),
                    pos=pos, xy=pos[..., :2], z=pos[..., 2], rho=pos[..., 2],
                    amp=a, h=G_, psi=P_, G=Gm, rhs=rhs, gate=torch.ones_like(a),
                    Yhat=Y - resid, resid=resid, per_slot_resid=per_slot,
                    # 43B diagnostic: (B,R,2) of (z, sigma). rho_eff is pos[..., 2].
                    z_sigma=(torch.stack(zs, 1) if zs else None),
                    # ADDED for NN4: the codebook update needs the per-source spatial
                    # footprint g_r (spec 14, u_r = g_r^T Y_r) and the shifted waveform
                    # psi_r (spec 15). Same tensors the Gram already consumed, just named.
                    g_src=G_, psi_src=P_)

    def q_logits_for_n(self, Y, chan, geom, n_lab, q_lab=None, tau_lab=None):
        """Teacher-forced q logits: (B, R, M). The selection-fork diagnostic.

        At source r the network is HANDED the SLT's spatial atom `n_lab[:, r]` and asked only
        for q. When `q_lab`/`tau_lab` are supplied the residual is advanced with the SLT's own
        components too, so slot r corresponds to SLT source r by construction and the context
        the q head sees is the SLT's residual state rather than the model's own rollout.

        ⚠️ Inactive SLT sources (q_lab < 0) contribute a ZERO-amplitude component so they
        cannot pollute the residual; the caller masks them out of the loss as well.
        """
        cfg, B, dev = self.cfg, Y.shape[0], Y.device
        Hb = self.foot[self.cfg_id[chan]]
        hY = self.encode(Y, geom)
        resid, logits, gs, psis = Y, [], [], []
        for r in range(cfg.R):
            hR = self.encode(resid, geom)
            z = self.head(torch.cat([hY, hR, self.queries[r].expand(B, -1)], -1))
            nr = n_lab[:, r].clamp(0, cfg.N - 1)
            wn = torch.zeros(B, cfg.N, device=dev).scatter_(1, nr[:, None], 1.0)
            g = torch.einsum("bcn,bn->bc", Hb, wn)
            ctx = torch.cat([z, self.emb_n(nr)], -1) if cfg.cond_on_n else z
            logits.append(self.score_q(ctx))
            if q_lab is None:
                break
            qr = q_lab[:, r].clamp_min(0)
            tr = tau_lab[:, r] if tau_lab is not None else torch.zeros(B, device=dev)
            psi = Dec.shift_fractional(self.omega[qr].unsqueeze(1),
                                       tr.unsqueeze(1)).squeeze(1)
            dead = (q_lab[:, r] < 0).float()[:, None]
            gs.append(g * (1 - dead)); psis.append(psi)
            G_, P_ = torch.stack(gs, 1), torch.stack(psis, 1)
            Gm, rhs = A.gram_rhs(G_, P_, Y)
            amp = A.nnls(Gm, rhs, sweeps=cfg.nnls_sweeps)
            resid = Y - torch.einsum("brc,brt,br->bct", G_, P_, amp)
        if q_lab is None:
            return logits[0].unsqueeze(1)
        return torch.stack(logits, 1)

    def q_ladder(self, Y, chan, geom, n_lab, q_lab, tau_lab, mode):
        """The teacher-forcing ladder: which upstream variable destroys q predictability?

            mode                 spatial atom n        residual trajectory
            slt_n_slt_resid      SLT's (forced)        SLT's components      <- step 1
            nn_n_slt_resid       NN's own score_n      SLT's components      <- step 2
            nn_n_nn_resid        NN's own score_n      NN's own components   <- step 3

        `L_q = -log p(q_SLT_r)` is unchanged at every rung; slot r is always scored against
        SLT source r. Only SLT-generated upstream state is progressively replaced by
        NN-generated state, so a drop between rungs localises the culprit.

        ⚠️ Step 2's residual is built from the SLT's FULL components (its n, q and tau), so the
        residual trajectory is bit-identical to step 1's. The ONLY difference is which n the
        q head is conditioned on. That is what isolates spatial choice from residual drift.
        """
        cfg, B, dev = self.cfg, Y.shape[0], Y.device
        Hb = self.foot[self.cfg_id[chan]]
        hY = self.encode(Y, geom)
        resid, logits, gs, psis = Y, [], [], []
        free_n = mode.startswith("nn_n")
        free_resid = mode.endswith("nn_resid")
        for r in range(cfg.R):
            hR = self.encode(resid, geom)
            z = self.head(torch.cat([hY, hR, self.queries[r].expand(B, -1)], -1))
            if free_n:
                wn, nr = self._st(self.score_n(z))          # the NN picks the spatial atom
                ctx_n = wn @ self.emb_n.weight
            else:
                nr = n_lab[:, r].clamp(0, cfg.N - 1)        # SLT's spatial atom, forced
                wn = torch.zeros(B, cfg.N, device=dev).scatter_(1, nr[:, None], 1.0)
                ctx_n = self.emb_n(nr)
            g_nn = torch.einsum("bcn,bn->bc", Hb, wn)
            ctx = torch.cat([z, ctx_n], -1) if cfg.cond_on_n else z
            lg = self.score_q(ctx)
            logits.append(lg)

            if free_resid:                                   # advance with the NN's OWN pick
                wq, iq = self._st(lg)
                tau_all = self._tau_from_raw(self.raw_tau(ctx))
                psi_all = Dec.shift_fractional(self.omega.unsqueeze(0).expand(B, -1, -1),
                                               tau_all)
                psi_use = torch.einsum("bm,bmt->bt", wq, psi_all)
                g_use = g_nn
            else:                                            # advance with the SLT's
                nl = n_lab[:, r].clamp(0, cfg.N - 1)
                wl = torch.zeros(B, cfg.N, device=dev).scatter_(1, nl[:, None], 1.0)
                g_use = torch.einsum("bcn,bn->bc", Hb, wl)
                ql = q_lab[:, r].clamp_min(0)
                psi_use = Dec.shift_fractional(self.omega[ql].unsqueeze(1),
                                               tau_lab[:, r].unsqueeze(1)).squeeze(1)
                dead = (q_lab[:, r] < 0).float()[:, None]
                g_use = g_use * (1 - dead)
            gs.append(g_use); psis.append(psi_use)
            G_, P_ = torch.stack(gs, 1), torch.stack(psis, 1)
            Gm, rhs = A.gram_rhs(G_, P_, Y)
            amp = A.nnls(Gm, rhs, sweeps=cfg.nnls_sweeps)
            resid = Y - torch.einsum("brc,brt,br->bct", G_, P_, amp)
        return torch.stack(logits, 1), Y - resid

    @torch.no_grad()
    def readout(self, out, gate_thresh: float = 0.5):
        w, pos = out["amp"], out["pos"]
        dom = pos.gather(1, w.argmax(1)[:, None, None].expand(-1, 1, 3)).squeeze(1)
        tot = w.sum(1, keepdim=True).clamp_min(1e-12)
        return dict(dominant=dom, barycenter=(pos * (w / tot).unsqueeze(-1)).sum(1),
                    support=(w > 0).sum(1), weight=w)
