"""NN4 codebook diagnostics (spec 26). Logged at EVERY temporal update, not on request.

⚠️ WHY THIS FILE IS NOT OPTIONAL. The two known failure modes of this codebook are BOTH
invisible to VE and to DREDge:

  * compound atoms -- an atom that is two spikes rather than one. 12 of 64 in the global
    codebook, used by 23.8% of sources, while VE looked fine.
  * codebook collapse -- tightening the cone to 10 deg drove compound atoms to 0 and was
    briefly a "fix", but effective rank fell 4.0 -> 2.1 -> 1.3 of 64 with 26 twin atoms.
    Zero compound atoms and 64 copies of one waveform score the same on both headline
    metrics.

So every update logs both directions at once. `troughs` / `orient` are VENDORED from
spatial_gate_and_mother_spikes/diag_atom_shape.py so the compound counts here are directly
comparable with the SLT campaign's published 12/64; `eff_rank` is vendored from
ibl_codebook/discover_mothers.py for the same reason.
"""
from __future__ import annotations

import numpy as np
import torch

SEP, FRAC = 8, 0.4          # vendored: >=8 samples apart, >=0.4 of the main trough depth


def orient(x):
    return -x if x[np.abs(x).argmax()] > 0 else x


def troughs(x, frac=FRAC, sep=SEP):
    x = orient(x)
    main = np.abs(x).argmax()
    depth = -x[main]
    cand = [i for i in range(1, len(x) - 1)
            if x[i] <= x[i - 1] and x[i] <= x[i + 1] and -x[i] >= frac * depth]
    keep = []
    for i in sorted(cand, key=lambda j: x[j]):
        if all(abs(i - j) >= sep for j in keep):
            keep.append(i)
    return sorted(keep), main, depth


def eff_rank(C: np.ndarray) -> float:
    """Entropy of the Gram spectrum -- vendored from ibl_codebook/discover_mothers.py so the
    number means the same thing in both campaigns. 64 orthogonal atoms -> 64; 64 copies of
    one waveform -> 1."""
    U = C / np.linalg.norm(C, axis=1, keepdims=True).clip(1e-12)
    ev = np.clip(np.linalg.eigvalsh(U @ U.T), 0, None)
    p = ev / max(ev.sum(), 1e-12)
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def codebook_report(omega, phi, omega_old=None, phi_old=None, counts=None,
                    usage=None, cos_max=None, assign=None) -> dict:
    """Every quantity spec 26 asks for, in one dict, ready to append to a history json."""
    om = np.asarray(omega.detach().cpu() if torch.is_tensor(omega) else omega, np.float64)
    ph = np.asarray(phi.detach().cpu() if torch.is_tensor(phi) else phi, np.float64)
    M = len(om)

    comp = np.array([len(troughs(a)[0]) > 1 for a in om])
    G = np.abs(om @ om.T / np.outer(np.linalg.norm(om, axis=1),
                                    np.linalg.norm(om, axis=1)).clip(1e-12))
    np.fill_diagonal(G, 0.0)

    rep = {
        # --- collapse side ---
        "eff_rank": eff_rank(om),
        "mean_abs_cos": float(G[np.triu_indices(M, 1)].mean()),
        "max_abs_cos": float(G.max()),
        "n_near_duplicate_pairs": int((np.triu(G, 1) > 0.99).sum()),
        # --- compounding side ---
        "n_compound": int(comp.sum()),
        "compound_ids": np.nonzero(comp)[0].tolist(),
        "n_phi_compound": int(sum(len(troughs(p)[0]) > 1 for p in ph)),
    }
    if usage is not None:
        u = np.asarray(usage.detach().cpu() if torch.is_tensor(usage) else usage, np.float64)
        tot = max(u.sum(), 1e-12)
        rep["compound_usage_frac"] = float(u[comp].sum() / tot)
    if counts is not None:
        c = np.asarray(counts.detach().cpu() if torch.is_tensor(counts) else counts)
        rep.update(n_trusted_total=int(c.sum()),
                   n_atoms_zero_evidence=int((c == 0).sum()),
                   assignments_min=int(c.min()), assignments_median=float(np.median(c)),
                   assignments_max=int(c.max()))
    if omega_old is not None:
        oo = np.asarray(omega_old.detach().cpu() if torch.is_tensor(omega_old) else omega_old,
                        np.float64)
        d = np.linalg.norm(om - oo, axis=1)
        rep.update(omega_move_mean=float(d.mean()), omega_move_max=float(d.max()))
    if phi_old is not None:
        po = np.asarray(phi_old.detach().cpu() if torch.is_tensor(phi_old) else phi_old,
                        np.float64)
        cs = np.clip((ph * po).sum(1) / (np.linalg.norm(ph, axis=1)
                                         * np.linalg.norm(po, axis=1)).clip(1e-12), -1, 1)
        rep["phi_move_deg"] = [float(x) for x in np.degrees(np.arccos(cs))]
    if cos_max is not None and assign is not None:
        asg = np.asarray(assign.detach().cpu() if torch.is_tensor(assign) else assign)
        cs = np.array([abs(float(om[q] @ ph[asg[q]]
                                 / max(np.linalg.norm(om[q]) * np.linalg.norm(ph[asg[q]]),
                                       1e-12))) for q in range(M)])
        rep.update(cone_clamped_frac=float((cs <= cos_max + 1e-4).mean()),
                   cone_angle_mean_deg=float(np.degrees(np.arccos(np.clip(cs, -1, 1))).mean()))
    return rep
