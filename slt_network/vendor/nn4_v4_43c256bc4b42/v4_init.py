"""NN4 Stage-2 initialisation: this session's mothers and its 64 temporal atoms (spec 3).

    session waveforms -> peak-channel traces -> align to t_ref -> unit-normalise
        -> split by polarity -> mean each side -> phi0, phi1
        -> spherical k-means on the REAL aligned waveforms -> 64 atoms
        -> c(q) = q mod 2 -> project each atom into its mother's cone

⚠️ Nothing here is random and nothing is a jittered duplicate. The upstream SLT had both bugs
for P>2 (prototypes 2..P-1 were `proto_0 + 0.01*randn`, and every atom in those groups was
seeded exactly AT its prototype, so a P=4 fit was silently degenerate rather than a sweep
arm). NN4 fixes the question by construction: P=2, both mothers are real polarity means of
this session, and every atom starts at a distinct k-means centroid of real waveforms.

⚠️ The atoms are initialised from real waveforms, not from jitter inside the cone, because
the cone projection pins most atoms to its boundary -- so the INITIAL direction decides which
deformation each atom commits to, and random starts made the fits non-monotone in M.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from slt_temporal import _peak_align, _spherical_kmeans, fix_polarity, project_cone
from sltnn.data import SpikeSet, collate


@torch.no_grad()
def peak_traces(loader, T: int, t_ref: int, dev: str, cap: int | None = None):
    """Peak-channel trace of every spike, aligned to t_ref and unit-normalised, split by
    polarity. Returns (pos_pool, neg_pool) and the polarity-mean of each."""
    pools = [[], []]
    seen = 0
    for Y, _, _ in loader:
        Y = Y.to(dev)
        ch = Y.abs().amax(2).argmax(1)
        w = Y[torch.arange(len(Y), device=dev), ch]
        peak = w.abs().argmax(1)
        sign = torch.sign(w[torch.arange(len(w), device=dev), peak])
        rolled = _peak_align(w, peak, T, t_ref)
        rolled = rolled / rolled.norm(dim=1, keepdim=True).clamp_min(1e-9)
        pools[0].append(rolled[sign > 0].cpu())
        pools[1].append(rolled[sign <= 0].cpu())
        seen += len(Y)
        if cap and seen >= cap:
            break
    pools = [torch.cat(p) if p else torch.zeros(0, T) for p in pools]
    return pools


@torch.no_grad()
def measure_t_ref(loader, T: int, dev: str, cap: int = 20000) -> int:
    """Median trough sample over a capped sample of spikes -- the alignment target."""
    got, seen = [], 0
    for Y, _, _ in loader:
        Y = Y.to(dev)
        ch = Y.abs().amax(2).argmax(1)
        w = Y[torch.arange(len(Y), device=dev), ch]
        got.append(w.abs().argmax(1).cpu())
        seen += len(Y)
        if seen >= cap:
            break
    return int(torch.cat(got).median())


@torch.no_grad()
def init_temporal(loader, M: int, cone_deg: float, seed: int, dev: str,
                  T: int = 90, cap: int | None = 200_000,
                  k_common: int = 44, k_rare: int = 20):
    """The whole of spec 3. Returns omega (M,T), phi (2,T), assign (M,), t_ref."""
    t_ref = measure_t_ref(loader, T, dev)
    pools = peak_traces(loader, T, t_ref, dev, cap=cap)

    # --- the two mothers: the polarity means of THIS session ---
    phi = torch.stack([p.mean(0) if len(p) else torch.zeros(T) for p in pools])
    phi = phi / phi.norm(dim=1, keepdim=True).clamp_min(1e-9)
    phi = fix_polarity(phi)

    # --- 64 atoms, split COMMON/RARE by polarity prevalence, not 32/32.
    # ⚠️ `q mod 2` gave the two mothers 32 atoms each while this session's peak-channel
    # traces run ~24:1 negative -- so half the codebook was permanently allocated to ~4% of
    # the spikes, could never reassign (assign is frozen), and starved first under
    # dominant-only teaching. k_common/k_rare is the reference split; which POLARITY is
    # common is measured here, never assumed, because the centred c45 window can change it.
    cos_max = float(np.cos(np.radians(cone_deg)))
    sizes = [len(p) for p in pools]
    common = int(np.argmax(sizes))                 # 0 = depolarizing pool, 1 = hyperpolarizing
    rare = 1 - common
    k = {common: k_common, rare: k_rare}
    assert k_common + k_rare == M, f"{k_common}+{k_rare} != M={M}"

    # atoms are laid out in two contiguous blocks so `assign` is readable in a checkpoint,
    # and it is FROZEN for the life of the session (spec 3).
    assign = torch.empty(M, dtype=torch.long)
    assign[:k[0]] = 0
    assign[k[0]:] = 1
    omega = torch.zeros(M, T)
    for p in range(len(phi)):
        rows = torch.nonzero(assign == p, as_tuple=False).squeeze(1)
        src = pools[p] if len(pools[p]) else phi[p][None]
        Cm = _spherical_kmeans(src, len(rows), seed + p)   # separate k-means per polarity
        for j, q in enumerate(rows.tolist()):
            omega[q] = project_cone(Cm[j % len(Cm)], phi[p], cos_max)
    meta = {"n_pool": sizes, "common_polarity": "depolarizing" if common == 0 else
            "hyperpolarizing", "k_per_mother": [int(k[0]), int(k[1])]}
    return omega, phi, assign, t_ref, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="data/results_c45/dataset1_p1")
    ap.add_argument("--dict-run", default="data/dict_c45")
    ap.add_argument("--dict-tag", default="c45lat512sf0p5_mid_M8")
    ap.add_argument("--ref", default="../../collision/base_implementation/runs_raw/trained_staged/"
                                     "multipole_uo_monop_M64_R4_s10_P2c35_stg_rawlat512sf0p5.npz")
    ap.add_argument("--M", type=int, default=64)
    ap.add_argument("--cone-deg", type=float, default=35.0)
    ap.add_argument("--k-common", type=int, default=44)
    ap.add_argument("--k-rare", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cap", type=int, default=200_000)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="runs/init")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    # ⚠️ anchor_shift belongs to the DICTIONARY, not to a fixed reference fit. The learned
    # dictionary re-anchors on the neighbourhood centroid and persists the per-channel shift;
    # pairing c45 waveforms with the legacy fit's shift would silently move every contact.
    import sys as _s; _s.path.insert(0, str(Path(__file__).resolve().parents[2]
                                           / "collision" / "base_implementation"))
    from stage1_spatial import register as _reg, D as _D
    _reg("np1_c45", a.results)
    from spiketensor.dictionary import load_dictionary
    dic = load_dictionary(a.dict_run, a.dict_tag, dataset="np1_c45")
    ash = np.asarray(dic.anchor_shift, np.float32)
    ds = SpikeSet(a.results, ash)
    dl = DataLoader(ds, batch_size=a.batch, shuffle=False, num_workers=a.workers,
                    collate_fn=collate)
    om, phi, assign, t_ref, meta = init_temporal(dl, a.M, a.cone_deg, a.seed, a.device,
                                                cap=a.cap, k_common=a.k_common,
                                                k_rare=a.k_rare)

    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from diagnostics import codebook_report
    rep = codebook_report(om, phi, cos_max=float(np.cos(np.radians(a.cone_deg))),
                          assign=assign)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.save({"omega": om, "phi": phi, "assign": assign, "t_ref": t_ref,
                "cone_deg": a.cone_deg, "seed": a.seed, "dict_tag": a.dict_tag,
                **meta}, out / "temporal_init.pt")
    (out / "temporal_init.json").write_text(json.dumps(
        {"t_ref": t_ref, "cone_deg": a.cone_deg, **meta, **rep}, indent=1, default=str))
    print(f"t_ref {t_ref} · pools +{meta['n_pool'][0]:,} / -{meta['n_pool'][1]:,} · "
          f"common = {meta['common_polarity']} · atoms per mother {meta['k_per_mother']}")
    print(f"eff_rank {rep['eff_rank']:.2f}/{a.M} · compound {rep['n_compound']} · "
          f"near-dup pairs {rep['n_near_duplicate_pairs']} · "
          f"cone-clamped {rep.get('cone_clamped_frac', float('nan')):.3f}")
    print(f"wrote {out/'temporal_init.pt'}")


if __name__ == "__main__":
    main()
