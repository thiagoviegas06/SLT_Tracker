"""F1.2: F1.1's unit fingerprints across two sessions, with and without a label-free correction (no new training).

Sessions A = AL032 2019-11-21 (session 0) and B (default session 1, 2019-11-22; --b 3 for 2019-12-13), L2 held-out
shanks 0 and 3. Units: every Kilosort good or mua unit (no noise) with >= 240 spikes in that session, on those shanks.
Spikes, waveform and representations exactly as F1.1 (code/f11_fingerprint.py): 100 random spikes from the first and
from the second half of the unit's spikes in time, ONE fixed channel per unit and session (its modal Kilosort peak
channel, so no L3 peak-channel leak), trough moved to sample 44, unit norm; orig / top2_smooth / l1sc / raw.
Fingerprint = mean of a half's 100 spike vectors.

Comparisons (candidates = every unit of the other session on the same shank):
  within day   early vs late half of the same session (F1.1, per session, all units)
  across days  A late half vs B early half (the two halves closest in time)
Correction of B towards A, per shank, from the units alone (no labels of any kind):
  shift     probe depth shift = median depth difference of mutual-best raw-shape pairs (cos >= 0.98) between A and B
            (E4's estimator); unit depth = ptp^2-weighted centroid of its mean waveform over its 10-channel neighbourhood
  centre    B fingerprints moved by (mean of A's units - mean of B's units), per representation and shank
  gate      candidates restricted to |depth_A - (depth_B - shift)| <= 50 um
Evaluation ONLY:
  consensus  E2 pairs (runs/e2_crossday/pairs.csv: one-to-one links both UnitMatch and pyDANT make), KS-good units only;
             top-1 / R@5 of the partner among all B units on the shank (and B -> A)
  label-free mutual-nearest-neighbour rate and best-vs-second margin over ALL A units; ratio of a unit's across-day
             change to its within-day (half-to-half) change, 1 - cos
Usage: python code/f12_crossday.py [--b 1] -> runs/f12_crossday/s0_s<b>/, reports/figures/f12/
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, "code")
from f11_fingerprint import CORE, LABEL, N_HALF, REPS, T_REF, UV, features  # noqa: E402
from l2_eval import unitnorm  # noqa: E402

ROOT = "/scratch/tjv235/lab_research/fall_2026/ICLR_push"
SHANKS, MIN_SPK, GATE, SHIFT_COS = (0, 3), 240, 50.0, 0.98
FIG = "reports/figures/f12"
CONDS = ["none", "centre", "gate", "gate + shift", "centre + gate + shift"]


def extract(rec, rows, ch):
    """F1.1's extraction (unit-norm trace on fixed channel ch, trough to T_REF) plus the 10-channel uV block."""
    from l2_data import read
    Y = read(rec, rows)
    nb = rec.channel_lookup[rec.spike_channels[rows]]
    hit = nb == ch[:, None]
    ok = hit.any(1)
    w = Y[np.arange(len(rows)), hit.argmax(1)].astype(np.float64)
    pk = 45 - CORE + np.abs(w[:, 45 - CORE:45 + CORE + 1]).argmax(1)
    out = np.zeros_like(w)
    for j, s in enumerate(T_REF - pk):
        out[j] = np.roll(w[j], s)
        if s > 0:
            out[j, :s] = 0
        elif s < 0:
            out[j, s:] = 0
    return unitnorm(out), out * UV, ok, Y, nb


def centroid(Y, nb, loc, nmin):
    """ptp^2-weighted (x, depth) of the mean waveform per probe channel (channels seen in >= nmin spikes)."""
    C = loc.shape[0]
    S = np.zeros((C, Y.shape[-1])); n = np.zeros(C)
    np.add.at(S, nb.ravel(), Y.reshape(-1, Y.shape[-1]))
    np.add.at(n, nb.ravel(), 1)
    m = n >= nmin
    p = np.zeros(C); p[m] = np.ptp(S[m] / n[m, None], 1)
    w = p ** 2
    return loc[:, 0] @ w / w.sum(), loc[:, 1] @ w / w.sum()


def session_units(rec, si, lab, sh_ch, rng, shanks=SHANKS):
    rows_s = np.flatnonzero(rec.session_idx == si)
    rows_s = rows_s[np.argsort(rec.spike_times[rows_s], kind="stable")]
    cl = rec.cluster_id[rows_s]
    U = {}
    for c in np.unique(cl):
        r = rows_s[cl == c]
        q = lab.get(int(c), "?")
        if len(r) < MIN_SPK or q not in ("good", "mua"):
            continue
        ch = int(np.bincount(rec.spike_channels[r]).argmax())
        if sh_ch[ch] not in shanks:
            continue
        half = len(r) // 2
        U[int(c)] = dict(q=q, ch=ch, shank=int(sh_ch[ch]), n_spikes=len(r),
                         pick=[rng.permutation(p)[:N_HALF + 20] for p in (r[:half], r[half:])],
                         n_half_spk=[half, len(r) - half],
                         half_dur=[float(rec.spike_times[p[-1]] - rec.spike_times[p[0]]) for p in (r[:half], r[half:])])
    allr = np.concatenate([np.concatenate(U[c]["pick"]) for c in U])
    allch = np.concatenate([np.full(sum(len(p) for p in U[c]["pick"]), U[c]["ch"]) for c in U])
    o = np.argsort(allr); inv = np.argsort(o)
    Xn, Xuv, ok, Y, nb = (a[inv] for a in extract(rec, allr[o], allch[o]))
    loc = np.asarray(rec.channel_locations, np.float64)
    k, drop = 0, []
    for c in U:
        d = U[c]; X_h, uv_h, pos = [], [], []
        for p in d["pick"]:
            m = ok[k:k + len(p)]
            sel = np.flatnonzero(m)[:N_HALF]
            if len(sel) < N_HALF:
                drop.append(c)
            X_h.append(Xn[k:k + len(p)][sel]); uv_h.append(Xuv[k:k + len(p)][sel])
            pos.append(centroid(Y[k:k + len(p)][sel], nb[k:k + len(p)][sel], loc, N_HALF // 5))
            k += len(p)
        d["X"], d["uv"] = X_h, uv_h
        d["x"], d["depth"] = (float(np.mean([p_[i] for p_ in pos])) for i in (0, 1))
        d["depth_halves"] = [p_[1] for p_ in pos]
        d["pos_halves"] = pos
        mu = np.concatenate(uv_h).mean(0); d["amp"] = float(np.ptp(mu))
        d["shape"] = unitnorm(np.concatenate(X_h).mean(0, keepdims=True))[0]
    for c in set(drop):
        del U[c]
    return U, len(set(drop))


def ranks(S, gate=None):
    """rank of the diagonal entry in each row (0 = first); gated-out entries never compete, gated-out truth = miss."""
    if gate is not None:
        S = np.where(gate, S, -np.inf)
    rk = (S > np.diag(S)[:, None]).sum(1)
    if gate is not None:
        rk = np.where(np.diag(gate), rk, 10 ** 6)
    return rk


def boot(v, rng, n=2000):
    idx = rng.integers(0, len(v), (n, len(v)))
    return np.percentile(v[idx].mean(1), [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b", type=int, default=1, help="session_id0 of the second session")
    a = ap.parse_args()
    OUT = f"runs/f12_crossday/s0_s{a.b}"
    os.makedirs(OUT, exist_ok=True); os.makedirs(FIG, exist_ok=True)
    t0 = time.time()
    rng = np.random.default_rng(0)
    sys.path.insert(0, f"{ROOT}/kilosort/ks_localization/code")
    import ksfrozen_pooled_data as KP
    A_ = KP.ANIMALS["AL032"]
    names = [A_["sessions"][0], A_["sessions"][a.b]]
    rec = KP.load_ksfrozen_pooled(sessions=names, mode="bandpass_cmr", good_units_only=False, animal="AL032")
    sh_ch = KP.shank_of_channels(np.asarray(rec.channel_locations))
    US = []
    for si, nm in enumerate(names):
        lab = {int(r[0]): r[1] for r in (ln.rstrip("\n").split("\t") for ln in
               list(open(os.path.join(A_["data_root"], nm, "ks", "cluster_group.tsv")))[1:])}
        U, nd = session_units(rec, si, lab, sh_ch, rng)
        US.append(U)
        print(f"{nm}: {len(U)} units on shanks {SHANKS} ({nd} dropped: channel missing) ({time.time() - t0:.0f}s)",
              flush=True)

    # ---- fingerprints, per session: keys, early / late per representation
    FP, META = [], []
    for U in US:
        keys = np.array(sorted(U))
        X = np.concatenate([np.concatenate(U[c]["X"]) for c in keys])
        uid = np.repeat(np.arange(len(keys)), 2 * N_HALF); half = np.tile(np.repeat([0, 1], N_HALF), len(keys))
        F = features(X)
        FP.append({r: [np.stack([F[r][(uid == u) & (half == h)].mean(0) for u in range(len(keys))]) for h in (0, 1)]
                   for r in REPS})
        META.append(pd.DataFrame(dict(unit=keys, quality=[U[c]["q"] for c in keys], shank=[U[c]["shank"] for c in keys],
                                      channel=[U[c]["ch"] for c in keys], n_spikes=[U[c]["n_spikes"] for c in keys],
                                      amp_uV=[round(U[c]["amp"], 1) for c in keys],
                                      x=[round(U[c]["x"], 1) for c in keys],
                                      depth=[round(U[c]["depth"], 1) for c in keys],
                                      depth_half_diff=[round(U[c]["depth_halves"][1] - U[c]["depth_halves"][0], 2)
                                                       for c in keys])))
    for s, M in zip("AB", META):
        M.to_csv(f"{OUT}/units_{s}.csv", index=False)
    print(f"features done ({time.time() - t0:.0f}s)", flush=True)

    # ---- consensus pairs (evaluation only)
    E2 = pd.read_csv("new_localization/runs/e2_crossday/pairs.csv" if not os.path.exists("runs/e2_crossday/pairs.csv")
                     else "runs/e2_crossday/pairs.csv")
    E2 = E2[(E2.sess_a == 0) & (E2.sess_b == a.b) & E2.shank.isin(SHANKS)]
    ia = {int(u): i for i, u in enumerate(META[0].unit)}; ib = {int(u): i for i, u in enumerate(META[1].unit)}
    cov = dict(n_pairs=len(E2), both_present=int(sum((u in ia) and (v in ib) for u, v in zip(E2.unit_a, E2.unit_b))))
    PAIRS = [(ia[u], ib[v], int(k)) for u, v, k in zip(E2.unit_a, E2.unit_b, E2.shank) if u in ia and v in ib]
    sh_mis = sum(META[0].shank[i] != k or META[1].shank[j] != k for i, j, k in PAIRS)
    cov["shank_mismatch"] = int(sh_mis)
    PAIRS = [(i, j, k) for i, j, k in PAIRS if META[0].shank[i] == k and META[1].shank[j] == k]
    print(f"consensus pairs s0->s{a.b} on shanks {SHANKS}: {cov}", flush=True)

    # ---- label-free depth shift per shank (E4 estimator on raw shape) vs pyDANT motion (reported only)
    SHIFT, shift_rows = {}, []
    for k in SHANKS:
        mA, mB = np.flatnonzero(META[0].shank == k), np.flatnonzero(META[1].shank == k)
        C = unitnorm(FP[0]["raw"][1][mA]) @ unitnorm(FP[1]["raw"][0][mB]).T
        j = C.argmax(1); i = np.arange(len(mA))
        mut = (C.argmax(0)[j] == i) & (C[i, j] >= SHIFT_COS)
        dd = META[1].depth.values[mB[j[mut]]] - META[0].depth.values[mA[i[mut]]]
        SHIFT[k] = float(np.median(dd)) if mut.sum() >= 3 else 0.0
        mot = E2[E2.shank == k].motion_um
        shift_rows.append(dict(shank=k, shift_um=SHIFT[k], n_mutual=int(mut.sum()),
                               pydant_motion_um=float(mot.iloc[0]) if len(mot) else np.nan,
                               consensus_depth_diff_median=float(np.median(
                                   [META[1].depth[j_] - META[0].depth[i_] for i_, j_, k_ in PAIRS if k_ == k]))
                               if any(k_ == k for *_, k_ in PAIRS) else np.nan))
    SH = pd.DataFrame(shift_rows); SH.to_csv(f"{OUT}/shift.csv", index=False)
    print(SH.round(2).to_string(index=False), flush=True)

    # ---- scoring
    rows, HITS, SIMS = [], {}, {}
    qa = np.array([i for i, _, _ in PAIRS]); qb = np.array([j for _, j, _ in PAIRS])
    qk = np.array([k for *_, k in PAIRS])
    # within-day F1.1 analogue (every unit, candidates = same session and shank)
    for s, (F, M) in enumerate(zip(FP, META)):
        for r in REPS:
            t1 = []
            for k in SHANKS:
                m = np.flatnonzero(M.shank == k)
                S = unitnorm(F[r][0][m]) @ unitnorm(F[r][1][m]).T
                t1.append((ranks(S) == 0).astype(float))
            t1 = np.concatenate(t1)
            ci = boot(t1, rng)
            rows.append(dict(rep=r, comparison=f"within day {'AB'[s]}", condition="-", n=len(t1), top1=t1.mean(),
                             top1_lo=ci[0], top1_hi=ci[1]))
    # across days
    dA, dB = META[0].depth.values, META[1].depth.values
    for r in REPS:
        for cond in CONDS:
            fa = FP[0][r][1].copy(); fb = FP[1][r][0].copy()
            for k in SHANKS:
                mA, mB = META[0].shank.values == k, META[1].shank.values == k
                if "centre" in cond:
                    fb[mB] = fb[mB] - fb[mB].mean(0) + fa[mA].mean(0)
            sim_full = unitnorm(fa) @ unitnorm(fb).T
            same_shank = META[0].shank.values[:, None] == META[1].shank.values[None]
            sft = np.array([SHIFT[k] if "shift" in cond else 0.0 for k in META[1].shank.values])
            gate = same_shank & ((np.abs(dA[:, None] - (dB - sft)[None]) <= GATE) if "gate" in cond else True)
            Sg = np.where(gate, sim_full, -np.inf)
            # consensus retrieval, both directions; candidates = all units of the other session on the shank
            rk_ab = (Sg[qa] > Sg[qa, qb][:, None]).sum(1); rk_ab[~gate[qa, qb]] = 10 ** 6
            rk_ba = (Sg[:, qb].T > Sg[qa, qb][:, None]).sum(1); rk_ba[~gate[qa, qb]] = 10 ** 6
            hits = np.r_[rk_ab == 0, rk_ba == 0].astype(float)
            HITS[(r, cond)] = hits
            t1 = (rk_ab == 0).astype(float); ci = boot(t1, rng)
            # label-free over all A units
            best = Sg.argmax(1); fin = np.isfinite(Sg.max(1))
            mnn = fin & (Sg.argmax(0)[best] == np.arange(len(best)))
            srt = np.sort(Sg, 1); marg = srt[:, -1] - srt[:, -2]; marg = marg[np.isfinite(marg)]
            same = sim_full[qa, qb]
            halves = np.sum(unitnorm(FP[0][r][0][qa]) * unitnorm(FP[0][r][1][qa]), 1)
            other = np.where(np.arange(Sg.shape[1])[None] == qb[:, None], -np.inf, Sg[qa]).max(1)
            # MNN pairs that touch a consensus unit: share that is the consensus pair (evaluation)
            cons = dict(zip(qa, qb)); touch = [i for i in np.flatnonzero(mnn) if i in cons]
            rows.append(dict(rep=r, comparison="across days", condition=cond, n=len(t1), top1=t1.mean(),
                             top1_lo=ci[0], top1_hi=ci[1], recall5=float((rk_ab < 5).mean()),
                             top1_b_to_a=float((rk_ba == 0).mean()),
                             same_cos_median=float(np.median(same)),
                             closest_other_cos_median=float(np.median(other[np.isfinite(other)])),
                             change_ratio_median=float(np.median((1 - same) / np.clip(1 - halves, 1e-6, None))),
                             mnn_rate_all=float(mnn.mean()), margin_median_all=float(np.median(marg)),
                             mnn_agree_consensus=float(np.mean([best[i] == cons[i] for i in touch])) if touch else np.nan,
                             n_mnn_touching_consensus=len(touch)))
            if cond in ("none", "centre"):
                SIMS[(r, cond)] = dict(same=same, halves=halves, other=other)
    # depth-only reference: nearest (shifted) depth
    for cond, use in (("depth only (no shift)", False), ("depth only + shift", True)):
        sft = np.array([SHIFT[k] if use else 0.0 for k in META[1].shank.values])
        D = -np.abs(dA[:, None] - (dB - sft)[None])
        D = np.where(META[0].shank.values[:, None] == META[1].shank.values[None], D, -np.inf)
        rk = (D[qa] > D[qa, qb][:, None]).sum(1); t1 = (rk == 0).astype(float); ci = boot(t1, rng)
        rows.append(dict(rep="depth", comparison="across days", condition=cond, n=len(t1), top1=t1.mean(),
                         top1_lo=ci[0], top1_hi=ci[1], recall5=float((rk < 5).mean())))
    MT = pd.DataFrame(rows); MT.to_csv(f"{OUT}/metrics.csv", index=False)

    # paired unit bootstrap (both directions pooled per consensus pair)
    n = len(qa); bi = rng.integers(0, n, (2000, n)); pr = []
    comps = [((r, c), (r, "none")) for r in REPS for c in CONDS[1:]] + \
            [((r, "none"), ("raw", "none")) for r in REPS if r != "raw"] + \
            [((r, "centre + gate + shift"), ("raw", "centre + gate + shift")) for r in REPS if r != "raw"]
    for x, y in comps:
        d = (HITS[x].reshape(2, n) - HITS[y].reshape(2, n)).mean(0); bs = d[bi].mean(1)
        pr.append(dict(a=f"{x[0]} | {x[1]}", b=f"{y[0]} | {y[1]}", d_top1=d.mean(), lo=np.percentile(bs, 2.5),
                       hi=np.percentile(bs, 97.5), p_two_sided=float(min(1, 2 * min((bs <= 0).mean(),
                                                                                       (bs >= 0).mean())))))
    PR = pd.DataFrame(pr); PR.to_csv(f"{OUT}/paired.csv", index=False)

    # ---- figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    COL = {"orig": "#2a78d6", "top2_smooth": "#7c4dde", "l1sc": "#d9561a", "raw": "#5b6670"}
    tag = f"s0 (2019-11-21) → s{a.b} ({names[1].split('_')[1]})"

    groups = ["within day A", "within day B"] + CONDS
    fig, ax = plt.subplots(figsize=(12, 3.8))
    wd = 0.8 / len(REPS)
    for i, r in enumerate(REPS):
        v = []
        for g in groups:
            m = MT[(MT.rep == r) & ((MT.comparison == g) if g.startswith("within") else
                                    ((MT.comparison == "across days") & (MT.condition == g)))].iloc[0]
            v.append(m)
        x = np.arange(len(groups)) + (i - 1.5) * wd
        ax.bar(x, [m.top1 for m in v], wd, color=COL[r], label=LABEL[r])
        ax.errorbar(x, [m.top1 for m in v], yerr=[[m.top1 - m.top1_lo for m in v], [m.top1_hi - m.top1 for m in v]],
                    fmt="none", ecolor="#333", lw=0.7)
    for cond, ls in (("depth only (no shift)", ":"), ("depth only + shift", "--")):
        ax.axhline(MT[(MT.rep == "depth") & (MT.condition == cond)].top1.iloc[0], color="#999", ls=ls, lw=1,
                   label=f"{cond} (nearest depth)")
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(["within day A\n(all units)", "within day B\n(all units)"] +
                       [f"across days\n{c}" for c in CONDS], fontsize=8)
    ax.axvline(1.5, color="#ccc", lw=0.8)
    ax.set_ylabel("top-1"); ax.set_ylim(0, 1.05)
    ax.set_title(f"F1.2 {tag}, shanks 0/3 · within day: every unit, early vs late half\nacross days: "
                 f"{n} consensus pairs (eval only), A late vs B early, all B units on the shank as candidates", fontsize=9)
    ax.legend(fontsize=7, frameon=False, ncol=3, loc="lower left")
    fig.tight_layout(); fig.savefig(f"{FIG}/f12_s{a.b}_top1.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(1, 4, figsize=(17, 3.4))
    g = lambda v: np.clip(1 - v, 1e-5, None)
    for a_, r in zip(ax, REPS):
        d0, d1 = SIMS[(r, "none")], SIMS[(r, "centre")]
        allv = np.r_[d0["same"], d0["halves"], d0["other"], d1["same"], d1["other"]]
        b = np.logspace(np.log10(g(allv).min()) - 0.1, np.log10(g(allv).max()) + 0.05, 28)
        a_.hist(g(d0["halves"]), b, color="#c9ced2", label="same unit, within day A (halves)")
        a_.hist(g(d0["same"]), b, histtype="step", lw=2, color=COL[r], label="consensus pair across days")
        a_.hist(g(d0["other"]), b, histtype="step", lw=1.4, color="#333", label="closest other B unit")
        a_.hist(g(d1["same"]), b, histtype="step", lw=1.4, ls="--", color=COL[r], label="consensus pair, centred")
        a_.hist(g(d1["other"]), b, histtype="step", lw=1.0, ls="--", color="#333", label="closest other, centred")
        a_.set_xscale("log"); a_.set_yticks([])
        a_.set_title(LABEL[r], fontsize=9); a_.set_xlabel("1 − cosine (log; left = more similar)")
    ax[-1].legend(fontsize=7, frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.suptitle(f"F1.2 {tag}: fingerprint similarity of the {n} consensus units", fontsize=9)
    fig.tight_layout(); fig.savefig(f"{FIG}/f12_s{a.b}_similarity.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(1, len(SHANKS), figsize=(9, 3.8))
    for a_, k in zip(ax, SHANKS):
        mA, mB = np.flatnonzero(META[0].shank == k), np.flatnonzero(META[1].shank == k)
        C = unitnorm(FP[0]["raw"][1][mA]) @ unitnorm(FP[1]["raw"][0][mB]).T
        j = C.argmax(1); i = np.arange(len(mA)); mut = (C.argmax(0)[j] == i) & (C[i, j] >= SHIFT_COS)
        a_.scatter(dA[mA[i[mut]]], dB[mB[j[mut]]] - dA[mA[i[mut]]], s=12, color="#9aa3a8",
                   label=f"mutual-best raw shape, cos ≥ {SHIFT_COS} (n {mut.sum()})")
        pp = [(i_, j_) for i_, j_, k_ in PAIRS if k_ == k]
        if pp:
            a_.scatter([dA[i_] for i_, _ in pp], [dB[j_] - dA[i_] for i_, j_ in pp], s=14, marker="x",
                       color="#d9561a", label=f"consensus pairs, eval (n {len(pp)})")
        a_.axhline(SHIFT[k], color="#2a78d6", lw=1.5, label=f"estimated shift {SHIFT[k]:+.1f} µm")
        mot = SH[SH.shank == k].pydant_motion_um.iloc[0]
        if np.isfinite(mot):
            a_.axhline(mot, color="#333", ls="--", lw=1, label=f"pyDANT motion {mot:+.1f} µm (eval)")
        a_.set_ylim(-40, 60)
        a_.set_title(f"shank {k}", fontsize=9); a_.set_xlabel("depth in A (µm)"); a_.set_ylabel("depth B − depth A (µm)")
        a_.legend(fontsize=6.5, frameon=False)
    fig.suptitle(f"F1.2 {tag}: label-free depth shift", fontsize=9)
    fig.tight_layout(); fig.savefig(f"{FIG}/f12_s{a.b}_shift.png", dpi=150); plt.close(fig)

    json.dump(dict(sessions=names, shanks=SHANKS, n_half=N_HALF, min_spikes=MIN_SPK, gate_um=GATE,
                   shift_cos=SHIFT_COS, shift=SHIFT, coverage=cov, n_pairs_scored=n,
                   n_units=[len(M) for M in META], conditions=CONDS, reps=REPS, seconds=time.time() - t0),
              open(f"{OUT}/config.json", "w"), indent=1)
    pd.set_option("display.width", 250)
    print(MT.round(3).to_string(index=False))
    print("\npaired top-1 differences (a - b), both directions, pair bootstrap:")
    print(PR.round(3).to_string(index=False))
    print(f"done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
