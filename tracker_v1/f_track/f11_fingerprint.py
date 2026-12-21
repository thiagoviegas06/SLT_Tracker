"""F1.1: unit fingerprint consistency of the existing codebooks / autoencoder (no new training).

Population: 100 Kilosort units (good AND mua; noise excluded) from one session (AL032 2019-11-21, the first) on the L2
held-out shanks 0 and 3, each with >= 200 spikes. Chosen for diversity: up to 8 disjoint same-shank pairs with mean-shape
r >= 0.98 (hard cases), then the rest stratified 50/50 good / mua and by SNR tertile, filled within each stratum by
farthest-point sampling on mean shape. KS labels are used only to select and stratify, never as features.

Spikes: per unit, 100 at random (seed 0) from the first half of its spikes in time (early) and 100 from the second half
(late). Identical spikes for every representation.
Waveform (identical for every representation; no per-spike channel choice, so no L3-style peak-channel leak): the staged
bandpass + CMR snippet on ONE fixed channel per unit, its modal Kilosort template peak channel (rec.spike_channels); trough
(max |y|) searched within +-6 samples of the spike time and shifted to sample 44 (the codebooks' t_ref); unit norm.
Spikes whose neighbourhood lacks that channel are dropped (and replaced).

Representations (seed-0 L2 models, no retraining):
  orig         non-negative 4-atom code with the SLT k-means atoms (l2_eval.omp, as L3 / L4)
  top2_smooth  the top2_smooth model's own coding: its 2 best-correlated atoms, non-negative least-squares weights
  l1sc         l1_smooth_compact autoencoder encoder output (16)
  raw          the unit-norm waveform itself (90)
Fingerprint = mean of the half's 100 spike vectors. Retrieval: each early fingerprint ranks the 100 late ones by cosine
(and late -> early). Unit-level metrics, bootstrap CIs over units (2,000).
Usage: python code/f11_fingerprint.py -> runs/f11_fingerprint/, reports/figures/f11/
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from sklearn.decomposition import PCA

sys.path.insert(0, "code")
from l2_eval import load_atoms, omp, sae_encode, unitnorm  # noqa: E402

ROOT = "/scratch/tjv235/lab_research/fall_2026/ICLR_push"
OUT, FIG = "runs/f11_fingerprint", "reports/figures/f11"
SESSION, SHANKS, N_HALF, N_UNITS, CORE, T_REF = 0, (0, 3), 100, 100, 6, 44
UV = 0.762939453125
REPS = ["orig", "top2_smooth", "l1sc", "raw"]
LABEL = {"orig": "orig · SLT k-means, 4-atom code", "top2_smooth": "top2_smooth · 2-atom code",
         "l1sc": "l1sc · autoencoder encoder", "raw": "raw · normalised waveform"}


def extract(rec, rows, ch):
    """(n, 90) unit-norm trace on channel ch (one per row), trough within +-CORE of sample 45 moved to T_REF;
    also returns the uV trace before normalisation and a mask of rows whose neighbourhood holds ch."""
    from l2_data import read
    Y = read(rec, rows)                                                    # (n, 10, 90), DC removed
    nb = rec.channel_lookup[rec.spike_channels[rows]]                      # (n, 10) probe channels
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
    return unitnorm(out), out * UV, ok


def top2_code(X, A):
    C = X @ A.T
    Z = np.zeros((len(X), len(A)))
    for i, c in enumerate(C):
        k = np.argsort(c)[-2:]
        Z[i, k] = nnls(A[k].T, X[i])[0]
    return Z


def features(X):
    return {"orig": omp(X, load_atoms("orig", 0), 4, True, record=(4,))[4].astype(np.float64),
            "top2_smooth": top2_code(X, load_atoms("top2_smooth", 0)),
            "l1sc": sae_encode("sae_l1_smooth_compact", "", (64,), X)[0].astype(np.float64),
            "raw": X}


def retrieval(E, L):
    S = unitnorm(E) @ unitnorm(L).T
    rank = (S > np.diag(S)[:, None]).sum(1)                               # 0 = same unit ranked first
    return S, rank


def boot(v, rng, n=2000):
    idx = rng.integers(0, len(v), (n, len(v)))
    return np.percentile(v[idx].mean(1), [2.5, 97.5])


def main():
    os.makedirs(OUT, exist_ok=True); os.makedirs(FIG, exist_ok=True)
    t0 = time.time()
    rng = np.random.default_rng(0)
    sys.path.insert(0, f"{ROOT}/kilosort/ks_localization/code")
    import ksfrozen_pooled_data as KP
    A_ = KP.ANIMALS["AL032"]
    rec = KP.load_ksfrozen_pooled(mode="bandpass_cmr", good_units_only=False, animal="AL032")
    sess = A_["sessions"][SESSION]
    lab = {int(r[0]): r[1] for r in (ln.rstrip("\n").split("\t") for ln in
           list(open(os.path.join(A_["data_root"], sess, "ks", "cluster_group.tsv")))[1:])}
    sh_ch = KP.shank_of_channels(np.asarray(rec.channel_locations))
    rows_s = np.flatnonzero(rec.session_idx == SESSION)
    rows_s = rows_s[np.argsort(rec.spike_times[rows_s], kind="stable")]
    cl = rec.cluster_id[rows_s]

    # ---- candidates and their 200 evaluation spikes
    cand = []
    for c in np.unique(cl):
        r = rows_s[cl == c]
        q = lab.get(int(c), "?")
        if len(r) < 2 * N_HALF + 40 or q not in ("good", "mua"):
            continue
        ch = int(np.bincount(rec.spike_channels[r]).argmax())
        if sh_ch[ch] not in SHANKS:
            continue
        cand.append((int(c), q, ch, r))
    print(f"{sess}: {len(cand)} candidate units ({time.time() - t0:.0f}s)", flush=True)
    U = {}
    for c, q, ch, r in cand:
        half = len(r) // 2
        pick = []
        for part in (r[:half], r[half:]):
            p = rng.permutation(part)[:N_HALF + 20]                           # spares for dropped spikes
            pick.append(p)
        U[c] = dict(q=q, ch=ch, pick=pick, n_spikes=len(r))
    allr = np.concatenate([np.concatenate(U[c]["pick"]) for c in U])
    allch = np.concatenate([np.full(sum(len(p) for p in U[c]["pick"]), U[c]["ch"]) for c in U])
    o = np.argsort(allr)
    Xn, Xuv, ok = (a[np.argsort(o)] for a in extract(rec, allr[o], allch[o]))
    k = 0
    for c in U:
        d = U[c]; rows_h, X_h, uv_h = [], [], []
        for p in d["pick"]:
            m = ok[k:k + len(p)]
            sel = np.flatnonzero(m)[:N_HALF]
            assert len(sel) == N_HALF, f"unit {c}: only {m.sum()} spikes hold channel {d['ch']}"
            rows_h.append(p[sel]); X_h.append(Xn[k:k + len(p)][sel]); uv_h.append(Xuv[k:k + len(p)][sel])
            k += len(p)
        d["rows"], d["X"], d["uv"] = rows_h, X_h, uv_h
        uv = np.concatenate(uv_h)
        mu = uv.mean(0)
        d["amp"] = float(mu.max() - mu.min())
        res = uv - mu
        d["snr"] = float(d["amp"] / (1.4826 * np.median(np.abs(res - np.median(res)))))
        d["shape"] = unitnorm(np.concatenate(X_h).mean(0, keepdims=True))[0]
        d["shank"] = int(sh_ch[d["ch"]])
    keys = np.array(list(U))
    SH = np.stack([U[c]["shape"] for c in keys]); Sc = SH - SH.mean(1, keepdims=True)
    Rm = unitnorm(Sc) @ unitnorm(Sc).T                                     # Pearson r of mean shapes
    shank = np.array([U[c]["shank"] for c in keys]); qual = np.array([U[c]["q"] for c in keys])
    snr = np.array([U[c]["snr"] for c in keys])

    # ---- diverse selection: similar pairs first, then quality x SNR-tertile strata by farthest point on shape
    chosen = []
    iu = np.triu_indices(len(keys), 1)
    pr = [(Rm[i, j], i, j) for i, j in zip(*iu) if shank[i] == shank[j] and Rm[i, j] >= 0.98]
    for _, i, j in sorted(pr, key=lambda x: -x[0]):
        if len(chosen) >= 16:
            break
        if i not in chosen and j not in chosen:
            chosen += [i, j]
    sim_pairs = [(int(keys[chosen[a]]), int(keys[chosen[a + 1]])) for a in range(0, len(chosen), 2)]
    tert = np.zeros(len(keys), int)
    for g in ("good", "mua"):
        m = qual == g
        tert[m] = np.digitize(snr[m], np.percentile(snr[m], [100 / 3, 200 / 3]))
    for g in ("good", "mua"):
        need = N_UNITS // 2 - int((qual[chosen] == g).sum())
        per = [need // 3 + (1 if t < need % 3 else 0) for t in range(3)]
        for t in range(3):
            pool = [i for i in np.flatnonzero((qual == g) & (tert == t)) if i not in chosen]
            for _ in range(per[t]):
                if not pool:
                    break
                if chosen:
                    dmin = (1 - Rm[np.ix_(pool, chosen)]).min(1)
                    i = pool[int(dmin.argmax())]
                else:
                    i = pool[int(rng.integers(len(pool)))]
                chosen.append(i); pool.remove(i)
    sel = np.array(chosen)
    assert len(sel) == N_UNITS, len(sel)
    keys, qual, snr, shank, Rm = keys[sel], qual[sel], snr[sel], shank[sel], Rm[np.ix_(sel, sel)]
    amp = np.array([U[c]["amp"] for c in keys])
    np.fill_diagonal(Rm, -1); nn_r = Rm.max(1); np.fill_diagonal(Rm, 1)
    tertile = np.digitize(snr, np.percentile(snr, [100 / 3, 200 / 3]))
    units = pd.DataFrame(dict(unit=keys, quality=qual, shank=shank, channel=[U[c]["ch"] for c in keys],
                              n_spikes=[U[c]["n_spikes"] for c in keys], amp_uV=amp.round(1), snr=snr.round(2),
                              snr_tertile=tertile, nearest_shape_r=nn_r.round(4)))
    units.to_csv(f"{OUT}/units.csv", index=False)
    print(f"selected {len(keys)} units: {dict(zip(*np.unique(qual, return_counts=True)))}; similar pairs {len(sim_pairs)}; "
          f"nearest-shape r >= 0.95: {(nn_r >= 0.95).sum()} ({time.time() - t0:.0f}s)", flush=True)

    # ---- features (identical spikes for every representation)
    X = np.concatenate([np.concatenate(U[c]["X"]) for c in keys])            # unit-major, early then late
    uid = np.repeat(np.arange(len(keys)), 2 * N_HALF); half = np.tile(np.repeat([0, 1], N_HALF), len(keys))
    F = features(X)
    rows = []
    sims, ranks, HITS = {}, {}, {}
    for r in REPS:
        Z = F[r]
        E = np.stack([Z[(uid == u) & (half == 0)].mean(0) for u in range(len(keys))])
        L = np.stack([Z[(uid == u) & (half == 1)].mean(0) for u in range(len(keys))])
        S, rk = retrieval(E, L); _, rk2 = retrieval(L, E)
        sims[r], ranks[r] = S, rk
        HITS[r] = np.r_[(rk == 0), (rk2 == 0)].astype(float)            # both directions, paired by unit
        same, diff = np.diag(S), S[~np.eye(len(S), dtype=bool)]
        hard = np.where(np.eye(len(S), dtype=bool), -np.inf, S).max(1)
        from sklearn.metrics import roc_auc_score
        auc = roc_auc_score(np.r_[np.ones(len(same)), np.zeros(len(diff))], np.r_[same, diff])
        t1, r5 = (rk == 0).astype(float), (rk < 5).astype(float)
        t1b, r5b = (rk2 == 0).astype(float), (rk2 < 5).astype(float)
        sub = {"all": np.ones(len(keys), bool), "nearest shape r >= 0.99": nn_r >= 0.99,
               "nearest shape r 0.98-0.99": (nn_r >= 0.98) & (nn_r < 0.99), "nearest shape r < 0.98": nn_r < 0.98,
               "good": qual == "good", "mua": qual == "mua",
               "SNR low": tertile == 0, "SNR mid": tertile == 1, "SNR high": tertile == 2}
        for name, m in sub.items():
            ci = boot(t1[m], rng) if m.sum() > 1 else [np.nan, np.nan]
            rows.append(dict(rep=r, subset=name, n=int(m.sum()), top1=t1[m].mean(), top1_lo=ci[0], top1_hi=ci[1],
                             recall5=r5[m].mean(), top1_late_to_early=t1b[m].mean(), recall5_late_to_early=r5b[m].mean(),
                             same_cos_median=float(np.median(same[m])),
                             hardest_diff_cos_median=float(np.median(hard[m])),
                             margin_median=float(np.median(same[m] - hard[m])),
                             auc_same_vs_diff=auc if name == "all" else np.nan,
                             diff_cos_median=float(np.median(diff)) if name == "all" else np.nan))
    M = pd.DataFrame(rows)
    M.to_csv(f"{OUT}/metrics.csv", index=False)
    # paired unit bootstrap of top-1 differences (both retrieval directions pooled per unit)
    n = len(keys); bi = rng.integers(0, n, (2000, n)); pair_rows = []
    for a_, b_ in (("l1sc", "raw"), ("orig", "raw"), ("top2_smooth", "raw"), ("l1sc", "orig"), ("top2_smooth", "orig")):
        d = (HITS[a_].reshape(2, n) - HITS[b_].reshape(2, n)).mean(0)
        bs = d[bi].mean(1)
        pair_rows.append(dict(a=a_, b=b_, d_top1=d.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5),
                              p_two_sided=float(min(1, 2 * min((bs <= 0).mean(), (bs >= 0).mean())))))
    PR = pd.DataFrame(pair_rows); PR.to_csv(f"{OUT}/paired.csv", index=False)
    np.savez(f"{OUT}/fingerprints.npz", keys=keys, X=X.astype(np.float32), uid=uid, half=half,
             **{f"F_{r}": F[r].astype(np.float32) for r in REPS}, **{f"S_{r}": sims[r] for r in REPS})

    # ---- figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    COL = {"orig": "#2a78d6", "top2_smooth": "#7c4dde", "l1sc": "#d9561a", "raw": "#5b6670"}

    # same vs different cosine
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.4))
    for a, r in zip(ax, REPS):
        S = sims[r]; same = np.diag(S); diff = S[~np.eye(len(S), dtype=bool)]
        hard = np.where(np.eye(len(S), dtype=bool), -np.inf, S).max(1)
        # 1 - cosine on a log axis: the same-unit and closest-other-unit values all sit just below cosine 1
        g = lambda v: np.clip(1 - v, 1e-5, None)
        b = np.logspace(np.log10(g(np.r_[same, hard]).min()) - 0.2, np.log10(g(diff).max()) + 0.05, 32)
        a.hist(g(diff), b, density=True, color="#b9bfc4", label="different unit (all pairs)")
        a.hist(g(hard), b, density=True, histtype="step", lw=1.6, color="#333", label="different unit (closest one)")
        a.hist(g(same), b, density=True, histtype="step", lw=2, color=COL[r], label="same unit (early vs late)")
        a.set_xscale("log")
        m = M[(M.rep == r) & (M.subset == "all")].iloc[0]
        a.set_title(f"{LABEL[r]}\ntop-1 {m.top1:.2f} · R@5 {m.recall5:.2f} · AUC {m.auc_same_vs_diff:.3f}", fontsize=9)
        a.set_xlabel("1 − cosine of unit fingerprints (log; left = more similar)"); a.set_yticks([])
    ax[-1].legend(fontsize=7.5, frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout(); fig.savefig(f"{FIG}/f11_similarity.png", dpi=150); plt.close(fig)

    # example units for PCA / waveform figures: 3 similar pairs + 2 distinct units (one good, one mua)
    kidx = {int(c): i for i, c in enumerate(keys)}
    ex = [kidx[a] for p in sim_pairs[:3] for a in p if a in kidx]
    far = [i for i in np.argsort(nn_r) if i not in ex]
    ex += [next(i for i in far if qual[i] == "good"), next(i for i in far if qual[i] == "mua")]
    palette = plt.cm.tab10(np.arange(10))
    fig, ax = plt.subplots(1, 4, figsize=(16, 4))
    for a, r in zip(ax, REPS):
        P = PCA(2, random_state=0).fit(F[r]); Y2 = P.transform(F[r])
        a.scatter(Y2[:, 0], Y2[:, 1], s=2, color="#d4d8db", alpha=0.35, rasterized=True)
        for n, u in enumerate(ex):
            for h, mk in ((0, "o"), (1, "x")):
                m = (uid == u) & (half == h)
                a.scatter(Y2[m, 0], Y2[m, 1], s=10 if h == 0 else 12, marker=mk, color=palette[n], alpha=0.75, lw=0.8,
                          label=f"{keys[u]} ({qual[u]})" if h == 0 else None)
        a.set_title(f"{LABEL[r]}\nPC1 {P.explained_variance_ratio_[0]:.0%} · PC2 {P.explained_variance_ratio_[1]:.0%}")
        a.set_xlabel("PC1"); a.set_ylabel("PC2")
    ax[-1].legend(fontsize=7, frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left", title="unit (o early, x late)",
                  title_fontsize=7)
    fig.suptitle("Individual spikes, PCA fitted on all 20,000 spikes of the 100 units per representation (grey); "
                 f"{len(ex)} example units coloured, pairs 1–2, 3–4, 5–6 have near-identical mean shapes", fontsize=9)
    fig.tight_layout(); fig.savefig(f"{FIG}/f11_pca_spikes.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(1, 4, figsize=(16, 4))
    for a, r in zip(ax, REPS):
        Z = F[r]
        E = np.stack([Z[(uid == u) & (half == 0)].mean(0) for u in range(len(keys))])
        L = np.stack([Z[(uid == u) & (half == 1)].mean(0) for u in range(len(keys))])
        P = PCA(2, random_state=0).fit(unitnorm(np.r_[E, L])); e2, l2 = P.transform(unitnorm(E)), P.transform(unitnorm(L))
        hit = ranks[r] == 0
        for u in range(len(keys)):
            a.plot([e2[u, 0], l2[u, 0]], [e2[u, 1], l2[u, 1]], color="#9aa3a8" if hit[u] else "#d6361e", lw=0.8)
        a.scatter(e2[:, 0], e2[:, 1], s=9, color="#5b6670", label="early"); a.scatter(l2[:, 0], l2[:, 1], s=12, marker="x",
                                                                                   color="#5b6670", lw=0.8, label="late")
        for n, u in enumerate(ex):
            a.scatter([e2[u, 0], l2[u, 0]], [e2[u, 1], l2[u, 1]], s=30, color=palette[n], zorder=3)
        a.set_title(f"{LABEL[r]}\nred: top match is another unit ({(~hit).sum()} of {len(keys)})", fontsize=9)
        a.set_xlabel("PC1"); a.set_ylabel("PC2")
    ax[0].legend(fontsize=7.5, frameon=False)
    fig.suptitle("Unit fingerprints (mean of 100 spikes, unit norm), early and late of the same unit joined; "
                 "coloured dots = the example units of the spike plot", fontsize=9)
    fig.tight_layout(); fig.savefig(f"{FIG}/f11_pca_fingerprints.png", dpi=150); plt.close(fig)

    # waveforms and codes: one similar pair + the two distinct units
    show = ex[:2] + ex[-2:]
    fig, ax = plt.subplots(len(show), 4, figsize=(15, 2.5 * len(show)), squeeze=False)
    tms = (np.arange(90) - T_REF) / 30.0
    for row, u in enumerate(show):
        c = keys[u]; d = U[c]
        for h, colr in ((0, "#2a78d6"), (1, "#d9561a")):
            w = d["uv"][h]
            ax[row, 0].plot(tms, w[:15].T, color=colr, lw=0.4, alpha=0.35)
            ax[row, 0].plot(tms, w.mean(0), color=colr, lw=2, label="early" if h == 0 else "late")
        tag = "similar pair" if row < 2 else "distinct"
        ax[row, 0].set_title(f"unit {c} · {qual[u]} · {amp[u]:.0f} µV · SNR {snr[u]:.1f} · {tag}", fontsize=8.5)
        ax[row, 0].set_ylabel("µV")
        for j, r in enumerate(("orig", "top2_smooth", "l1sc"), start=1):
            Z = F[r]
            for h, colr, off in ((0, "#2a78d6", -0.2), (1, "#d9561a", 0.2)):
                m = (uid == u) & (half == h)
                ax[row, j].bar(np.arange(16) + off, Z[m].mean(0), width=0.4, color=colr)
                ax[row, j].errorbar(np.arange(16) + off, Z[m].mean(0), yerr=Z[m].std(0), fmt="none", ecolor="#333", lw=0.5)
            ax[row, j].set_title(f"{LABEL[r]} · mean ± sd over 100 spikes", fontsize=8)
            ax[row, j].set_xticks(range(16)); ax[row, j].set_xticklabels([str(i + 1) for i in range(16)], fontsize=6)
    ax[0, 0].legend(fontsize=7, frameon=False)
    for j in range(4):
        ax[-1, j].set_xlabel("ms from trough" if j == 0 else "atom")
    fig.tight_layout(); fig.savefig(f"{FIG}/f11_examples.png", dpi=150); plt.close(fig)

    json.dump(dict(session=sess, shanks=SHANKS, n_half=N_HALF, n_units=N_UNITS, core=CORE, t_ref=T_REF,
                   similar_pairs=sim_pairs, example_units=[int(keys[u]) for u in ex], reps=REPS,
                   seconds=time.time() - t0), open(f"{OUT}/config.json", "w"), indent=1)
    pd.set_option("display.width", 220)
    cols = ["rep", "subset", "n", "top1", "top1_lo", "top1_hi", "recall5", "top1_late_to_early", "same_cos_median",
            "hardest_diff_cos_median", "margin_median", "auc_same_vs_diff"]
    print(M[cols].round(3).to_string(index=False))
    print("\npaired top-1 differences (a - b), both directions, unit bootstrap:")
    print(PR.round(3).to_string(index=False))
    print(f"done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
