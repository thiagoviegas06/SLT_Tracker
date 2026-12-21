"""L2 Phase B: evaluate every learned codebook on the held-out test units (shanks 0, 3).

1. Reconstruction (unit-norm waveforms; NMSE = ||x - x_hat||^2 / ||x||^2), on single spikes and on unit-half means:
   the same greedy coder for every dictionary (orthogonal matching pursuit: pick the atom best correlated with the
   residual, refit all chosen weights by least squares), signed and non-negative (exact non-negative least squares on
   the chosen atoms by batched coordinate descent, warm-started; fixed 10-26 after the first full run, whose single
   clip-and-refit blew up at K = 16),
   at K = 1, 2, 4, 16 active atoms; plus each autoencoder's own encoder output.
2. Stability: per unit, half 0 vs half 1 (100 spikes each, so equal noise): cosine and Pearson correlation of code
   vectors, overlap of the 2-atom supports, same first atom.
3. Discrimination: same neuron vs different neuron, ROC-AUC and average precision (AP at the natural ratio, and
   balanced AP = mean over 20 draws of as many negatives as positives).
     within session  positives = a unit's two halves; negatives = half 0 of u vs half 1 of v, same session and shank,
                     |depth difference| <= 50 um (near) -- also reported for all same-shank pairs
     across days     positives = E2 tracker-consensus pairs on the test shanks (evaluation only); negatives = unit a
                     vs every other unit on the same shank on day b within 60 um of a's depth (> max probe motion 42)
   Beyond waveform: grouped 5-fold logistic regression on [waveform cosine, code cosine] vs [waveform cosine] alone
   (groups = unit a), against both the peak-trace waveform (same input as the codes; lr_gain) and the stronger
   10-slot waveform (lr_gain_vs_mc), and AUC within amplitude terciles.
4. Usage diagnostics: atom selection frequency at K = 1 and K = 4 on test spikes, effective number of atoms used
   (exp entropy), top-3 share, SAE encoder sparsity.

Representations per unit-half (cosine similarity between two units):
  wave_peak  normalised mean peak trace (90)             -- baseline, no dictionary
  wave_mc    normalised mean of all 10 slots (900)       -- baseline, no dictionary
  c16_mean   16-atom least-squares code of the mean waveform (PCA here = "PCA coefficients")
  k2_mean    2-atom code of the mean (non-negative coder for non-negative dictionaries, signed for pca)
  k4_spk     mean over the 100 spikes of each spike's 4-atom code
  enc_spk    mean SAE encoder output over the 100 spikes (autoencoders only)
Seeds: everything on seed 0; the discrimination AUCs also for seeds 1, 2 (range reported).
Usage: python code/l2_eval.py [--max-units N] -> runs/l2_codebook/eval/*.csv, reports/figures/l2_*.png
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd

D = "runs/l2_codebook"
CB = f"{D}/codebooks"
KS = (1, 2, 4, 16)
# name -> (codebook file stem, npz key, non-negative codes?, autoencoder hidden layers or None)
DICTS = {
    "orig": ("orig", "atoms", True, None),
    "km35": ("km35", "atoms", True, None),
    "kmfree": ("kmfree", "atoms", True, None),
    "pca": ("pca", "atoms", False, None),
    "dl": ("dl", "atoms", True, None),
    "sae@L0": ("sae", "atoms", True, (64,)),
    "sae@nodead": ("sae", "atoms_pen0.2", True, (64,)),
    "sae_big@L0": ("sae_big", "atoms", True, (256, 256)),
    "sae_big@nodead": ("sae_big", "atoms_pen0.1", True, (256, 256)),
    # clean / smooth codebooks (l2_learn_clean.py); top-k codes come from correlation + NNLS, not an encoder
    "top2_smooth": ("sae_top2_smooth", "atoms", True, None),
    "l1_smooth_compact": ("sae_l1_smooth_compact", "atoms", True, (64,)),
    "top1": ("sae_top1", "atoms", True, None),
    "top2_smooth_2M": ("sae_top2_smooth_2M", "atoms", True, None),
    "l1_smooth_compact_2M": ("sae_l1_smooth_compact_2M", "atoms", True, (64,)),
}
PEN_PT = {"sae@L0": "", "sae@nodead": "_pen0.2", "sae_big@L0": "", "sae_big@nodead": "_pen0.1",
          "l1_smooth_compact": "", "l1_smooth_compact_2M": ""}


def unitnorm(X):
    return X / np.maximum(np.linalg.norm(X, axis=-1, keepdims=True), 1e-12)


def omp(X, A, kmax, nonneg, record=KS, chunk=40_000):
    """Greedy OMP with (non-negative) least-squares refit for K < M; K = M is the exact fit on all atoms (lstsq or
    scipy NNLS). X (n,T) unit-norm, A (M,T). Returns {K: coef (n,M)} for K in record."""
    n, M = len(X), len(A)
    out = {k: np.zeros((n, M), np.float32) for k in record if k <= kmax}
    full = kmax >= M and M in out                       # K = M: exact fit on all atoms, not greedy
    if full:
        if nonneg:
            from scipy.optimize import nnls
            out[M] = np.array([nnls(A.T, x)[0] for x in X], np.float32)
        else:
            out[M] = np.linalg.lstsq(A.T, X.T, rcond=None)[0].T.astype(np.float32)
        kmax = max([k for k in out if k < M], default=0)
    for c0 in range(0, n, chunk):
        x = X[c0:c0 + chunk].astype(np.float64)
        m = len(x)
        sel = np.zeros((m, 0), int)
        r = x.copy()
        for k in range(1, kmax + 1):
            C = r @ A.T
            if not nonneg:
                C = np.abs(C)
            if k > 1:
                np.put_along_axis(C, sel, -np.inf, axis=1)
            sel = np.c_[sel, C.argmax(1)]
            Dk = A[sel]                                                    # (m,k,T)
            G = Dk @ Dk.transpose(0, 2, 1) + 1e-8 * np.eye(k)
            b = Dk @ x[:, :, None]
            w = np.linalg.solve(G, b)[:, :, 0]
            if nonneg:                                                     # exact NNLS on the chosen atoms:
                w = np.r_[w_prev.T, np.zeros((1, m))].T if k > 1 else np.zeros((m, 1))   # batched coordinate descent,
                Gd, bb = np.diagonal(G, axis1=1, axis2=2), b[:, :, 0]        # warm-started from the previous step's
                for _ in range(60):                                        # weights, so error never rises with K
                    for jj in range(k):
                        w[:, jj] = np.maximum(0.0, w[:, jj] + (bb[:, jj] - (G[:, jj, :] * w).sum(1)) / Gd[:, jj])
                w_prev = w
            r = x - (w[:, :, None] * Dk).sum(1)
            if k in out:
                cf = np.zeros((m, M))
                np.put_along_axis(cf, sel, w, axis=1)
                out[k][c0:c0 + m] = cf
    return out


def nmse(X, coef, A):
    return ((X - coef @ A) ** 2).sum(1) / (X ** 2).sum(1)


def sae_encode(stem, pen, hidden, X):
    import torch
    import torch.nn as nn
    st = torch.load(f"{CB}/{stem}_s0{pen}.pt", map_location="cpu")["state"]
    layers, d = [], 90
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU()]
        d = h
    enc = nn.Sequential(*layers, nn.Linear(d, 16), nn.ReLU())
    enc.load_state_dict({k[4:]: v for k, v in st.items() if k.startswith("enc.")})
    V = st["V"]
    A = (V / V.norm(dim=0, keepdim=True).clamp_min(1e-8)).T.numpy()
    with torch.no_grad():
        Z = enc(torch.from_numpy(X.astype(np.float32))).numpy()
    return Z, A


def load_atoms(name, seed):
    stem, key, _, _ = DICTS[name]
    if stem == "orig" and seed:
        return None
    return unitnorm(np.load(f"{CB}/{stem}_s{seed}.npz")[key].astype(np.float64))


def cos_pairs(R, i, j):
    a, b = R[i], R[j]
    return (a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-12)


def corr_pairs(R, i, j):
    a, b = R[i] - R[i].mean(1, keepdims=True), R[j] - R[j].mean(1, keepdims=True)
    return (a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-12)


def scores(y, s, rng):
    from sklearn.metrics import average_precision_score, roc_auc_score
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    bal = [average_precision_score(np.r_[np.ones(len(pos)), np.zeros(len(pos))],
                                   np.r_[s[pos], s[rng.choice(neg, len(pos), replace=len(neg) < len(pos))]])
           for _ in range(20)]
    return roc_auc_score(y, s), average_precision_score(y, s), float(np.mean(bal))


def beyond_waveform(y, wave, code, groups):
    """Out-of-fold AUC of logistic regression on [wave] and on [wave, code] (GroupKFold by unit a)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    out = {}
    for tag, F in [("wave", wave[:, None]), ("wave+code", np.c_[wave, code])]:
        p = np.zeros(len(y))
        for tr, te in GroupKFold(5).split(F, y, groups):
            mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-9
            clf = LogisticRegression(class_weight="balanced", max_iter=1000).fit((F[tr] - mu) / sd, y[tr])
            p[te] = clf.predict_proba((F[te] - mu) / sd)[:, 1]
        out[tag] = roc_auc_score(y, p)
    return out


def build_pairs(info, nU):
    """Pair sets (cols: row i, row j, label 1 same / 0 different, group = unit a); see the module docstring."""
    pairs = {}
    # within session: half 0 of u (row 2u) vs half 1 of v (row 2v+1)
    P = [(2 * u, 2 * u + 1, 1, u) for u in range(nU)]
    for (s_, shk), g in info.groupby(["sess", "shank"]):
        idx = g.index.values
        dep = g.depth.values
        for ii, u in enumerate(idx):
            for jj, v in enumerate(idx):
                if u != v:
                    P.append((2 * u, 2 * v + 1, 0 if abs(dep[ii] - dep[jj]) <= 50 else -1, u))
    P = np.array(P)
    pairs["within_near"] = P[P[:, 2] >= 0]
    pairs["within_shank"] = np.c_[P[:, :2], (P[:, 2] == 1).astype(int), P[:, 3]]
    # across days: E2 consensus pairs on the test shanks; representations = mean of both halves (row u)
    e2 = pd.read_csv("runs/e2_crossday/pairs.csv")
    key = {(d, c): i for i, (d, c) in enumerate(zip(info.date, info.cluster))}
    pos = [(key[(r.date_a, r.unit_a)], key[(r.date_b, r.unit_b)]) for r in e2.itertuples()
           if (r.date_a, r.unit_a) in key and (r.date_b, r.unit_b) in key]
    Q = []
    for ua, ub in pos:
        Q.append((ua, ub, 1, ua))
        cand = info.index[(info.date == info.date[ub]) & (info.shank == info.shank[ua])
                          & ((info.depth - info.depth[ua]).abs() <= 60)]
        Q += [(ua, v, 0, ua) for v in cand if v != ub]
    pairs["across_days"] = np.array(Q) if Q else np.zeros((0, 4), int)
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-units", type=int, default=None, help="smoke: first N test units")
    ap.add_argument("--out", default=f"{D}/eval")
    ap.add_argument("--figs", default="reports/figures")
    ap.add_argument("--dicts", nargs="*", default=None, help="subset of DICTS (default: all)")
    a = ap.parse_args()
    if a.dicts:
        for k in [k for k in DICTS if k not in a.dicts]:
            del DICTS[k]
    os.makedirs(a.figs, exist_ok=True)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    rng = np.random.default_rng(0)

    te = np.load(f"{D}/data/test.npz")
    U = pd.read_csv(f"{D}/data/units.csv").set_index("unit")
    tu = te["test_units"]
    nU = len(tu) if a.max_units is None else a.max_units
    keep = te["unit"] < nU
    Xs = unitnorm(te["X"][keep].astype(np.float64))
    su, sh = te["unit"][keep], te["half"][keep]
    amp_s = te["amp"][keep]
    Mp = unitnorm(te["mean_peak"][:nU].reshape(nU * 2, 90).astype(np.float64))        # row = 2*u + half
    Mmc = unitnorm(te["mean_mc"][:nU].reshape(nU * 2, 900).astype(np.float64))
    info = U.loc[tu[:nU]].reset_index()
    info["amp"] = pd.Series(amp_s).groupby(su).median().reindex(range(nU)).values
    print(f"test: {nU} units, {len(Xs):,} spikes ({time.time() - t0:.0f}s)", flush=True)

    # ------------------------------------------------ pairs
    pairs = build_pairs(info, nU)
    print("pairs: " + ", ".join(f"{k} {int(v[:, 2].sum())} pos / {int((v[:, 2] == 0).sum())} neg" for k, v in pairs.items()),
          flush=True)

    # ------------------------------------------------ per dictionary
    rec_rows, unit_rows, stab_rows, use_rows, reps = [], [], [], [], {}
    reps["wave_peak"] = {0: Mp}
    reps["wave_mc"] = {0: Mmc}
    examples = {}
    for name, (stem, _, nonneg, hidden) in DICTS.items():
        for seed in (0, 1, 2):
            A = load_atoms(name, seed)
            if A is None:
                continue
            kmax = 16
            # unit-half means
            cm_s = omp(Mp, A, kmax, False)                           # signed, for c16
            cm = omp(Mp, A, kmax, nonneg) if nonneg else cm_s
            reps.setdefault(f"{name}|c16_mean", {})[seed] = cm_s[16]
            reps.setdefault(f"{name}|k2_mean", {})[seed] = cm[2]
            # single spikes: K=4 code (seed 0: all K for reconstruction)
            if seed == 0:
                cs_s = omp(Xs, A, kmax, False)
                cs = omp(Xs, A, kmax, nonneg) if nonneg else cs_s
            else:
                cs = omp(Xs, A, 4, nonneg, record=(4,))
            k4 = np.zeros((nU * 2, 16))
            np.add.at(k4, 2 * su + sh, cs[4])
            reps.setdefault(f"{name}|k4_spk", {})[seed] = k4 / np.bincount(2 * su + sh, minlength=nU * 2)[:, None]
            if hidden is not None and seed == 0:
                Z, Aenc = sae_encode(stem, PEN_PT[name], hidden, Xs)
                ze = np.zeros((nU * 2, 16))
                np.add.at(ze, 2 * su + sh, Z)
                reps.setdefault(f"{name}|enc_spk", {})[seed] = ze / np.bincount(2 * su + sh, minlength=nU * 2)[:, None]
            if seed:
                continue
            # ---- reconstruction (seed 0)
            for label, coefs in [("signed", cs_s), ("nonneg", cs)] if nonneg else [("signed", cs_s)]:
                for k in KS:
                    e = nmse(Xs, coefs[k], A)
                    eu = pd.Series(e).groupby(su).median()
                    rec_rows.append(dict(dict=name, coder=label, K=k, level="spike", median=np.median(e),
                                         p10=np.percentile(e, 10), p90=np.percentile(e, 90), unit_median=eu.median()))
            for label, coefs in [("signed", cm_s), ("nonneg", cm)] if nonneg else [("signed", cm_s)]:
                for k in KS:
                    e = nmse(Mp, coefs[k], A)
                    rec_rows.append(dict(dict=name, coder=label, K=k, level="unit_mean", median=np.median(e),
                                         p10=np.percentile(e, 10), p90=np.percentile(e, 90), unit_median=np.median(e)))
                    unit_rows.append(pd.DataFrame(dict(dict=name, coder=label, K=k, row=np.arange(len(e)), nmse=e)))
            if hidden is not None:
                e = nmse(Xs, Z, Aenc)
                l0 = (Z > 0.01).sum(1)
                rec_rows.append(dict(dict=name, coder="encoder", K=float(np.mean(l0)), level="spike", median=np.median(e),
                                     p10=np.percentile(e, 10), p90=np.percentile(e, 90),
                                     unit_median=pd.Series(e).groupby(su).median().median()))
            # ---- usage (seed 0, coder used for k2 / k4)
            first = (np.abs(cs[1]) > 0).argmax(1)
            f1 = np.bincount(first, minlength=16) / len(first)
            f4 = (np.abs(cs[4]) > 0).mean(0)
            pnz = f1[f1 > 0]
            use_rows.append(dict(dict=name, eff_atoms_K1=float(np.exp(-(pnz * np.log(pnz)).sum())),
                                 top3_share_K1=float(np.sort(f1)[-3:].sum()), unused_K1=int((f1 == 0).sum()),
                                 unused_K4=int((f4 == 0).sum()), mean_active_K4=float((np.abs(cs[4]) > 0).sum(1).mean()),
                                 freq_K1=" ".join(f"{v:.3f}" for v in f1), freq_K4=" ".join(f"{v:.3f}" for v in f4)))
            # ---- stability (seed 0)
            i, j = np.arange(nU) * 2, np.arange(nU) * 2 + 1
            for rep in ["c16_mean", "k2_mean", "k4_spk"] + (["enc_spk"] if hidden is not None else []):
                R = reps[f"{name}|{rep}"][0]
                row = dict(dict=name, rep=rep, cos=np.median(cos_pairs(R, i, j)), corr=np.median(corr_pairs(R, i, j)))
                if rep == "k2_mean":
                    s0, s1 = R[i] != 0, R[j] != 0
                    row["jaccard_K2"] = np.median((s0 & s1).sum(1) / np.maximum((s0 | s1).sum(1), 1))
                    row["same_first_atom"] = float((cm[1][i].argmax(1) == cm[1][j].argmax(1)).mean()) if nonneg else \
                        float((np.abs(cm[1][i]).argmax(1) == np.abs(cm[1][j]).argmax(1)).mean())
                stab_rows.append(row)
            if len(examples) < 4 and name in (a.dicts or ("orig", "pca", "dl", "sae@nodead")):
                examples[name] = (A, cs_s, cs, cm_s, cm)
            print(f"{name}: done ({time.time() - t0:.0f}s)", flush=True)
    for rep in ["wave_peak", "wave_mc"]:
        R = reps[rep][0]
        i, j = np.arange(nU) * 2, np.arange(nU) * 2 + 1
        stab_rows.append(dict(dict="(none)", rep=rep, cos=np.median(cos_pairs(R, i, j)), corr=np.median(corr_pairs(R, i, j))))

    # ------------------------------------------------ discrimination
    disc_rows = []
    for setname, PP in pairs.items():
        if not len(PP):
            continue
        y, gi = PP[:, 2], PP[:, 3]
        across = setname == "across_days"

        def rows_of(R):
            if across:                                        # unit = mean of its two half representations
                Ru = R.reshape(nU, 2, -1).mean(1)
                return cos_pairs(Ru, PP[:, 0], PP[:, 1])
            return cos_pairs(R, PP[:, 0], PP[:, 1])

        wave = rows_of(reps["wave_peak"][0])
        wave_mc = rows_of(reps["wave_mc"][0])
        amp_a = info.amp.values[PP[:, 3]]
        terc = np.digitize(amp_a, np.quantile(info.amp.values, [1 / 3, 2 / 3]))
        for rep, by_seed in reps.items():
            s0 = rows_of(by_seed[0])
            auc, ap, bap = scores(y, s0, rng)
            row = dict(pairs=setname, rep=rep, n_pos=int(y.sum()), n_neg=int((y == 0).sum()), auc=auc, ap=ap, ap_balanced=bap)
            seed_aucs = [scores(y, rows_of(by_seed[s]), rng)[0] for s in (1, 2) if s in by_seed]
            if seed_aucs:
                row.update(auc_seed_min=min([auc] + seed_aucs), auc_seed_max=max([auc] + seed_aucs))
            for t in range(3):
                m = terc == t
                if y[m].sum() > 5 and (y[m] == 0).sum() > 5:
                    row[f"auc_amp_t{t + 1}"] = scores(y[m], s0[m], rng)[0]
            if rep not in ("wave_peak",):
                bw = beyond_waveform(y, wave, s0, gi)
                row.update(lr_auc_wave=bw["wave"], lr_auc_wave_plus=bw["wave+code"], lr_gain=bw["wave+code"] - bw["wave"])
            if rep not in ("wave_peak", "wave_mc"):
                bw = beyond_waveform(y, wave_mc, s0, gi)
                row.update(lr_auc_wavemc=bw["wave"], lr_auc_wavemc_plus=bw["wave+code"], lr_gain_vs_mc=bw["wave+code"] - bw["wave"])
            disc_rows.append(row)
        print(f"discrimination {setname}: done ({time.time() - t0:.0f}s)", flush=True)

    # ------------------------------------------------ save
    pd.DataFrame(rec_rows).to_csv(f"{a.out}/recon.csv", index=False)
    pd.concat(unit_rows).to_csv(f"{a.out}/recon_unitmeans.csv", index=False)
    pd.DataFrame(stab_rows).to_csv(f"{a.out}/stability.csv", index=False)
    pd.DataFrame(disc_rows).to_csv(f"{a.out}/discrimination.csv", index=False)
    pd.DataFrame(use_rows).to_csv(f"{a.out}/usage.csv", index=False)
    np.savez_compressed(f"{a.out}/codes_seed0.npz", **{k.replace("|", "__"): v[0].astype(np.float32) for k, v in reps.items()})
    json.dump(dict(vars(a), n_units=nU, n_spikes=len(Xs), dicts={k: list(v[:3]) + [v[3]] for k, v in DICTS.items()},
                   pairs={k: [int(v[:, 2].sum()), int((v[:, 2] == 0).sum())] for k, v in pairs.items()},
                   seconds=time.time() - t0), open(f"{a.out}/config.json", "w"), indent=1)

    # ------------------------------------------------ figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = (np.arange(90) - 44) / 30
    ex_u = list(np.argsort(info.amp.values)[[nU // 6, nU // 2, nU - 1 - nU // 6]])
    fig, ax = plt.subplots(len(ex_u), 4, figsize=(16, 3.2 * len(ex_u)), squeeze=False)
    for r, u in enumerate(ex_u):
        x = Mp[2 * u]
        sp = np.flatnonzero((su == u) & (sh == 0))[0]
        for c, (lvl, xx, idx) in enumerate([("unit mean", x, 2 * u), ("unit mean", x, 2 * u),
                                            ("single spike", Xs[sp], sp), ("single spike", Xs[sp], sp)]):
            K = 2 if c % 2 == 0 else 16
            a_ = ax[r, c]
            a_.plot(t, xx, "k", lw=2.2, label="data")
            for (nm, (A, cs_s, cs, cm_s, cm)), col in zip(examples.items(), ["C0", "C1", "C2", "C3"]):
                co = (cm if lvl == "unit mean" else cs)[K][idx]
                a_.plot(t, co @ A, color=col, lw=1.1, label=f"{nm} ({nmse(xx[None], co[None], A)[0]:.3f})")
            a_.set_title(f"unit {u} ({info.amp.values[u]:.0f} µV), {lvl}, K={K}", fontsize=9)
            a_.legend(fontsize=7)
    fig.suptitle("L2 reconstructions on held-out units (legend: NMSE; non-negative coder for orig / dl / sae, signed for pca)")
    fig.tight_layout()
    fig.savefig(f"{a.figs}/l2_recon_examples.png", dpi=110)

    fig, ax = plt.subplots(1, 4, figsize=(18, 3.8))
    PP = pairs["within_near"]
    hist_reps = ["wave_peak", "orig|k2_mean", "pca|c16_mean", "dl|k4_spk"] if not a.dicts else \
        ["wave_peak"] + [f"{d}|k4_spk" for d in a.dicts][:3]
    for a_, rep in zip(ax, hist_reps):
        s_ = cos_pairs(reps[rep][0], PP[:, 0], PP[:, 1])
        bins = np.linspace(min(s_.min(), 0), 1, 60)
        a_.hist(s_[PP[:, 2] == 0], bins, density=True, alpha=.6, label="different neuron (near, same session)")
        a_.hist(s_[PP[:, 2] == 1], bins, density=True, alpha=.6, label="same neuron (other half)")
        a_.set_title(rep, fontsize=10)
        a_.set_xlabel("cosine similarity")
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{a.figs}/l2_similarity_hist.png", dpi=110)
    print(f"done ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
