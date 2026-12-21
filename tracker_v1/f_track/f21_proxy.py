"""F2.1: proxy-label unit matcher. Labels come from the units themselves (within-day halves); no tracker labels in fitting.

Labels (train shanks 1-2 only, every session loaded): a unit's early half vs its own late half = match; early half of
unit u vs late half of a different unit v on the same shank and day = non-match. Kilosort units are assumed correct.
Unit-half features: raw fingerprint (90) and l1sc fingerprint (16) exactly as F1.1 / F1.2, depth and x (ptp^2 centroid),
amplitude (ptp of the half's mean, uV, on the fixed channel), width (trough to following peak, samples) and firing rate.
Pair features z_k (one per feature, a squared distance in units of its within-day noise):
  shape   (1 - cos) / median within-day (1 - cos)                       raw, l1sc
  scalar  (delta / sigma)^2, sigma = 1.4826 MAD of within-day half diffs  depth, x, log amp, width, log rate
Models (score = higher means more likely the same unit):
  noise   -sum_k z_k (equal weights; the E4 idea with every feature)
  lr      logistic regression on z (class-balanced), fitted on the halves labels
  lr+wide the same LR with every z_k divided by r_k, r_k = median z_k over label-free cross-day mutual-best pairs
          of the lr model on the TRAIN shanks / median z_k over within-day matches (day-to-day change is larger)
Across days (A = 2019-11-21 late half vs B early half; B corrected towards A per shank, label-free, from mutual-best
raw-shape pairs cos >= 0.98: depth shift, x shift, log-amp gain, width and log-rate offsets, fingerprint centring).
Test shanks 0 and 3. Evaluation ONLY: E2 consensus pairs (top-1, R@5, one-to-one assignment recall), plus label-free
mutual-nearest-neighbour agreement. Reference: F1.2 best fixed rule (raw cos inside a 50 um window after the shift).
Usage: python code/f21_proxy.py -> runs/f21_proxy/, reports/figures/f21/
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, "code")
from f12_crossday import SHIFT_COS, session_units  # noqa: E402
from f11_fingerprint import T_REF  # noqa: E402
from l2_eval import sae_encode, unitnorm  # noqa: E402

ROOT = "/scratch/tjv235/lab_research/fall_2026/ICLR_push"
OUT, FIG = "runs/f21_proxy", "reports/figures/f21"
SESS = [0, 1, 3]                       # session_id0; A = 0
TRAIN, TEST, GATE = (1, 2), (0, 3), 50.0
SHAPE = ["raw", "l1sc"]
SCAL = ["depth", "x", "lamp", "width", "lrate"]
FEATS = SHAPE + SCAL
ABL = {"shape": SHAPE, "shape+depth": SHAPE + ["depth"], "shape+depth+x": SHAPE + ["depth", "x"],
       "+amp": SHAPE + ["depth", "x", "lamp"], "+width": SHAPE + ["depth", "x", "lamp", "width"], "all": FEATS}


def unit_table(rec, si, lab, sh_ch, rng):
    """per unit and half: shape fingerprints and scalar features."""
    U, _ = session_units(rec, si, lab, sh_ch, rng, shanks=(0, 1, 2, 3))
    keys = np.array(sorted(U))
    T = dict(unit=keys, shank=np.array([U[c]["shank"] for c in keys]),
             quality=np.array([U[c]["q"] for c in keys]))
    for h in (0, 1):
        X = np.stack([U[c]["X"][h].mean(0) for c in keys])
        Xs = np.concatenate([U[c]["X"][h] for c in keys])
        T[f"raw{h}"] = X
        L = sae_encode("sae_l1_smooth_compact", "", (64,), Xs)[0].astype(np.float64)
        T[f"l1sc{h}"] = L.reshape(len(keys), -1, L.shape[1]).mean(1)
        mu = np.stack([U[c]["uv"][h].mean(0) for c in keys])
        T[f"lamp{h}"] = np.log(np.ptp(mu, 1))
        sg = -np.sign(mu[:, T_REF])[:, None] * mu                         # trough at T_REF made negative
        T[f"width{h}"] = sg[:, T_REF:T_REF + 40].argmax(1).astype(float)
        T[f"depth{h}"] = np.array([U[c]["pos_halves"][h][1] for c in keys])
        T[f"x{h}"] = np.array([U[c]["pos_halves"][h][0] for c in keys])
        T[f"lrate{h}"] = np.log(np.array([U[c]["n_half_spk"][h] / max(U[c]["half_dur"][h] / rec.fs, 1.0)
                                          for c in keys]))
    return T


def half(T, h, idx=None):
    idx = slice(None) if idx is None else idx
    return {k: T[f"{k}{h}"][idx] for k in FEATS}


def raw_dist(P, Q):
    """(nP, nQ, K) raw distances: 1 - cos for shapes, signed difference for scalars."""
    D = np.empty((len(P["raw"]), len(Q["raw"]), len(FEATS)))
    for k, f in enumerate(FEATS):
        if f in SHAPE:
            D[..., k] = 1 - unitnorm(P[f]) @ unitnorm(Q[f]).T
        else:
            D[..., k] = P[f][:, None] - Q[f][None]
    return D


def zfeat(D, scale):
    Z = np.empty_like(D)
    for k, f in enumerate(FEATS):
        Z[..., k] = D[..., k] / scale[f] if f in SHAPE else (D[..., k] / scale[f]) ** 2
    return np.minimum(Z, 400.0)


def correct(PA, PB, mA, mB):
    """B-half features moved towards A on one shank, from mutual-best raw-shape pairs (no labels)."""
    C = unitnorm(PA["raw"][mA]) @ unitnorm(PB["raw"][mB]).T
    j = C.argmax(1); i = np.arange(len(mA))
    ok = (C.argmax(0)[j] == i) & (C[i, j] >= SHIFT_COS)
    off = {f: float(np.median(PB[f][mB][j[ok]] - PA[f][mA][i[ok]])) if ok.sum() >= 3 else 0.0 for f in SCAL}
    out = {f: PB[f][mB] - off[f] for f in SCAL}
    for f in SHAPE:
        out[f] = PB[f][mB] - PB[f][mB].mean(0) + PA[f][mA].mean(0)
    return out, off, int(ok.sum())


def boot(v, rng, n=2000):
    idx = rng.integers(0, len(v), (n, len(v)))
    return np.percentile(v[idx].mean(1), [2.5, 97.5])


def main(positions=None, out=None, fig=None):
    """positions: optional {session index: {"depth0", "depth1", "x0", "x1"} arrays aligned to the cached units} that
    replace the cached centroids (F2.2 leak check); out / fig: output directories for that variant."""
    global OUT, FIG
    OUT, FIG = out or OUT, fig or FIG
    os.makedirs(OUT, exist_ok=True); os.makedirs(FIG, exist_ok=True)
    t0 = time.time()
    rng = np.random.default_rng(0)
    sys.path.insert(0, f"{ROOT}/kilosort/ks_localization/code")
    import ksfrozen_pooled_data as KP
    A_ = KP.ANIMALS["AL032"]
    names = [A_["sessions"][s] for s in SESS]
    cache = "runs/f21_proxy/units.npz"
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        TB = list(z["tables"])
    else:
        rec = KP.load_ksfrozen_pooled(sessions=names, mode="bandpass_cmr", good_units_only=False, animal="AL032")
        sh_ch = KP.shank_of_channels(np.asarray(rec.channel_locations))
        TB = []
        for si, nm in enumerate(names):
            lab = {int(r[0]): r[1] for r in (ln.rstrip("\n").split("\t") for ln in
                   list(open(os.path.join(A_["data_root"], nm, "ks", "cluster_group.tsv")))[1:])}
            TB.append(unit_table(rec, si, lab, sh_ch, rng))
            print(f"{nm}: {len(TB[-1]['unit'])} units, shanks {np.bincount(TB[-1]['shank'])} ({time.time() - t0:.0f}s)",
                  flush=True)
        np.savez(cache, tables=np.array(TB, dtype=object))
    if positions is not None:
        TB = [dict(T, **positions[si]) for si, T in enumerate(TB)]

    # ---- noise scales and the halves training set (train shanks, every loaded session, within day)
    pos, neg = [], []
    for T in TB:
        for k in TRAIN:
            m = np.flatnonzero(T["shank"] == k)
            D = raw_dist(half(T, 0, m), half(T, 1, m))
            ii = np.eye(len(m), dtype=bool)
            pos.append(D[ii]); neg.append(D[~ii])
    Pd, Nd = np.concatenate(pos), np.concatenate(neg)
    scale = {f: (float(np.median(Pd[:, k])) if f in SHAPE else
                 float(1.4826 * np.median(np.abs(Pd[:, k] - np.median(Pd[:, k])))) + 1e-6)
             for k, f in enumerate(FEATS)}
    Zp, Zn = zfeat(Pd, scale), zfeat(Nd, scale)
    print(f"halves training set: {len(Zp)} matches, {len(Zn)} non-matches; scales "
          + ", ".join(f"{f} {v:.3g}" for f, v in scale.items()), flush=True)
    X = np.r_[Zp, Zn]; y = np.r_[np.ones(len(Zp)), np.zeros(len(Zn))]
    MODELS = {}
    for name, fs in ABL.items():
        cols = [FEATS.index(f) for f in fs]
        lr = LogisticRegression(class_weight="balanced", C=1.0, max_iter=2000).fit(X[:, cols], y)
        MODELS[name] = (cols, lr)
    W = pd.DataFrame({name: pd.Series(lr.coef_[0], index=[FEATS[c] for c in cols]) for name, (cols, lr) in
                      MODELS.items()})
    W.to_csv(f"{OUT}/lr_weights.csv")
    print("LR weights on z (negative = larger distance, less likely the same unit):\n" + W.round(3).to_string(),
          flush=True)

    def score(Z, how, ratio=None):
        if how == "noise":
            return -Z.sum(-1)
        cols, lr = MODELS[how]
        Zc = Z if ratio is None else Z / ratio
        return Zc[..., cols] @ lr.coef_[0] + lr.intercept_[0]

    # ---- within-day check on the test shanks (same kind of labels as training)
    rows = []
    for si, T in enumerate(TB):
        for how in ("noise", "all"):
            hit = []
            for k in TEST:
                m = np.flatnonzero(T["shank"] == k)
                S = score(zfeat(raw_dist(half(T, 0, m), half(T, 1, m)), scale), how)
                hit.append((S > np.diag(S)[:, None]).sum(1) == 0)
            hit = np.concatenate(hit).astype(float); ci = boot(hit, rng)
            rows.append(dict(pair=f"within {names[si].split('_')[1]}", model=how, n=len(hit), top1=hit.mean(),
                             top1_lo=ci[0], top1_hi=ci[1]))
            # within-day, shape only by raw cos (F1.2 row) for reference
        hit = []
        for k in TEST:
            m = np.flatnonzero(T["shank"] == k)
            S = unitnorm(T["raw0"][m]) @ unitnorm(T["raw1"][m]).T
            hit.append((S > np.diag(S)[:, None]).sum(1) == 0)
        hit = np.concatenate(hit).astype(float); ci = boot(hit, rng)
        rows.append(dict(pair=f"within {names[si].split('_')[1]}", model="F1.2 raw cos", n=len(hit), top1=hit.mean(),
                         top1_lo=ci[0], top1_hi=ci[1]))

    # ---- across days
    E2 = pd.read_csv("runs/e2_crossday/pairs.csv")
    HITS, OFFS, RATIOS = {}, [], {}
    TA = TB[0]
    for bi, sb in enumerate(SESS[1:], start=1):
        TBb = TB[bi]
        PA, PBr = half(TA, 1), half(TBb, 0)
        # corrected B and distance tensors per shank
        Dk, idx = {}, {}
        for k in TRAIN + TEST:
            mA, mB = np.flatnonzero(TA["shank"] == k), np.flatnonzero(TBb["shank"] == k)
            PBc, off, nmut = correct(PA, PBr, mA, mB)
            OFFS.append(dict(pair=f"s0->s{sb}", shank=k, n_mutual=nmut, **{f"off_{f}": v for f, v in off.items()}))
            PAk = {f: PA[f][mA] for f in FEATS}
            Dk[k] = dict(corr=raw_dist(PAk, PBc), uncorr=raw_dist(PAk, {f: PBr[f][mB] for f in FEATS}))
            idx[k] = (mA, mB)
        # widening ratios, label-free, from the lr model's mutual-best cross-day pairs on the TRAIN shanks
        zc = []
        for k in TRAIN:
            Z = zfeat(Dk[k]["corr"], scale); S = score(Z, "all")
            j = S.argmax(1); i = np.arange(len(S)); mut = S.argmax(0)[j] == i
            zc.append(Z[i[mut], j[mut]])
        zc = np.concatenate(zc)
        ratio = np.maximum(np.median(zc, 0) / np.median(Zp, 0), 1.0)
        RATIOS[f"s0->s{sb}"] = dict(zip(FEATS, ratio.round(3).tolist()), n_pairs=len(zc))
        # consensus pairs on test shanks
        e = E2[(E2.sess_a == 0) & (E2.sess_b == sb) & E2.shank.isin(TEST)]
        ua = {int(u): i for i, u in enumerate(TA["unit"])}; ub = {int(u): i for i, u in enumerate(TBb["unit"])}
        CP = {k: [] for k in TEST}
        for u, v, k in zip(e.unit_a, e.unit_b, e.shank):
            if u in ua and v in ub and TA["shank"][ua[u]] == k and TBb["shank"][ub[v]] == k:
                mA, mB = idx[k]
                CP[k].append((int(np.flatnonzero(mA == ua[u])[0]), int(np.flatnonzero(mB == ub[v])[0])))
        npair = sum(len(v) for v in CP.values())
        variants = [("F1.2 raw cos + 50 um gate", "gate", "corr"), ("noise model", "noise", "corr")] + \
                   [(f"lr {a}", a, "corr") for a in ABL] + [("lr all, uncorrected", "all", "uncorr"),
                                                            ("lr all + wide", "wide", "corr")]
        for label, how, src in variants:
            h_ab, h_ba, r5, asg_hit, mnn_agree = [], [], [], [], []
            for k in TEST:
                D = Dk[k][src]
                if how == "gate":
                    # F1.2's rule exactly: uncentred raw cos, shifted depth inside the window
                    S = np.where(np.abs(D[..., FEATS.index("depth")]) <= GATE, 1 - Dk[k]["uncorr"][..., 0], -np.inf)
                elif how == "wide":
                    S = score(zfeat(D, scale), "all", ratio)
                else:
                    S = score(zfeat(D, scale), how)
                if not CP[k]:
                    continue
                qa, qb = np.array(CP[k]).T
                tru = S[qa, qb]
                rab = (S[qa] > tru[:, None]).sum(1); rba = (S[:, qb].T > tru[:, None]).sum(1)
                rab[~np.isfinite(tru)] = 10 ** 6; rba[~np.isfinite(tru)] = 10 ** 6
                h_ab += list(rab == 0); h_ba += list(rba == 0); r5 += list(rab < 5)
                Sf = np.where(np.isfinite(S), S, -1e9)
                ri, ci_ = linear_sum_assignment(-Sf)
                asg = dict(zip(ri, ci_))
                asg_hit += [asg.get(a) == b for a, b in zip(qa, qb)]
                best = Sf.argmax(1); mnn = Sf.argmax(0)[best] == np.arange(len(best))
                cons = dict(zip(qa, qb))
                mnn_agree += [best[a] == cons[a] for a in np.flatnonzero(mnn) if a in cons]
            hits = np.r_[h_ab, h_ba].astype(float); HITS[(sb, label)] = hits
            t1 = np.array(h_ab, float); ci = boot(t1, rng)
            rows.append(dict(pair=f"s0->s{sb}", model=label, n=npair, top1=t1.mean(), top1_lo=ci[0], top1_hi=ci[1],
                             top1_b_to_a=float(np.mean(h_ba)), recall5=float(np.mean(r5)),
                             assign_recall=float(np.mean(asg_hit)), mnn_agree_consensus=float(np.mean(mnn_agree)),
                             n_mnn_touching=len(mnn_agree)))
        print(f"s0->s{sb}: {npair} consensus pairs on test shanks; widening ratios {RATIOS[f's0->s{sb}']}", flush=True)
    MT = pd.DataFrame(rows); MT.to_csv(f"{OUT}/metrics.csv", index=False)
    pd.DataFrame(OFFS).to_csv(f"{OUT}/corrections.csv", index=False)

    pr = []
    for sb in SESS[1:]:
        n = len(HITS[(sb, "noise model")]) // 2; bi_ = rng.integers(0, n, (2000, n))
        ref = "F1.2 raw cos + 50 um gate"
        for lab_ in [l for (s_, l) in HITS if s_ == sb and l != ref]:
            d = (HITS[(sb, lab_)].reshape(2, n) - HITS[(sb, ref)].reshape(2, n)).mean(0); bs = d[bi_].mean(1)
            pr.append(dict(pair=f"s0->s{sb}", a=lab_, b=ref, d_top1=d.mean(), lo=np.percentile(bs, 2.5),
                           hi=np.percentile(bs, 97.5),
                           p_two_sided=float(min(1, 2 * min((bs <= 0).mean(), (bs >= 0).mean())))))
    PR = pd.DataFrame(pr); PR.to_csv(f"{OUT}/paired.csv", index=False)

    # ---- figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw=dict(width_ratios=[2.2, 1]))
    for off_, sb, col in ((-0.2, 1, "#2a78d6"), (0.2, 3, "#d9561a")):
        m = MT[MT.pair == f"s0->s{sb}"]
        x = np.arange(len(m)) + off_
        ax[0].bar(x, m.top1, 0.38, color=col, label=f"s0 → s{sb} ({names[SESS.index(sb)].split('_')[1]}, "
                                                    f"{int(m.n.iloc[0])} pairs)")
        ax[0].errorbar(x, m.top1, yerr=[m.top1 - m.top1_lo, m.top1_hi - m.top1], fmt="none", ecolor="#333", lw=0.7)
    labs = MT[MT.pair == "s0->s1"].model.tolist()
    ax[0].set_xticks(range(len(labs))); ax[0].set_xticklabels(labs, rotation=35, ha="right", fontsize=8)
    ax[0].set_ylabel("top-1 (consensus pairs, eval only)"); ax[0].set_ylim(0, 1.05)
    ax[0].legend(fontsize=8, frameon=False); ax[0].set_title("Across days, test shanks 0/3", fontsize=9)
    cols, lr = MODELS["all"]
    contrib = -lr.coef_[0] * np.median(Zn[:, cols], 0)                     # typical push of a non-match's score
    ax[1].barh(range(len(cols)), contrib, color=["#5b6670" if c > 0 else "#d6361e" for c in contrib])
    ax[1].set_yticks(range(len(cols))); ax[1].set_yticklabels([FEATS[c] for c in cols])
    ax[1].invert_yaxis(); ax[1].set_xscale("symlog", linthresh=0.1)
    ax[1].set_xlabel("−weight × median z of non-matches\n(how far a typical non-match is pushed down; red = wrong sign)")
    ax[1].set_title("lr all, fitted on halves (train shanks 1–2)", fontsize=9)
    W["all_contrib_nonmatch"] = pd.Series(contrib, index=[FEATS[c] for c in cols])
    W.to_csv(f"{OUT}/lr_weights.csv")
    fig.tight_layout(); fig.savefig(f"{FIG}/f21_top1.png", dpi=150); plt.close(fig)

    json.dump(dict(sessions=names, train_shanks=TRAIN, test_shanks=TEST, scale=scale, ratios=RATIOS, gate_um=GATE,
                   n_pos=len(Zp), n_neg=len(Zn), seconds=time.time() - t0), open(f"{OUT}/config.json", "w"), indent=1)
    pd.set_option("display.width", 250)
    print(MT.round(3).to_string(index=False))
    print("\npaired top-1 vs F1.2 raw cos + gate (both directions):")
    print(PR.round(3).to_string(index=False))
    print(f"done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
