"""F2.12: self-training of the proxy matcher on its own confident cross-day matches.

Round 0 = the F2.4 model (non-negative logistic regression on within-day halves of train shanks 1-2, own10u positions).
Each round r -> r+1:
  1. TRAIN shanks 1-2, all 6 pairs of sessions 0/1/3/4: DREDge nonrigid depth correction (default, F2.8) with the other
     offsets re-estimated under model r; null-calibrated delta* (F2.11: circular depth shift, null false rate <= 5%)
     under model r; confident matches = mutual best + margin 1 + own range delta*.
  2. refit the non-negative weights on: within-day halves (as F2.4) + cross-day confident matches (positives) and, for
     each confident A unit, every other B unit on its shank (negatives). Noise scales stay the within-day ones (the
     weights absorb any rescaling). Class-balanced.
Evaluation each round, TEST shanks 0/3 (no labels in fitting; trackers evaluation only): the F2.9 headline with rules
mutual + m1 and mutual + m1 + delta*(null <= 5%, recomputed for that model on the test shanks), triangle closure, and the
within-day hit / every-partner-removed false rate at that delta.
Usage: python code/f212_selftrain.py [--rounds 3] -> runs/f212_selftrain/
"""
from __future__ import annotations

import argparse
import contextlib
import itertools
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, "code")
from f21_proxy import FEATS, TEST, TRAIN, half, raw_dist, zfeat  # noqa: E402
from f24_selfrange import decide  # noqa: E402
from f26_motion import apply  # noqa: E402
from f211_nulldelta import DELTAS, SHIFTS, accept_rate, circ, pick  # noqa: E402
import f23_overmatch as F23  # noqa: E402
import f25_triangles as F25  # noqa: E402
import f27_dredge as F27  # noqa: E402
import f29_headline as F29  # noqa: E402

OUT = "runs/f212_selftrain"
TARGET = 0.05


def fit_nonneg(X, y):
    """class-balanced logistic loss, score = b - X @ w, w >= 0 (as f23_overmatch.build); returns (w, b)."""
    sw = np.where(y == 1, 0.5 / y.mean(), 0.5 / (1 - y.mean()))

    def loss(p):
        m = -X @ p[:-1] + p[-1]
        ll = np.logaddexp(0, -m) * y + np.logaddexp(0, m) * (1 - y)
        g = 1 / (1 + np.exp(-m)) - y
        return (sw * ll).sum() / len(y) + 0.5 * (p[:-1] ** 2).sum() / len(y), \
            np.r_[-(X * (sw * g)[:, None]).sum(0) / len(y) + p[:-1] / len(y), (sw * g).sum() / len(y)]
    r = minimize(loss, np.r_[np.full(X.shape[1], 0.1), 0.0], jac=True, method="L-BFGS-B",
                 bounds=[(0, None)] * X.shape[1] + [(None, None)])
    return r.x[:-1], r.x[-1]


def make_score(w, b, scale):
    return lambda D: b - zfeat(D, scale).reshape(-1, len(FEATS)).dot(w).reshape(D.shape[:2])


def self_scores(TB, score):
    out = []
    for T in TB:
        v = np.full(len(T["unit"]), np.nan)
        for k in sorted(set(T["shank"])):
            m = np.flatnonzero(T["shank"] == k)
            v[m] = np.diag(score(raw_dist(half(T, 0, m), half(T, 1, m))))
        out.append(v)
    return out


def pair_blocks(TB, score, SELF, shanks):
    """{(sa, sb): [(k, mA, mB, S, S_null list)]} with the DREDge default correction under this score."""
    SESS = F25.SESS
    out = {}
    for ia, ib in itertools.combinations(range(len(SESS)), 2):
        sa, sb = SESS[ia], SESS[ib]
        PA, PB = half(TB[ia], 1), half(TB[ib], 0)
        bl = []
        for k in shanks:
            mA, mB = np.flatnonzero(TB[ia]["shank"] == k), np.flatnonzero(TB[ib]["shank"] == k)
            SD = F27.session_disp(k, "nonrigid")
            dB = SD[sb](PB["depth"][mB]) - SD[sa](PB["depth"][mB])
            off = F27.refine(PA, PB, mA, mB, score, dB)[0]
            PAk, PBc = {f: PA[f][mA] for f in FEATS}, apply(PA, PB, mA, mB, off)
            D = raw_dist(PAk, PBc)
            Dn = [raw_dist(PAk, dict(PBc, depth=circ(PBc["depth"], d))) for d in SHIFTS]
            bl.append((k, mA, mB, D, Dn, SELF[ia][mA], SELF[ib][mB]))
        out[(sa, sb)] = bl
    return out


def null_delta(blocks, score):
    null = [(score(Dn), sa, sb) for (_, _, _, _, Dns, sa, sb) in blocks for Dn in Dns]
    return pick(DELTAS, accept_rate(null, DELTAS), TARGET)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=3)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    DEF = json.load(open("runs/f28_dredge_tune/DEFAULT.json"))
    F27.OUT = DEF["dir"]
    # DREDge for the train shanks (same settings as the default; adds motion_shank{1,2}_*.npz next to shanks 0/3)
    if not all(os.path.exists(f"{F27.OUT}/motion_shank{k}_nonrigid.npz") for k in TRAIN):
        F27.SHANKS, F27.WIN_STEP, F27.WIN_SCALE = TRAIN, DEF["win_step_um"], DEF["win_step_um"]
        cfg = f"{F27.OUT}/config_dredge.json"; keep = open(cfg).read()
        with open(f"{OUT}/dredge_train_shanks.log", "w") as fh, contextlib.redirect_stdout(fh):
            F27.stage_dredge()
        open(cfg, "w").write(keep)                                        # keep the test-shank run's config
        print(f"DREDge train shanks done ({time.time() - t0:.0f}s)", flush=True)

    TB, score0 = F23.build("own10u", True)
    TB.append(F25.session4_table())
    # within-day halves training set (train shanks, all 4 sessions) and the within-day noise scales
    pos, neg = [], []
    for T in TB:
        for k in TRAIN:
            m = np.flatnonzero(T["shank"] == k)
            D = raw_dist(half(T, 0, m), half(T, 1, m)); ii = np.eye(len(m), dtype=bool)
            pos.append(D[ii]); neg.append(D[~ii])
    Pd, Nd = np.concatenate(pos), np.concatenate(neg)
    TB3 = TB[:3]                                                          # F2.4's scales came from sessions 0/1/3
    p3 = np.concatenate([raw_dist(half(T, 0, np.flatnonzero(T["shank"] == k)), half(T, 1, np.flatnonzero(T["shank"] == k)))
                         [np.eye((T["shank"] == k).sum(), dtype=bool)] for T in TB3 for k in TRAIN])
    scale = {f: (float(np.median(p3[:, j])) if f in ("raw", "l1sc") else
                 float(1.4826 * np.median(np.abs(p3[:, j] - np.median(p3[:, j])))) + 1e-6) for j, f in enumerate(FEATS)}

    models = {0: score0}
    W_rows, H_all, T_all, WD_all, CF_rows = [], [], [], [], []
    for r in range(a.rounds + 1):
        score = models[r]
        SELF = self_scores(TB, score)
        # ---- evaluation of model r on the test shanks
        tb = pair_blocks(TB, score, SELF, TEST)
        dstar = {p: null_delta(bl, score) for p, bl in tb.items()}
        F25.load_tables = lambda TB=TB, score=score: (TB, score)
        F25.RULES = {"mutual + m1": (None, 1.0, True),
                     "null ≤5%": (lambda sa, sb, d=dstar: (None if np.isinf(d[(sa, sb)]) else d[(sa, sb)]), 1.0, True)}
        with open(f"{OUT}/round{r}_headline.log", "w") as fh, contextlib.redirect_stdout(fh):
            H, C, TR = F29.main(out=f"{OUT}/round{r}")
        H_all.append(H.assign(round=r, delta=[dstar[tuple(map(int, p.split("->")))] for p in H.pair]))
        TR["closed_decided"] = TR.closed / (TR.closed + TR.conflict); T_all.append(TR.assign(round=r))
        for si, T in enumerate(TB):                                       # within day at the median delta*
            dmed = float(np.median(list(dstar.values())))
            hit, fal = [], []
            for k in TEST:
                m = np.flatnonzero(T["shank"] == k)
                S = score(raw_dist(half(T, 0, m), half(T, 1, m))); s = np.diag(S).copy()
                bb, ok = decide(S, s, s, dmed, 1.0, True); hit += list(ok & (bb == np.arange(len(S))))
                Sn = S.copy(); np.fill_diagonal(Sn, -np.inf); fal += list(decide(Sn, s, s, dmed, 1.0, True)[1])
            WD_all.append(dict(round=r, session=F25.SESS[si], delta=dmed, hit=np.mean(hit), false_all_gone=np.mean(fal)))
        print(f"round {r} evaluated ({time.time() - t0:.0f}s)", flush=True)
        if r == a.rounds:
            break
        # ---- confident cross-day matches on the train shanks under model r, then refit
        trb = pair_blocks(TB, score, SELF, TRAIN)
        cpos, cneg = [], []
        for p, bl in trb.items():
            d = null_delta(bl, score); d = None if np.isinf(d) else d
            n_conf = 0
            for (k, mA, mB, D, _, sa, sb) in bl:
                S = score(D)
                bb, ok = decide(S, sa, sb, d, 1.0, True)
                for i in np.flatnonzero(ok):
                    cpos.append(D[i, bb[i]]); cneg.append(np.delete(D[i], bb[i], axis=0)); n_conf += 1
            CF_rows.append(dict(round=r, pair=f"{p[0]}->{p[1]}", delta=d, n_confident=n_conf))
        Cp, Cn = np.array(cpos), np.concatenate(cneg)
        X = np.r_[zfeat(Pd, scale), zfeat(Nd, scale), zfeat(Cp, scale), zfeat(Cn, scale)]
        y = np.r_[np.ones(len(Pd)), np.zeros(len(Nd)), np.ones(len(Cp)), np.zeros(len(Cn))]
        w, b = fit_nonneg(X, y)
        models[r + 1] = make_score(w, b, scale)
        W_rows.append(dict(round=r + 1, intercept=b, n_halves_pos=len(Pd), n_cross_pos=len(Cp), n_cross_neg=len(Cn),
                           **dict(zip(FEATS, w))))
        print(f"round {r + 1} fitted: {len(Cp)} cross-day positives; weights "
              + ", ".join(f"{f} {v:.3f}" for f, v in zip(FEATS, w)), flush=True)

    H = pd.concat(H_all); H["gg_backed"] = H.gg_either / H.n_good_good; H.to_csv(f"{OUT}/headline_rounds.csv", index=False)
    TR = pd.concat(T_all); TR.to_csv(f"{OUT}/triangles_rounds.csv", index=False)
    WD = pd.DataFrame(WD_all); WD.to_csv(f"{OUT}/within_day_rounds.csv", index=False)
    W = pd.DataFrame(W_rows); W.to_csv(f"{OUT}/weights.csv", index=False)
    CF = pd.DataFrame(CF_rows); CF.to_csv(f"{OUT}/confident.csv", index=False)
    json.dump(dict(rounds=a.rounds, target=TARGET, scale=scale, default=DEF, seconds=time.time() - t0),
              open(f"{OUT}/config.json", "w"), indent=1)

    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
    print("\nweights per round (round 0 = F2.4):\n" + W.round(4).to_string(index=False))
    print("\nconfident cross-day matches on train shanks:\n" + CF.pivot(index="pair", columns="round", values="n_confident")
          .to_string())
    h = H[H.rule == "null ≤5%"]
    for col in ("delta", "good_A_to_good", "gg_backed", "cover_pydant", "cover_unitmatch", "recall",
                "false_match_partner_gone"):
        print(f"\n{col} (null ≤5%):\n" + h.pivot(index="pair", columns="round", values=col).round(3).to_string())
    h = H[H.rule == "mutual + m1"]
    for col in ("good_A_to_good", "gg_backed", "recall"):
        print(f"\n{col} (mutual + m1):\n" + h.pivot(index="pair", columns="round", values=col).round(3).to_string())
    print("\nwithin day (test shanks, median delta*):\n" + WD.pivot(index="session", columns="round",
                                                                    values=["hit", "false_all_gone"]).round(3).to_string())
    t = TR[(TR.units == "all") & (TR.rule == "null ≤5%")].pivot(index="triple", columns="round", values="closed_decided")
    print("\ndecided closure (null ≤5%):\n" + t.round(3).to_string())
    print(f"done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
