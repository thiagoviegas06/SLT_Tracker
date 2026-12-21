"""F2.3: does the proxy matcher over-match? Score thresholds and a partner-removed null (no new data, no training beyond F2.1).

F2.1's top-1 / one-to-one assignment always pairs every day-A unit with some day-B unit. Here the F2.1 model (lr all, fitted
on within-day halves of shanks 1-2) is applied with the clean F2.2 positions (own10u: channels from the unit's own pooled
96-contact mean, no sorter input) and its score P(same unit) is thresholded.
  consensus pairs   P of the true cross-day pair (E2, evaluation only)
  partner removed   for each consensus A unit, its best P over day B with its true partner taken out: every accepted
                    match there is a false match, so its pass rate = false-match rate for a unit whose partner is gone
  all A units       best P over day B (how many units the model would call matched)
  within day        halves of the same unit (true) and the best other unit (false), test shanks
Score = LR log-odds (probabilities saturate). Thresholds: 0 (P > 0.5) and label-free ones, the 90/95/99th percentile of
within-day best-other-unit log-odds on the test shanks (10/5/1% of a day's units would accept a wrong unit). Matching = one-to-one assignment, then the
threshold. Usage: python code/f23_overmatch.py [--variant own10u] -> runs/f23_overmatch/
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, "code")
from f21_proxy import FEATS, SESS, TEST, TRAIN, correct, half, raw_dist, zfeat  # noqa: E402

OUT = "runs/f23_overmatch"


def build(variant="own10u", nonneg=True):
    """Unit tables with the chosen positions and the F2.1 halves model; returns (tables, score function of a
    distance tensor -> log-odds)."""
    TB = list(np.load("runs/f21_proxy/units.npz", allow_pickle=True)["tables"])
    if variant != "f21":
        P = pd.read_csv("runs/f22_fullshank/positions.csv")
        for si, T in enumerate(TB):
            for h in (0, 1):
                q = P[(P.sess == si) & (P.half == h)].set_index("unit")
                for k in ("depth", "x"):
                    T[f"{k}{h}"] = q.loc[T["unit"], f"{variant}_{k}"].values
    pos, neg = [], []
    for T in TB:
        for k in TRAIN:
            m = np.flatnonzero(T["shank"] == k)
            D = raw_dist(half(T, 0, m), half(T, 1, m)); ii = np.eye(len(m), dtype=bool)
            pos.append(D[ii]); neg.append(D[~ii])
    Pd, Nd = np.concatenate(pos), np.concatenate(neg)
    scale = {f: (float(np.median(Pd[:, k])) if f in ("raw", "l1sc") else
                 float(1.4826 * np.median(np.abs(Pd[:, k] - np.median(Pd[:, k])))) + 1e-6) for k, f in enumerate(FEATS)}
    X = np.r_[zfeat(Pd, scale), zfeat(Nd, scale)]; y = np.r_[np.ones(len(Pd)), np.zeros(len(Nd))]
    lr = LogisticRegression(class_weight="balanced", C=1.0, max_iter=2000).fit(X, y)
    if nonneg:
        from scipy.optimize import minimize
        sw = np.where(y == 1, 0.5 / y.mean(), 0.5 / (1 - y.mean()))
        def loss(p):
            m = -X @ p[:-1] + p[-1]                                       # score = b - sum w_k z_k, w_k >= 0
            ll = np.logaddexp(0, -m) * y + np.logaddexp(0, m) * (1 - y)
            g = 1 / (1 + np.exp(-m)) - y
            return (sw * ll).sum() / len(y) + 0.5 * (p[:-1] ** 2).sum() / len(y), \
                np.r_[-(X * (sw * g)[:, None]).sum(0) / len(y) + p[:-1] / len(y), (sw * g).sum() / len(y)]
        r = minimize(loss, np.r_[np.full(X.shape[1], 0.1), 0.0], jac=True, method="L-BFGS-B",
                     bounds=[(0, None)] * X.shape[1] + [(None, None)])
        lr.coef_, lr.intercept_ = -r.x[None, :-1], r.x[-1:]
    print("weights:", dict(zip(FEATS, (-lr.coef_[0]).round(3))), "intercept", round(float(lr.intercept_[0]), 2))
    # log-odds (decision function): the balanced-class probabilities saturate at 1.0, so thresholds are set on this
    prob = lambda D: lr.decision_function(zfeat(D, scale).reshape(-1, len(FEATS))).reshape(D.shape[:2])  # noqa: E731
    return TB, prob


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="own10u", help="F2.2 position variant, or 'f21' for the cached positions")
    ap.add_argument("--nonneg", action="store_true",
                    help="constrain every weight so a larger distance never raises the score (class-balanced logistic loss)")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    TB, prob = build(a.variant, a.nonneg)

    # within day, test shanks: same-unit halves and best other unit
    w_same, w_other = [], []
    for T in TB:
        for k in TEST:
            m = np.flatnonzero(T["shank"] == k)
            S = prob(raw_dist(half(T, 0, m), half(T, 1, m)))
            w_same += list(np.diag(S)); w_other += list(np.where(np.eye(len(m), dtype=bool), -np.inf, S).max(1))
    w_same, w_other = np.array(w_same), np.array(w_other)
    THR = {"log-odds > 0 (P > 0.5)": 0.0}
    for pct in (90, 95, 99):
        t = float(np.percentile(w_other, pct))
        THR[f"within-day best-other {pct}th pct ({t:.1f})"] = t

    E2 = pd.read_csv("runs/e2_crossday/pairs.csv")
    rows, dist = [], {}
    TA = TB[0]
    for bi, sb in enumerate(SESS[1:], start=1):
        TBb = TB[bi]; PA, PB = half(TA, 1), half(TBb, 0)
        e = E2[(E2.sess_a == 0) & (E2.sess_b == sb) & E2.shank.isin(TEST)]
        cons, null, best_all, asg_all, n_good = [], [], [], [], 0
        asg_cons_ok = []
        for k in TEST:
            mA, mB = np.flatnonzero(TA["shank"] == k), np.flatnonzero(TBb["shank"] == k)
            PBc, _, _ = correct(PA, PB, mA, mB)
            S = prob(raw_dist({f: PA[f][mA] for f in FEATS}, PBc))
            n_good += int((TA["quality"][mA] == "good").sum())
            ua = {int(u): i for i, u in enumerate(TA["unit"][mA])}; ub = {int(u): i for i, u in enumerate(TBb["unit"][mB])}
            cp = [(ua[u], ub[v]) for u, v in zip(e.unit_a[e.shank == k], e.unit_b[e.shank == k]) if u in ua and v in ub]
            ri, ci = linear_sum_assignment(-S)
            asg = dict(zip(ri, ci))
            best_all += list(S.max(1)); asg_all += [S[i, asg[i]] for i in range(len(mA)) if i in asg]
            for i, j in cp:
                cons.append(S[i, j]); null.append(np.delete(S[i], j).max())
                asg_cons_ok.append((asg.get(i) == j, S[i, j]))
        cons, null, best_all, asg_all = map(np.array, (cons, null, best_all, asg_all))
        dist[sb] = dict(cons=cons, null=null, best_all=best_all)
        for name, t in THR.items():
            ok = np.array([hit and p > t for hit, p in asg_cons_ok])
            rows.append(dict(pair=f"s0->s{sb}", threshold=name, t=t, n_A_units=len(best_all), n_A_good=n_good,
                             n_consensus=len(cons),
                             consensus_recall=float(ok.mean()),
                             false_match_rate_partner_removed=float((null > t).mean()),
                             A_units_matched=int((asg_all > t).sum()),
                             A_units_matched_frac=float((asg_all > t).mean()),
                             within_same_pass=float((w_same > t).mean()), within_other_pass=float((w_other > t).mean())))
    from sklearn.metrics import roc_auc_score
    for sb, d in dist.items():
        auc = roc_auc_score(np.r_[np.ones(len(d["cons"])), np.zeros(len(d["null"]))], np.r_[d["cons"], d["null"]])
        print(f"s0->s{sb}: AUC consensus pair vs best wrong unit (partner removed) {auc:.3f}")
    tag = a.variant + ("_nonneg" if a.nonneg else "")
    R = pd.DataFrame(rows); R.to_csv(f"{OUT}/thresholds_{tag}.csv", index=False)
    pd.set_option("display.width", 250)
    print(f"variant {a.variant}; LR fitted on {len(Pd)} matches / {len(Nd)} non-matches (train shanks)")
    print(R.round(3).to_string(index=False))
    q = lambda v: np.percentile(v, [10, 50, 90]).round(3).tolist()  # noqa: E731
    for sb, d in dist.items():
        print(f"s0->s{sb}: P(same) 10/50/90 pct  consensus {q(d['cons'])}  partner-removed best {q(d['null'])}  "
              f"all A best {q(d['best_all'])}")
    print(f"within day: same-unit halves {q(w_same)}  best other unit {q(w_other)}")
    np.savez(f"{OUT}/dist_{tag}.npz", w_same=w_same, w_other=w_other,
             **{f"{k}_s{sb}": v for sb, d in dist.items() for k, v in d.items()})


if __name__ == "__main__":
    main()
