"""F2.4: accept a cross-day match only if it sits within the unit's OWN half-to-half range, and/or clearly beats the runner-up.

Model and features as F2.3 (code/f23_overmatch.build: F2.1 halves model, non-negative weights, clean own10u positions).
Score = log-odds that two unit-halves are the same unit. For unit u:
  self score  s_u = score(u early, u late) within its own day: how close the unit sits to itself
Candidate v for u (the best-scoring unit of the other half-set) is accepted when every active rule passes:
  self-range  score(u, v) >= min(s_u, s_v) - delta   (v must sit about as close as each unit's own other half; delta =
              slack for day-to-day change, in log-odds)
  margin      score(u, v) - score(u, runner-up) >= m
  mutual      u is also v's best candidate
Evaluated two ways, both per rule set:
  within day (truth from Kilosort halves, test shanks 0/3, all 3 sessions): hit = true other half accepted; false = with the
    true half removed, some other unit accepted
  across days (E2 consensus pairs, evaluation only, test shanks): recall = partner accepted; false-match rate = with the
    partner removed, some other unit accepted; plus the share of all A units given a match
Usage: python code/f24_selfrange.py -> runs/f24_selfrange/
"""
from __future__ import annotations

import itertools
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "code")
from f21_proxy import FEATS, SESS, TEST, correct, half, raw_dist  # noqa: E402
from f23_overmatch import build  # noqa: E402

OUT = "runs/f24_selfrange"
DELTAS = [None, 0.0, 1.0, 2.0, 3.0, 4.0]
MARGINS = [None, 0.5, 1.0, 2.0, 3.0]
MUTUAL = [False, True]


def decide(S, sa, sb, delta, margin, mutual, rows=None):
    """For each row i of S (candidates in columns): (best column, accepted?)."""
    rows = np.arange(len(S)) if rows is None else rows
    best = S[rows].argmax(1)
    v = S[rows, best]
    ok = np.ones(len(rows), bool)
    if delta is not None:
        ok &= v >= np.minimum(sa[rows], sb[best]) - delta
    if margin is not None:
        srt = np.sort(S[rows], 1)
        second = srt[:, -2] if S.shape[1] > 1 else np.full(len(rows), -np.inf)
        ok &= (v - second) >= margin
    if mutual:
        ok &= S[:, best].argmax(0) == rows
    return best, ok


def main():
    os.makedirs(OUT, exist_ok=True)
    TB, score = build("own10u", True)
    # within-day blocks (test shanks): S[i, j] = score(early i, late j); self scores = diagonal
    WD = []
    for T in TB:
        for k in TEST:
            m = np.flatnonzero(T["shank"] == k)
            S = score(raw_dist(half(T, 0, m), half(T, 1, m)))
            WD.append((S, np.diag(S).copy()))
    # self scores for every unit of every session (both shanks used below)
    SELF = []
    for T in TB:
        s = np.full(len(T["unit"]), np.nan)
        for k in sorted(set(T["shank"])):
            m = np.flatnonzero(T["shank"] == k)
            s[m] = np.diag(score(raw_dist(half(T, 0, m), half(T, 1, m))))
        SELF.append(s)
    E2 = pd.read_csv("runs/e2_crossday/pairs.csv")
    TA = TB[0]
    XD = {}
    for bi, sb in enumerate(SESS[1:], start=1):
        TBb = TB[bi]; PA, PB = half(TA, 1), half(TBb, 0)
        e = E2[(E2.sess_a == 0) & (E2.sess_b == sb) & E2.shank.isin(TEST)]
        blocks = []
        for k in TEST:
            mA, mB = np.flatnonzero(TA["shank"] == k), np.flatnonzero(TBb["shank"] == k)
            PBc, _, _ = correct(PA, PB, mA, mB)
            S = score(raw_dist({f: PA[f][mA] for f in FEATS}, PBc))
            ua = {int(u): i for i, u in enumerate(TA["unit"][mA])}; ub = {int(u): i for i, u in enumerate(TBb["unit"][mB])}
            cp = [(ua[u], ub[v]) for u, v in zip(e.unit_a[e.shank == k], e.unit_b[e.shank == k]) if u in ua and v in ub]
            blocks.append((S, SELF[0][mA], SELF[bi][mB], cp))
        XD[sb] = blocks

    res = []
    for delta, margin, mutual in itertools.product(DELTAS, MARGINS, MUTUAL):
        r = dict(delta=delta, margin=margin, mutual=mutual)
        hit, fal = [], []
        for S, s in WD:
            b, ok = decide(S, s, s, delta, margin, mutual)
            hit += list(ok & (b == np.arange(len(S))))
            Sn = S.copy(); np.fill_diagonal(Sn, -np.inf)
            b, ok = decide(Sn, s, s, delta, margin, mutual)
            fal += list(ok)
        r.update(within_hit=np.mean(hit), within_false=np.mean(fal))
        for sb, blocks in XD.items():
            rec, fm, mt = [], [], []
            for S, sa, sbb, cp in blocks:
                b, ok = decide(S, sa, sbb, delta, margin, mutual)
                mt += list(ok)
                for i, j in cp:
                    rec.append(bool(ok[i] and b[i] == j))
                    Sn = S.copy(); Sn[:, j] = -np.inf                     # partner gone from day B
                    bn, okn = decide(Sn, sa, sbb, delta, margin, mutual, rows=np.array([i]))
                    fm.append(bool(okn[0]))
            r.update({f"s{sb}_recall": np.mean(rec), f"s{sb}_false_match": np.mean(fm), f"s{sb}_A_matched": np.mean(mt)})
        res.append(r)
    R = pd.DataFrame(res)
    R.to_csv(f"{OUT}/rules.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
    print("self scores (log-odds, own halves): " + ", ".join(
        f"{TB[i]['unit'].size} units p10/50/90 {np.nanpercentile(s, [10, 50, 90]).round(2).tolist()}" for i, s in enumerate(SELF)))
    show = R[(R.within_false <= 0.12)].sort_values("s1_recall", ascending=False)
    print(R.round(3).to_string(index=False))
    print("\nbest one-day recall with within-day false rate <= 5% / 2% / 1%:")
    for cap in (0.05, 0.02, 0.01):
        q = R[R.within_false <= cap].sort_values(["s1_recall", "s1_false_match"], ascending=[False, True]).head(3)
        print(f"-- within_false <= {cap}\n" + q.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
