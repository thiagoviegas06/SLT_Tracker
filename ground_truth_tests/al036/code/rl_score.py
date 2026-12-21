"""Relabelled test, scoring: every h1 unit's true partner is the same Kilosort unit in h2 (id + 100000).

UnitMatch : symmetrised MatchProb (P + P.T)/2 > 0.5 between h1 and h2 units (as compare_sltnn_arms); top-1 = argmax
            over h2 units; also the 'intermediate' UniqueID.
pyDANT    : same IdxCluster (!= -1) = match; top-1 not defined (clustering).
ours      : rl_ours.py output (mutual best + margin + delta).
Reported on each method's own units and on the common set (units all three score).
usage: python rl_score.py 2019-11-22 2020-01-07  -> relabel/results/summary.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

RL = Path(__file__).resolve().parents[1] / "relabel"
RELABEL = 100000


def um_table(day):
    d = RL / "um_runs" / day
    P = np.load(d / "MatchProb.npy"); P = (P + P.T) / 2
    z = np.load(d / "UniqueIDs.npz")
    sid, oid, uid = z["session_id"].ravel(), z["original_ids"].ravel(), z["intermediate"].ravel()
    a, b = np.flatnonzero(sid == 0), np.flatnonzero(sid == 1)
    hb = {int(oid[j]) - RELABEL: j for j in b}
    rows = []
    for i in a:
        u = int(oid[i]); pr = P[i, b]; j = b[int(pr.argmax())]
        acc = set((oid[b[pr > 0.5]] - RELABEL).astype(int).tolist())
        rows.append(dict(unit=u, has_partner=u in hb, top1_correct=int(oid[j]) - RELABEL == u,
                         correct=u in acc, n_wrong=len(acc - {u}),
                         uid_correct=(u in hb) and uid[i] == uid[hb[u]],
                         uid_wrong=int(((uid[b] == uid[i]) & (oid[b] - RELABEL != u)).sum())))
    return pd.DataFrame(rows)


def dant_table(day):
    U = pd.read_csv(RL / "dant_input" / day / "units.csv")
    g = np.load(RL / "dant_runs" / day / "IdxCluster.npy").ravel().astype(int)
    U["cl"] = g[U.dant_index]
    h2 = U[U.half == "h2"]
    rows = []
    for r in U[U.half == "h1"].itertuples():
        same = h2[(h2.cl == r.cl) & (r.cl != -1)]
        rows.append(dict(unit=r.orig_cluster, has_partner=bool((h2.orig_cluster == r.orig_cluster).any()),
                         correct=bool((same.orig_cluster == r.orig_cluster).any()),
                         n_wrong=int((same.orig_cluster != r.orig_cluster).sum())))
    return pd.DataFrame(rows)


def ours_table(day):
    R = pd.read_csv(RL / "results" / f"ours_{day}.csv")
    return pd.DataFrame(dict(unit=R.h1_unit, has_partner=R.partner_in_shank, top1_correct=R.top1_correct,
                             correct=R.accepted & R.top1_correct, n_wrong=(R.accepted & ~R.top1_correct).astype(int)))


def summ(T, method, day, subset):
    P, N = T[T.has_partner], T[~T.has_partner]
    acc = T.correct.sum() + T.n_wrong.sum()
    return dict(day=day, method=method, units=subset, n_h1=len(T), with_partner=len(P),
                top1=round(P.top1_correct.mean(), 3) if "top1_correct" in T else np.nan,
                recall=round(P.correct.mean(), 3), wrong_matches=int(T.n_wrong.sum()),
                precision=round(T.correct.sum() / acc, 3) if acc else np.nan,
                partnerless_matched=f"{int((N.n_wrong > 0).sum())}/{len(N)}")


def main(days):
    out = []
    for day in days:
        tabs = {}
        for m, f in (("UnitMatch", um_table), ("pyDANT", dant_table), ("ours", ours_table)):
            try:
                tabs[m] = f(day)
            except FileNotFoundError as e:
                print(f"[score] {m} {day}: missing {e.filename}")
        common = set.intersection(*[set(t.unit) for t in tabs.values()]) if tabs else set()
        for m, t in tabs.items():
            out.append(summ(t, m, day, "own"))
            out.append(summ(t[t.unit.isin(common)], m, day, "common"))
    S = pd.DataFrame(out)
    S.to_csv(RL / "results" / "summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(S.to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:])
