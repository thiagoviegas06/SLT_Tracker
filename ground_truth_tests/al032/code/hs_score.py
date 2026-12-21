"""Score the 5 methods on the re-sorted halves against runs/ground_truth_final (11 days).

Answer key, restricted to the unit set every method got (trackers/units/<day>.csv):
  certain pairs  : same neuron in h1 and h2 under both reference sorts
  no-partner     : units with no clean partner in the other half under both references
Predicted matches (h1 unit, h2 unit):
  UnitMatch : symmetrised MatchProb (P + P.T)/2, top-1 h2 unit per h1 unit, accepted if > 0.5
  pyDANT    : same IdxCluster (!= -1)
  ours      : accepted mutual-best pairs (hs_ours.py)
Metrics:
  recall          share of certain pairs predicted
  wrong           predictions that touch a certain-pair unit but pair it with the wrong partner
  false (no-partner) no-partner units that got matched to anything
  precision       correct / (correct + wrong + no-partner matches)
usage: python hs_score.py  -> trackers/results/summary.csv, per_day.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import hs_config as C  # noqa: E402

TR = C.ROOT / "trackers"
DAYS = [d for d in C.AL032_DAYS if d != "2020-03-19"]
METHODS = ["UnitMatch", "UnitMatch + SLT", "pyDANT", "pyDANT + SLT", "ours",
           "Ours, no range rule", "Ours, no range rule + SLT network",
           "DeepUnitMatch", "DeepUnitMatch + SLT", "DeepUnitMatch, held-out model", "DeepUnitMatch, held-out model + SLT",   # al_ours_variants.py
           "Ours, no range rule, DREDge", "Ours, no range rule + SLT network, DREDge",
           "Ours, fragment-aware rules, DREDge", "Ours, fragment-aware rules + SLT network, DREDge"]   # al_frag.py


def um_pairs(mode, day):
    d = TR / "runs" / (mode if mode.startswith("dum") else f"um_{mode}") / day   # dum*: DeepUnitMatch_GT/code/dum_run.py
    P = np.load(d / "MatchProb.npy"); P = (P + P.T) / 2
    z = np.load(d / "UniqueIDs.npz")
    sid, oid = z["session_id"].ravel(), z["original_ids"].ravel()
    a, b = np.flatnonzero(sid == 0), np.flatnonzero(sid == 1)
    Q = P[np.ix_(a, b)]; j = Q.argmax(1); keep = Q[np.arange(len(a)), j] > 0.5     # top-1 per h1 unit
    return set(zip(oid[a[keep]].tolist(), oid[b[j[keep]]].tolist()))


def dant_pairs(arm, day):
    U = pd.read_csv(TR / "dant_input" / day / "units.csv")
    U["cl"] = np.load(TR / "runs" / f"dant_{arm}" / day / "IdxCluster.npy").ravel().astype(int)[U.dant_index]
    U = U[U.cl != -1]
    m = U[U.half == "h1"].merge(U[U.half == "h2"], on="cl")
    return set(zip(m.cluster_id_x.tolist(), m.cluster_id_y.tolist()))


def ours_pairs(day, sub="ours"):
    R = pd.read_csv(TR / "runs" / sub / f"{day}.csv")
    R = R[R.accepted]
    return set(zip(R.h1_unit.tolist(), R.best_h2.tolist()))


GET = {"UnitMatch": lambda d: um_pairs("none", d), "UnitMatch + SLT": lambda d: um_pairs("add", d),
       "pyDANT": lambda d: dant_pairs("plain", d), "pyDANT + SLT": lambda d: dant_pairs("slt", d),
       "ours": ours_pairs, "Ours, no range rule": lambda d: ours_pairs(d, "ours_norange"),
       "Ours, no range rule + SLT network": lambda d: ours_pairs(d, "ours_norange_slt"),
       "DeepUnitMatch": lambda d: um_pairs("dum_none", d),
       "DeepUnitMatch + SLT": lambda d: um_pairs("dum_add", d),
       "DeepUnitMatch, held-out model": lambda d: um_pairs("dum6_none", d),
       "DeepUnitMatch, held-out model + SLT": lambda d: um_pairs("dum6_add", d),
       "Ours, no range rule, DREDge": lambda d: ours_pairs(d, "ours_norange_dredge"),
       "Ours, no range rule + SLT network, DREDge": lambda d: ours_pairs(d, "ours_norange_slt_dredge"),
       "Ours, fragment-aware rules, DREDge": lambda d: ours_pairs(d, "ours_frag_dredge"),
       "Ours, fragment-aware rules + SLT network, DREDge": lambda d: ours_pairs(d, "ours_frag_slt_dredge")}


def key(day):
    s = f"AL032_{day}"
    U = pd.read_csv(TR / "units" / f"{day}.csv")
    in1, in2 = set(U.cluster_id[U.half == "h1"]), set(U.cluster_id[U.half == "h2"])
    p = pd.read_csv(C.RUNS / "ground_truth_final" / f"{s}_pairs.csv")
    pairs = {(a, b) for a, b in zip(p.h1_cluster, p.h2_cluster) if a in in1 and b in in2}
    n = pd.read_csv(C.RUNS / "ground_truth_final" / f"{s}_nopartner.csv")
    nop1 = {c for h, c in zip(n.half, n.cluster_id) if h == "h1" and c in in1}
    nop2 = {c for h, c in zip(n.half, n.cluster_id) if h == "h2" and c in in2}
    return pairs, nop1, nop2


def score(pred, pairs, nop1, nop2):
    t1 = {a: b for a, b in pairs}; t2 = {b: a for a, b in pairs}
    correct = len(pred & pairs)
    wrong = sum(1 for a, b in pred if (a, b) not in pairs and (a in t1 or b in t2))
    nop_hit = len({a for a, _ in pred if a in nop1}) + len({b for _, b in pred if b in nop2})
    return dict(certain_pairs=len(pairs), found=correct, wrong=wrong, no_partner_units=len(nop1) + len(nop2),
                no_partner_matched=nop_hit)


def main():
    rows = []
    for day in DAYS:
        pairs, nop1, nop2 = key(day)
        for m in METHODS:
            try:
                pred = GET[m](day)
            except FileNotFoundError as e:
                print(f"[score] {m} {day}: missing {e.filename}"); continue
            rows.append(dict(day=day, method=m, **score(pred, pairs, nop1, nop2)))
    D = pd.DataFrame(rows)
    (TR / "results").mkdir(exist_ok=True)
    D.to_csv(TR / "results" / "per_day.csv", index=False)
    S = D.groupby("method", sort=False)[["certain_pairs", "found", "wrong", "no_partner_units",
                                         "no_partner_matched"]].sum().reindex(METHODS).dropna()
    S["days"] = D.groupby("method").size().reindex(S.index)
    S["recall"] = (S.found / S.certain_pairs).round(3)
    S["precision"] = (S.found / (S.found + S.wrong + S.no_partner_matched)).round(3)
    S["false_match_rate_no_partner"] = (S.no_partner_matched / S.no_partner_units).round(3)
    # day-level bootstrap of recall differences vs plain versions
    rng = np.random.default_rng(0)
    piv = D.pivot(index="day", columns="method", values="found"); tot = D.groupby("day").certain_pairs.first()
    for a, b in (("UnitMatch + SLT", "UnitMatch"), ("pyDANT + SLT", "pyDANT")):
        if a in piv and b in piv and piv[[a, b]].notna().all().all():
            diffs = []
            for _ in range(5000):
                ix = rng.choice(len(piv), len(piv))
                diffs.append((piv[a].values[ix].sum() - piv[b].values[ix].sum()) / tot.values[ix].sum())
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            print(f"recall {a} - {b}: {(piv[a].sum() - piv[b].sum()) / tot.sum():+.3f} (95% day bootstrap {lo:+.3f}, {hi:+.3f})")
    S.to_csv(TR / "results" / "summary.csv")
    pd.set_option("display.width", 200)
    print(S.to_string())


if __name__ == "__main__":
    main()
