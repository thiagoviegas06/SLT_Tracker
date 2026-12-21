"""Relabelled test, all 5 methods, per day: matches made, correct, wrong, recall, accuracy.

Units = h1 units scored by all 5 methods (ours keeps units with >= 240 spikes per half). Truth (same for every
method, partner = h2 half given to UnitMatch / pyDANT, even if ours dropped it for < 240 spikes): the same original
unit in h2 (relabel id + 100000).
  UnitMatch / + SLT : hs_um.py runs (relabel/runs/um_none|um_add), symmetrised MatchProb; top-1 per h1 unit,
                      accepted if > 0.5 (at most one match per unit)
  pyDANT            : relabel/dant_runs (plain, seed 1234);  pyDANT + SLT: relabel/runs/dant_slt
  ours              : relabel/results/ours_<day>.csv
matches = correct + wrong (every accepted h1 -> h2 link), recall = correct / units with a partner,
accuracy = correct / matches.
usage: python rl_score5.py  -> relabel/results/five_methods_per_day.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import hs_config as C  # noqa: E402
import rl_score as R  # noqa: E402

RL = C.ROOT / "relabel"
RELABEL = 100000


def um(mode, day):
    d = RL / "runs" / (mode if mode.startswith("dum") else f"um_{mode}") / day   # dum*: DeepUnitMatch_GT/code/dum_run.py
    P = np.load(d / "MatchProb.npy"); P = (P + P.T) / 2
    z = np.load(d / "UniqueIDs.npz"); sid, oid = z["session_id"].ravel(), z["original_ids"].ravel()
    a, b = np.flatnonzero(sid == 0), np.flatnonzero(sid == 1)
    hb = set((oid[b] - RELABEL).tolist())
    rows = []
    for i in a:
        u = int(oid[i]); j = int(np.argmax(P[i, b]))           # top-1: best h2 unit only, if P > 0.5
        acc = {int(oid[b[j]]) - RELABEL} if P[i, b[j]] > 0.5 else set()
        rows.append(dict(unit=u, has_partner=u in hb, correct=u in acc, n_wrong=len(acc - {u})))
    return pd.DataFrame(rows)


def dant(run_dir, day):
    U = pd.read_csv(RL / "dant_input" / day / "units.csv")
    U["cl"] = np.load(run_dir / day / "IdxCluster.npy").ravel().astype(int)[U.dant_index]
    h2 = U[U.half == "h2"]
    rows = []
    for r in U[U.half == "h1"].itertuples():
        same = h2[(h2.cl == r.cl) & (r.cl != -1)]
        rows.append(dict(unit=r.orig_cluster, has_partner=bool((h2.orig_cluster == r.orig_cluster).any()),
                         correct=bool((same.orig_cluster == r.orig_cluster).any()),
                         n_wrong=int((same.orig_cluster != r.orig_cluster).sum())))
    return pd.DataFrame(rows)


def ours_variant(name):
    """our tracker's new-dataset versions on AL032 (al_ours_variants.py): relabel/results/ours_<name>_<day>.csv"""
    def f(day):
        R = pd.read_csv(RL / "results" / f"ours_{name}_{day}.csv")
        return pd.DataFrame(dict(unit=R.h1_unit, has_partner=R.partner_in_shank, top1_correct=R.top1_correct,
                                 correct=R.accepted & R.top1_correct, n_wrong=(R.accepted & ~R.top1_correct).astype(int)))
    return f


GET = {"UnitMatch": lambda d: um("none", d), "UnitMatch + SLT": lambda d: um("add", d),
       "pyDANT": lambda d: dant(RL / "dant_runs", d), "pyDANT + SLT": lambda d: dant(RL / "runs" / "dant_slt", d),
       "Ours (SLT codebook)": R.ours_table, "Ours, no range rule": ours_variant("norange"),
       "Ours, no range rule + SLT network": ours_variant("norange_slt"),
       "Ours, no range rule, DREDge": ours_variant("norange_dredge"),
       "Ours, no range rule + SLT network, DREDge": ours_variant("norange_slt_dredge"),
       "Ours, fragment-aware rules, DREDge": ours_variant("frag_dredge"),
       "Ours, fragment-aware rules + SLT network, DREDge": ours_variant("frag_slt_dredge"),
       # AL036: held-out model = model_m6_2 (dum6_*); the shipped model (dum_*) was trained on AL036 too
       "DeepUnitMatch, held-out model": lambda d: um("dum6_none", d),
       "DeepUnitMatch, held-out model + SLT": lambda d: um("dum6_add", d),
       "DeepUnitMatch, shipped model (saw AL036)": lambda d: um("dum_none", d),
       "DeepUnitMatch, shipped model (saw AL036) + SLT": lambda d: um("dum_add", d)}


def main():
    out = []
    for day in [d for d in C.DAYS if d not in C.EXCLUDE_RESORT]:
        T = {}
        for m, f in GET.items():
            try:
                T[m] = f(day)
            except FileNotFoundError:
                pass
        if len(T) < len(GET):
            print(f"[score5] {day}: skipped (not every method is ready)"); continue
        common = set.intersection(*[set(t.unit) for t in T.values()])
        # one answer key for every method: the unit has a partner if its h2 half was given to the trackers
        # (pyDANT's h2 units = UnitMatch's). Ours drops h2 halves with < 240 spikes from its own candidates;
        # those pairs still count, as misses, instead of vanishing from its denominator.
        ref = T["pyDANT"].set_index("unit").has_partner
        for m, t in T.items():
            t = t[t.unit.isin(common)].copy()
            t["has_partner"] = t.unit.map(ref).astype(bool)
            n = int(t.has_partner.sum()); c = int((t.correct & t.has_partner).sum()); w = int(t.n_wrong.sum())
            out.append(dict(day=day, method=m, units=n, matches=c + w, correct=c, wrong=w,
                            recall=round(c / n, 4), accuracy=round(c / (c + w), 4) if c + w else None))
    if not out:
        print("[score5] nothing scored yet"); return
    D = pd.DataFrame(out)
    print(f"[score5] {D.day.nunique()} of {len(C.DAYS) - len(C.EXCLUDE_RESORT)} days scored")
    D.to_csv(RL / "results" / "five_methods_per_day.csv", index=False)
    S = D.groupby("method", sort=False)[["units", "matches", "correct", "wrong"]].sum()
    S["recall"] = (S.correct / S.units).round(3); S["accuracy"] = (S.correct / S.matches).round(3)
    pd.set_option("display.width", 220)
    print(S.to_string())


if __name__ == "__main__":
    main()
