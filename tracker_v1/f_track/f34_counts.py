"""F3.4: raw unit counts per clue set - how many units each matcher finds across the sessions.

For the ten best distinct clue sets by total train-shank matches (F3.2 sweep, sets differing only by a clue with fitted
weight < 0.01 merged) plus the current matcher, re-run exactly as f32_sweep (good pool, delta* = min(cross-day masked
null, within-day own-half-removed null), mutual + margin 1) and count, per shank group (train 1-2: label-free; test 0/3):
  matches        accepted good-good matches summed over the 6 session pairs
  units_ge2      distinct units that are matched to at least one other session (connected components of the match
                 graph over the 4 sessions with >= 2 sessions; a component with two units of one session is 'merged')
  chain4         units followed through all four sessions: 0->1->3->4 by consecutive-session matches
  chain4_closed  of those, chains whose direct links (0->3, 0->4, 1->4) do not contradict them
Trackers (test shanks, same good units): the same counts from pyDANT / UnitMatch links (evaluation only).
Usage: python code/f34_counts.py -> runs/f34_counts/counts.csv
"""
from __future__ import annotations

import itertools
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "code")
import f32_sweep as F32  # noqa: E402
from f21_proxy import TEST, TRAIN, zfeat  # noqa: E402
from f24_selfrange import decide  # noqa: E402
from f212_selftrain import fit_nonneg, pair_blocks, self_scores  # noqa: E402
from e2_crossday_pairs import DANT_V, MAPPING, UM, pairs  # noqa: E402

OUT = "runs/f34_counts"
SESS = F32.SESS
G = {"shape": ["l1sc"], "raw": ["raw"], "width": ["width"], "depth": ["depth"], "x": ["x"], "amp": ["lamp"],
     "rate": ["lrate"], "delay": ["dly_r", "dly_y"], "lag": ["lag_dom", "lag_spr"], "decay": ["dec_lam", "dec_z"], "wdecay": ["wdec"]}
CUR = "shape+raw+width+depth+x+amp+rate"


def counts(M, units):
    """M: {(sa, sb): {(u, k): (v, k)}}; units: {s: set of (u, k)} -> dict of counts."""
    n = sum(len(m) for m in M.values())
    parent = {}
    def find(a):
        while parent.setdefault(a, a) != a:
            a = parent[a]
        return a
    for (sa, sb), m in M.items():
        for u, v in m.items():
            parent[find((sa, u))] = find((sb, v))
    comp = {}
    for node in list(parent):
        comp.setdefault(find(node), []).append(node)
    ge2 = [c for c in comp.values() if len({s for s, _ in c}) >= 2]
    merged = sum(1 for c in ge2 if len({s for s, _ in c}) < len(c))
    ch, closed = 0, 0
    for u in units[SESS[0]]:
        v = M[(0, 1)].get(u); w = M[(1, 3)].get(v) if v else None; z = M[(3, 4)].get(w) if w else None
        if z is None:
            continue
        ch += 1
        ok = all(M[p].get(a) in (None, b) for p, a, b in (((0, 3), u, w), ((0, 4), u, z), ((1, 4), v, z)))
        closed += ok
    return dict(matches=n, units_ge2=len(ge2), merged_components=merged, chain4=ch, chain4_closed=closed)


def main():
    os.makedirs(OUT, exist_ok=True)
    S = pd.read_csv("runs/f32_sweep/summary.csv")
    S["eff"] = S.apply(lambda r: "+".join(g for g in G if sum(r[f"w_{c}"] for c in G[g]) >= 0.01), axis=1)
    S["tr_total"] = S.tr_n_near + S.tr_n_stretch
    top = S.sort_values(["tr_total", "tr_closed"], ascending=False).drop_duplicates("eff").head(10)
    arms = list(top.arm) + ([CUR] if CUR not in set(top.arm) else [])
    TB, FE, scale, X, y = F32.setup(); iy = FE.index("depth")
    rows = []
    for arm in arms:
        cols = [FE.index(f) for g in arm.split("+") for f in G[g]]
        w_, b = fit_nonneg(X[:, cols], y); w = np.zeros(len(FE)); w[cols] = w_
        score = lambda D, w=w, b=b: b - zfeat(D, scale).reshape(-1, len(FE)).dot(w).reshape(D.shape[:2])  # noqa: E731
        SELF = self_scores(TB, score); dw = F32.null_delta_within(TB, score, TRAIN)
        for grp, shanks in (("train", TRAIN), ("test", TEST)):
            M = {}
            for (sa, sb), bl in pair_blocks(TB, score, SELF, shanks).items():
                d = min(F32.null_delta_masked(bl, score, iy), dw); d = None if np.isinf(d) else d
                ia, ib = SESS.index(sa), SESS.index(sb); mt = {}
                for (k, mA, mB, D, _, s_a, s_b) in bl:
                    bb, ok = decide(score(D), s_a, s_b, d, 1.0, True)
                    for i in np.flatnonzero(ok):
                        mt[(int(TB[ia]["unit"][mA[i]]), k)] = (int(TB[ib]["unit"][mB[bb[i]]]), k)
                M[(sa, sb)] = mt
            units = {s: {(int(u), int(k)) for u, k in zip(TB[i]["unit"], TB[i]["shank"]) if k in shanks} for i, s in enumerate(SESS)}
            rows.append(dict(arm=arm, eff=S.set_index("arm").eff.get(arm), shanks=grp, **counts(M, units)))
        print(arm, rows[-2], rows[-1], flush=True)
    # trackers on the test shanks, good units only (same units as ours)
    um = pd.read_csv(MAPPING); s_um = um.session_id0.to_numpy()
    key = lambda i: (int(um.kilosort_cluster_id[i]), int(um.shank[i]))  # noqa: E731
    good = {s: {(int(u), int(k)) for u, k in zip(TB[i]["unit"], TB[i]["shank"]) if k in TEST} for i, s in enumerate(SESS)}
    for name, g in (("pyDANT", np.load(os.path.join(DANT_V, "IdxCluster.npy")).ravel().astype(int)),
                    ("UnitMatch", np.asarray(np.load(UM)["intermediate"]).astype(int))):
        M = {}
        for sa, sb in itertools.combinations(SESS, 2):
            m = {}
            for i, j in pairs(g, s_um, sa, sb):
                u, v = key(i), key(j)
                if u in good[sa] and v in good[sb]:
                    m[u] = v                                   # UnitMatch can link one unit to several: last kept
            M[(sa, sb)] = m
        rows.append(dict(arm=name, eff=name, shanks="test", **counts(M, good)))
        print(name, rows[-1], flush=True)
    R = pd.DataFrame(rows); R.to_csv(f"{OUT}/counts.csv", index=False)
    pd.set_option("display.width", 250)
    print(R.pivot_table(index=["eff"], columns="shanks", values=["matches", "units_ge2", "chain4", "chain4_closed"], sort=False).to_string())


if __name__ == "__main__":
    main()
