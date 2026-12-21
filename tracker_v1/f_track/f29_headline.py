"""F2.9: headline of the proxy matcher on Kilosort-good units, with the DREDge default correction (F2.8).

Matcher frozen as F2.4 (non-negative halves model, own10u positions) with the default cross-day correction:
DREDge nonrigid depth offsets (runs/f28_dredge_tune/DEFAULT.json), other scalar offsets re-estimated with depth fixed
(f27_dredge.refine). All 6 pairs of sessions 0/1/3/4, test shanks 0 and 3, rules mutual + m1 (+ own range delta 3 / 2).
MUA units stay in the candidate pool; their matches are counted separately.
Evaluation only (no tracker output enters the matcher):
  per good A unit   matched to a good unit / matched to an MUA unit / not matched
  good-good matches split by tracker support (pyDANT and UnitMatch links taken separately; consensus = E2 pairs)
  coverage of each tracker's good-good links on these shanks (|ours & tracker| / |tracker|), and the trackers'
  agreement with each other for context
  consensus recall and false-match rate with the partner removed (from f25_triangles)
Usage: python code/f29_headline.py -> runs/f29_headline/
"""
from __future__ import annotations

import itertools
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, "code")
from f21_proxy import FEATS, TEST, half, raw_dist  # noqa: E402
from f24_selfrange import decide  # noqa: E402
from f26_motion import apply  # noqa: E402
from e2_crossday_pairs import DANT_V, MAPPING, UM, pairs  # noqa: E402
import f25_triangles as F25  # noqa: E402
import f27_dredge as F27  # noqa: E402

OUT = "runs/f29_headline"


def main(out=None):
    global OUT
    OUT = out or OUT
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    DEF = json.load(open("runs/f28_dredge_tune/DEFAULT.json"))
    F27.OUT = DEF["dir"]
    TB, score = F25.load_tables()
    SESS = F25.SESS
    SD = {k: F27.session_disp(k, "nonrigid") for k in TEST}
    SELF = []
    for T in TB:
        v = np.full(len(T["unit"]), np.nan)
        for k in sorted(set(T["shank"])):
            m = np.flatnonzero(T["shank"] == k)
            v[m] = np.diag(score(raw_dist(half(T, 0, m), half(T, 1, m))))
        SELF.append(v)
    um = pd.read_csv(MAPPING); s_um = um.session_id0.to_numpy()
    g_d = np.load(os.path.join(DANT_V, "IdxCluster.npy")).ravel().astype(int)
    g_u = np.asarray(np.load(UM)["intermediate"]).astype(int)
    key = lambda i: (int(um.kilosort_cluster_id[i]), int(um.shank[i]))  # noqa: E731
    E2 = pd.read_csv("runs/e2_crossday/pairs.csv")

    # the matcher's offsets per edge (same as f27 dredge_nonrigid), kept for f25 scoring and for the headline
    OFF = {}
    rows, cats = [], []
    for ia, ib in itertools.combinations(range(len(SESS)), 2):
        sa, sb = SESS[ia], SESS[ib]
        TA, TBb = TB[ia], TB[ib]
        PA, PB = half(TA, 1), half(TBb, 0)
        PD = {p for p in ((key(i), key(j)) for i, j in pairs(g_d, s_um, sa, sb)) if p[0][1] in TEST}
        PU = {p for p in ((key(i), key(j)) for i, j in pairs(g_u, s_um, sa, sb)) if p[0][1] in TEST}
        e = E2[(E2.sess_a == sa) & (E2.sess_b == sb) & E2.shank.isin(TEST)]
        CONS = {((int(a), int(k)), (int(b), int(k))) for a, b, k in zip(e.unit_a, e.unit_b, e.shank)}
        blocks = []
        for k in TEST:
            mA, mB = np.flatnonzero(TA["shank"] == k), np.flatnonzero(TBb["shank"] == k)
            dB = SD[k][sb](PB["depth"][mB]) - SD[k][sa](PB["depth"][mB])
            off = F27.refine(PA, PB, mA, mB, score, dB)[0]
            OFF[(sa, sb, k)] = off
            S = score(raw_dist({f: PA[f][mA] for f in FEATS}, apply(PA, PB, mA, mB, off)))
            blocks.append((k, mA, mB, S))
        for rname, (delta, margin, mutual) in F25.RULES.items():
            delta = delta(sa, sb) if callable(delta) else delta              # per-pair delta (F2.10)
            M = {}
            for k, mA, mB, S in blocks:
                b, ok = decide(S, SELF[ia][mA], SELF[ib][mB], delta, margin, mutual)
                for i in np.flatnonzero(ok):
                    M[(int(TA["unit"][mA[i]]), k)] = ((int(TBb["unit"][mB[b[i]]]), k), TA["quality"][mA[i]],
                                                      TBb["quality"][mB[b[i]]])
            gA = [(int(u), int(k)) for u, k, q in zip(TA["unit"], TA["shank"], TA["quality"]) if k in TEST and q == "good"]
            gB = [(int(u), int(k)) for u, k, q in zip(TBb["unit"], TBb["shank"], TBb["quality"]) if k in TEST and q == "good"]
            gg = {(u, v) for u, (v, qa, qb) in M.items() if qa == "good" and qb == "good"}
            cons_a = {p[0] for p in CONS}; cons_b = {p[1] for p in CONS}
            for u, v in gg:
                cats.append(dict(pair=f"{sa}->{sb}", rule=rname,
                                 cat=("consensus" if (u, v) in CONS else
                                      "conflicts consensus" if (u in cons_a or v in cons_b) else
                                      "both trackers (not consensus)" if ((u, v) in PD and (u, v) in PU) else
                                      "pyDANT only" if (u, v) in PD else "UnitMatch only" if (u, v) in PU else
                                      "neither tracker")))
            rows.append(dict(
                pair=f"{sa}->{sb}", dates=f"{F25.DATES[sa]}->{F25.DATES[sb]}", rule=rname,
                good_A=len(gA), good_B=len(gB),
                good_A_to_good=sum(1 for u in gA if u in M and M[u][2] == "good"),
                good_A_to_mua=sum(1 for u in gA if u in M and M[u][2] != "good"),
                good_A_unmatched=sum(1 for u in gA if u not in M),
                n_good_good=len(gg), gg_pydant=len(gg & PD), gg_unitmatch=len(gg & PU), gg_either=len(gg & (PD | PU)),
                gg_neither=len(gg - (PD | PU)),
                pydant_links=len(PD), unitmatch_links=len(PU), trackers_agree=len(PD & PU),
                cover_pydant=len(gg & PD) / max(len(PD), 1), cover_unitmatch=len(gg & PU) / max(len(PU), 1),
                cover_consensus=len(gg & CONS) / max(len(CONS), 1), n_consensus=len(CONS),
                pydant_in_unitmatch=len(PD & PU) / max(len(PD), 1), unitmatch_in_pydant=len(PD & PU) / max(len(PU), 1),
                n_matches_all=len(M), n_mua_matches=sum(1 for _, qa, qb in M.values() if qa != "good" or qb != "good"),
                n_mua_mua=sum(1 for _, qa, qb in M.values() if qa != "good" and qb != "good")))
    H = pd.DataFrame(rows); H.to_csv(f"{OUT}/headline.csv", index=False)
    C = pd.DataFrame(cats).groupby(["pair", "rule", "cat"]).size().unstack(fill_value=0)
    C.to_csv(f"{OUT}/good_good_categories.csv")

    # consensus recall / false-match with partner removed, via f25 with the same offsets
    corr = lambda sa, sb, k, PA, PB, mA, mB: (apply(PA, PB, mA, mB, OFF[(sa, sb, k)]),  # noqa: E731
                                              {f: float(np.median(o)) for f, o in OFF[(sa, sb, k)].items()}, -1)
    with open(f"{OUT}/f25.log", "w") as fh:
        import contextlib
        with contextlib.redirect_stdout(fh):
            PR, TR, _ = F25.main(corr, out=f"{OUT}/f25", fig=f"reports/figures/{os.path.basename(OUT)}")
    H = H.merge(PR[["pair", "rule", "top1", "recall", "false_match_partner_gone"]], on=["pair", "rule"])
    H.to_csv(f"{OUT}/headline.csv", index=False)
    json.dump(dict(default=DEF, rules={k: [x if not callable(x) else "per pair" for x in v] for k, v in F25.RULES.items()},
                   seconds=time.time() - t0),
              open(f"{OUT}/config.json", "w"), indent=1)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    cols1 = ["pair", "rule", "good_A", "good_A_to_good", "good_A_to_mua", "good_A_unmatched", "n_good_good", "gg_either",
             "gg_pydant", "gg_unitmatch", "gg_neither"]
    cols2 = ["pair", "rule", "pydant_links", "unitmatch_links", "trackers_agree", "cover_pydant", "cover_unitmatch",
             "n_consensus", "cover_consensus", "recall", "false_match_partner_gone", "pydant_in_unitmatch",
             "unitmatch_in_pydant", "n_matches_all", "n_mua_matches", "n_mua_mua"]
    print(H[cols1].round(3).to_string(index=False)); print(); print(H[cols2].round(3).to_string(index=False))
    print("\ngood-good categories:\n" + C.to_string())
    print(f"done ({time.time() - t0:.0f}s)")
    return H, C, TR


if __name__ == "__main__":
    main()
