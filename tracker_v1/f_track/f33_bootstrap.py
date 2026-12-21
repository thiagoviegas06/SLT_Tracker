"""F3.3: paired bootstrap of the F3.2 candidate clue sets against the F2.4 set.

Arms (each refit and operated exactly as f32_sweep: good pool, delta* = min(cross-day masked null, within-day
own-half-removed null), mutual + margin 1):
  F2.4      shape + raw + width + depth + x + amp + rate
  F2.4+lag  F2.4 + lag
  sel       raw + depth + x + rate + delay + lag      (F3.2 selection rule, rank 1)
  sel+amp   raw + depth + x + amp + rate + lag        (rank 13)
  evalbest  raw + depth + x + amp + lag               (best test stretch AUC in F3.2; evaluation pick, rank 53)
Per-unit records, then B resamples of units with replacement inside each block, the SAME resampled units for every arm:
  test cross-day (block = session pair x shank, unit = A unit): matches, tracker-backed matches (pyDANT or UnitMatch
    link), consensus recall (E2 pair accepted with the right partner), consensus AUC (partner vs best wrong, per pair)
  test within day (block = session x shank, unit): every-partner-removed false match, own half found
  train cross-day closure (block = session triple x shank, unit = chain start): closed / conflict triangles
Shank-to-shank variance is not captured (two test shanks). Trackers / consensus are evaluation only.
Usage: python code/f33_bootstrap.py [--B 2000] [--set top5]  -> runs/f33_bootstrap/ (or runs/f33_bootstrap_top5/)
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, "code")
import f32_sweep as F32  # noqa: E402
from f21_proxy import TEST, TRAIN, half, raw_dist, zfeat  # noqa: E402
from f24_selfrange import decide  # noqa: E402
from f212_selftrain import fit_nonneg, pair_blocks, self_scores  # noqa: E402
from e2_crossday_pairs import DANT_V, MAPPING, UM, pairs  # noqa: E402

OUT = "runs/f33_bootstrap"
SESS = F32.SESS
NEAR = {(0, 1), (3, 4)}
ARMS = {"F2.4": "shape+raw+width+depth+x+amp+rate", "F2.4+lag": "shape+raw+width+depth+x+amp+rate+lag",
        "sel": "raw+depth+x+rate+delay+lag", "sel+amp": "raw+depth+x+amp+rate+lag", "evalbest": "raw+depth+x+amp+lag"}
COMPARE = [("sel", "F2.4"), ("sel+amp", "F2.4"), ("F2.4+lag", "F2.4"), ("evalbest", "F2.4"), ("sel", "sel+amp")]


def links():
    um = pd.read_csv(MAPPING); s_um = um.session_id0.to_numpy()
    g_d = np.load(os.path.join(DANT_V, "IdxCluster.npy")).ravel().astype(int)
    g_u = np.asarray(np.load(UM)["intermediate"]).astype(int)
    key = lambda i: (int(um.kilosort_cluster_id[i]), int(um.shank[i]))  # noqa: E731
    L = {}
    for sa, sb in itertools.combinations(SESS, 2):
        L[(sa, sb)] = {(key(i), key(j)) for g in (g_d, g_u) for i, j in pairs(g, s_um, sa, sb)}
    return L


def records(TB, FE, scale, X, y, arm, L, E2):
    """per-unit records for one arm."""
    iy = FE.index("depth")
    cols = [FE.index(f) for g in arm.split("+") for f in F32.GROUPS[g]]
    w_, b = fit_nonneg(X[:, cols], y)
    w = np.zeros(len(FE)); w[cols] = w_
    score = lambda D: b - zfeat(D, scale).reshape(-1, len(FE)).dot(w).reshape(D.shape[:2])  # noqa: E731
    SELF = self_scores(TB, score)
    dw = F32.null_delta_within(TB, score, TRAIN)
    R = {"cross": {}, "wd": {}, "tri": {}}
    # ---- test cross-day
    for (sa, sb), bl in pair_blocks(TB, score, SELF, TEST).items():
        d = min(F32.null_delta_masked(bl, score, iy), dw); d = None if np.isinf(d) else d
        ia, ib = SESS.index(sa), SESS.index(sb)
        e = E2[(E2.sess_a == sa) & (E2.sess_b == sb)]
        for (k, mA, mB, D, _, s_a, s_b) in bl:
            S = score(D)
            bb, ok = decide(S, s_a, s_b, d, 1.0, True)
            uA, uB = TB[ia]["unit"][mA].astype(int), TB[ib]["unit"][mB].astype(int)
            backed = np.array([((int(uA[i]), k), (int(uB[bb[i]]), k)) in L[(sa, sb)] for i in range(len(mA))])
            n = len(mA); cons = np.zeros(n, bool); hit = np.zeros(n, bool); tp = np.full(n, np.nan); fp = np.full(n, np.nan)
            ua = {int(u): i for i, u in enumerate(uA)}; ub = {int(u): j for j, u in enumerate(uB)}
            for u, v in zip(e.unit_a[e.shank == k], e.unit_b[e.shank == k]):
                if int(u) in ua and int(v) in ub:
                    i, j = ua[int(u)], ub[int(v)]
                    cons[i] = True; hit[i] = ok[i] and bb[i] == j
                    tp[i] = S[i, j]; fp[i] = np.delete(S[i], j).max()
            R["cross"][(sa, sb, k)] = dict(match=ok, backed=ok & backed, cons=cons, hit=hit, tp=tp, fp=fp)
    # ---- test within day at dw
    for si, T in enumerate(TB):
        for k in TEST:
            m = np.flatnonzero(T["shank"] == k)
            S = score(raw_dist(half(T, 0, m), half(T, 1, m))); s = np.diag(S).copy()
            bb, ok = decide(S, s, s, dw, 1.0, True)
            Sn = S.copy(); np.fill_diagonal(Sn, -np.inf)
            R["wd"][(SESS[si], k)] = dict(hit=ok & (bb == np.arange(len(S))), false=decide(Sn, s, s, dw, 1.0, True)[1])
    # ---- train closure, per chain start unit (same classes as f25 / f32)
    M = {}
    for (sa, sb), bl in pair_blocks(TB, score, SELF, TRAIN).items():
        d = min(F32.null_delta_masked(bl, score, iy), dw); d = None if np.isinf(d) else d
        ia, ib = SESS.index(sa), SESS.index(sb)
        mt = {}
        for (k, mA, mB, D, _, s_a, s_b) in bl:
            bb, ok = decide(score(D), s_a, s_b, d, 1.0, True)
            for i in np.flatnonzero(ok):
                mt[(int(TB[ia]["unit"][mA[i]]), k)] = (int(TB[ib]["unit"][mB[bb[i]]]), k)
        M[(sa, sb)] = mt
    for a, b_, c in itertools.combinations(SESS, 3):
        inv = {w2: u for u, w2 in M[(a, c)].items()}
        ia = SESS.index(a)
        for k in TRAIN:
            units = TB[ia]["unit"][TB[ia]["shank"] == k].astype(int)
            closed = np.zeros(len(units), bool); conflict = np.zeros(len(units), bool)
            for i, u0 in enumerate(units):
                u = (int(u0), k)
                if u in M[(a, b_)] and M[(a, b_)][u] in M[(b_, c)]:
                    w2 = M[(b_, c)][M[(a, b_)][u]]
                    closed[i] = M[(a, c)].get(u) == w2
                    conflict[i] = (not closed[i]) and (u in M[(a, c)] or w2 in inv)
            R["tri"][(a, b_, c, k)] = dict(closed=closed, conflict=conflict)
    return R, dict(delta_within=dw, w=dict(zip(FE, w)), b=b)


def stats(R, idx):
    """metrics for one arm given resampled row indices per block (idx[...] = array of row indices)."""
    out = {}
    for lab, sel in (("near", lambda p: p[:2] in NEAR), ("stretch", lambda p: p[:2] not in NEAR)):
        bl = [p for p in R["cross"] if sel(p)]
        cat = lambda f: np.concatenate([R["cross"][p][f][idx["cross"][p]] for p in bl])  # noqa: E731
        m, bk, c, h = cat("match"), cat("backed"), cat("cons"), cat("hit")
        out[f"matches_{lab}"] = m.sum(); out[f"backed_{lab}"] = bk.sum() / max(m.sum(), 1)
        out[f"recall_{lab}"] = h[c].mean() if c.any() else np.nan
        aucs = []
        for pr in {p[:2] for p in bl}:
            tp = np.concatenate([R["cross"][p]["tp"][idx["cross"][p]] for p in bl if p[:2] == pr])
            fp = np.concatenate([R["cross"][p]["fp"][idx["cross"][p]] for p in bl if p[:2] == pr])
            ok = ~np.isnan(tp); tp, fp = tp[ok], fp[ok]
            if len(tp):
                aucs.append((tp[:, None] > fp[None]).mean() + 0.5 * (tp[:, None] == fp[None]).mean())
        out[f"auc_{lab}"] = np.mean(aucs)
    f = np.concatenate([R["wd"][p]["false"][idx["wd"][p]] for p in R["wd"]])
    h = np.concatenate([R["wd"][p]["hit"][idx["wd"][p]] for p in R["wd"]])
    out["wd_false"], out["wd_hit"] = f.mean(), h.mean()
    cl = np.concatenate([R["tri"][p]["closed"][idx["tri"][p]] for p in R["tri"]])
    cf = np.concatenate([R["tri"][p]["conflict"][idx["tri"][p]] for p in R["tri"]])
    out["tr_closed"] = cl.sum(); out["tr_closed_frac"] = cl.sum() / max(cl.sum() + cf.sum(), 1)
    return out


# --set top5: the five best distinct clue sets by total train-shank matches (F3.4 ranking; F3.2 summary) (sets that differ only by a clue whose fitted weight is
# < 0.01 are merged; the best-ranked one is kept) against the current matcher
TOP5 = {"F2.4": "shape+raw+width+depth+x+amp+rate", "top1": "raw+depth+x+rate+delay+lag",
        "top2": "shape+raw+width+depth+x+rate+lag", "top3": "shape+raw+depth+x+rate+delay+lag",
        "top4": "shape+depth+x+rate+delay+lag", "top5": "shape+raw+depth+x+rate+delay"}


def main():
    global OUT, ARMS, COMPARE
    ap = argparse.ArgumentParser(); ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--set", default="candidates", choices=["candidates", "top5"]); a = ap.parse_args()
    if a.set == "top5":
        OUT, ARMS = OUT + "_top5", TOP5
        COMPARE = [(f"top{k}", "F2.4") for k in range(1, 6)]
    os.makedirs(OUT, exist_ok=True); t0 = time.time()
    TB, FE, scale, X, y = F32.setup()
    L = links(); E2 = pd.read_csv("runs/e2_crossday/pairs.csv")
    RR, info = {}, {}
    for name, arm in ARMS.items():
        RR[name], info[name] = records(TB, FE, scale, X, y, arm, L, E2)
        print(f"{name}: records ({time.time() - t0:.0f}s)", flush=True)
    R0 = next(iter(RR.values()))
    full = {kind: {p: np.arange(len(next(iter(v.values())))) for p, v in R0[kind].items()} for kind in R0}
    point = pd.DataFrame({n: stats(R, full) for n, R in RR.items()}).T
    rng = np.random.default_rng(0)
    boots = {n: [] for n in RR}
    for _ in range(a.B):
        idx = {kind: {p: rng.integers(0, len(ix), len(ix)) for p, ix in full[kind].items()} for kind in full}
        for n, R in RR.items():
            boots[n].append(stats(R, idx))
    BT = {n: pd.DataFrame(v) for n, v in boots.items()}
    rows = []
    for x, ref in COMPARE:
        for met in point.columns:
            dlt = (BT[x][met] - BT[ref][met]).to_numpy(float)
            rows.append(dict(compare=f"{x} - {ref}", metric=met, diff=point.loc[x, met] - point.loc[ref, met],
                             lo=np.nanpercentile(dlt, 2.5), hi=np.nanpercentile(dlt, 97.5), p_gt0=np.nanmean(dlt > 0)))
    C = pd.DataFrame(rows)
    ci = {n: {met: (np.nanpercentile(BT[n][met], 2.5), np.nanpercentile(BT[n][met], 97.5)) for met in point.columns} for n in RR}
    point.to_csv(f"{OUT}/point.csv"); C.to_csv(f"{OUT}/paired_diffs.csv", index=False)
    pd.concat({n: b for n, b in BT.items()}).to_csv(f"{OUT}/boot.csv.gz")
    json.dump(dict(arms=ARMS, B=a.B, info={n: dict(delta_within=v["delta_within"], b=v["b"],
                                                   w={k: round(x, 4) for k, x in v["w"].items() if x > 0}) for n, v in info.items()},
                   seconds=time.time() - t0), open(f"{OUT}/config.json", "w"), indent=1)
    pd.set_option("display.width", 250)
    print("\npoint estimates:\n" + point.round(3).to_string())
    print("\n95% CI per arm:\n" + pd.DataFrame({n: {m: f"[{lo:.3f}, {hi:.3f}]" for m, (lo, hi) in v.items()} for n, v in ci.items()}).T.to_string())
    print("\npaired differences (95% CI, share of resamples > 0):\n" + C.round(3).to_string(index=False))
    print(f"done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
