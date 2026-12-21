"""F3.2: exhaustive clue-subset sweep for the proxy matcher (learn the equation for every combination of clues).

Clue groups (10 -> 1023 non-empty subsets): shape (l1sc), raw (raw shape), width, depth, x, amp (lamp), rate (lrate),
delay (dly_r, dly_y), lag (lag_dom, lag_spr), decay (dec_lam, dec_z). For every subset the non-negative halves model is
refit exactly as f31_timing.stage_eval (within-day halves, train shanks 1-2, sessions 0/1/3, every other unit as a
negative, Kilosort-good pool because the SLT clues exist only for good units, noise scales from the full feature set).

No-partner control, made depth-independent (F3.1 found the circular depth shift alone cannot remove the partner when
the score has no depth term): the null = day-B depths shifted circularly 150-350 um (as F2.11) AND every pair whose
true corrected |depth difference| < MASK_UM excluded. With a depth term the excluded pairs are already far apart
after the shift, so delta* is the F2.11 value; without one the exclusion removes the partner. delta* = largest delta
with null acceptance <= 5%, on a grid extended to 60 (F2.11's stops at 12, which binds
for the good-only pool: every F3.1 good-pool delta* was 12.0).

Per arm, label-free (train shanks 1-2; Kilosort halves identity + the null only) - used to SELECT the combination:
  tr_wd_hit / tr_wd_false   within day, all four sessions, at the median train delta*: own half found / any match
                            accepted with every partner removed
  tr_n_near / tr_n_stretch  cross-day matches accepted at mutual + m1 + delta*(null <= 5%)  (near = 0->1, 3->4)
  tr_closed / tr_conflict   triangles over the four sessions: a->b->c agrees / disagrees with a->c
Per arm, test shanks 0/3 (trackers and consensus evaluation only), as f31_timing: within-day hit / false, headline at
null <= 5% (good-good matches, tracker-backed share, consensus recall), consensus partner vs best wrong AUC.

Selection rule (fixed before the sweep): every arm sits at the same false-match level (both controls <= 5%), so
maximize tr_closed (train-shank cross-day matches that close in a triangle); ties -> fewer clues.
Usage:
  python code/f32_sweep.py --chunk i --nchunks n     (Slurm array; writes runs/f32_sweep/chunks/chunk_i.csv)
  python code/f32_sweep.py --collect                 (merge + rank -> runs/f32_sweep/summary.csv, ranking printout)
  python code/f32_sweep.py --arms shape+depth+x+amp+rate+raw+width   (local check of named arms)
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

sys.path.insert(0, "code")
import f21_proxy as F21  # noqa: E402
import f25_triangles as F25  # noqa: E402
import f27_dredge as F27  # noqa: E402
import f29_headline as F29  # noqa: E402
import f31_timing as F31  # noqa: E402
from f21_proxy import TEST, TRAIN, half, raw_dist, zfeat  # noqa: E402
from f24_selfrange import decide  # noqa: E402
from f211_nulldelta import pick  # noqa: E402
from f212_selftrain import TARGET, fit_nonneg, pair_blocks, self_scores  # noqa: E402

OUT = "runs/f32_sweep"
SESS = [0, 1, 3, 4]
NEAR = {"0->1", "3->4"}
MASK_UM = 50.0
GROUPS = {"shape": ["l1sc"], "raw": ["raw"], "width": ["width"], "depth": ["depth"], "x": ["x"], "amp": ["lamp"],
          "rate": ["lrate"], "delay": ["dly_r", "dly_y"], "lag": ["lag_dom", "lag_spr"], "decay": ["dec_lam", "dec_z"]}
ORDER = list(GROUPS)


def all_arms():
    return ["+".join(c) for r in range(1, len(ORDER) + 1) for c in itertools.combinations(ORDER, r)]


def setup():
    F27.OUT = json.load(open("runs/f28_dredge_tune/DEFAULT.json"))["dir"]
    TB, _ = F25.load_tables()
    F31.add_clues(TB, {"delay", "lag", "decay"})
    TB = F31.good_only(TB)
    FE = F21.FEATS
    pos, negs = [], []
    for T in TB[:3]:
        for k in TRAIN:
            m = np.flatnonzero(T["shank"] == k)
            D = raw_dist(half(T, 0, m), half(T, 1, m)); ii = np.eye(len(m), dtype=bool)
            pos.append(D[ii]); negs.append(D[~ii])
    Pd, Nd = np.concatenate(pos), np.concatenate(negs)
    scale = {f: (float(np.median(Pd[:, j])) if f in ("raw", "l1sc") else
                 float(1.4826 * np.median(np.abs(Pd[:, j] - np.median(Pd[:, j])))) + 1e-6) for j, f in enumerate(FE)}
    X = np.r_[zfeat(Pd, scale), zfeat(Nd, scale)]; y = np.r_[np.ones(len(Pd)), np.zeros(len(Nd))]
    return TB, FE, scale, X, y


DELTAS_SWEEP = np.r_[np.arange(-3.0, 60.01, 0.25), np.inf]    # F2.11's grid stops at 12, which binds in the good pool


def _need(S, sa, sb):
    """per row: smallest delta at which decide(S, sa, sb, delta, margin 1, mutual) accepts it (inf = never)."""
    best = S.argmax(1); v = S[np.arange(len(S)), best]
    srt = np.sort(S, 1); second = srt[:, -2] if S.shape[1] > 1 else np.full(len(S), -np.inf)
    ok = ((v - second) >= 1.0) & (S[:, best].argmax(0) == np.arange(len(S))) & np.isfinite(v)
    return np.where(ok, np.minimum(sa, sb[best]) - v, np.inf)


def _pick(need):
    rate = np.array([(need <= dl).mean() if np.isfinite(dl) else np.isfinite(need).mean() for dl in DELTAS_SWEEP])
    return pick(DELTAS_SWEEP, rate, TARGET)


def null_delta_masked(blocks, score, iy):
    """cross-day control: circular depth shift with true near pairs (|corrected dy| < MASK_UM) excluded."""
    need = []
    for (_, _, _, D, Dns, sa, sb) in blocks:
        near = np.abs(D[..., iy]) < MASK_UM
        for Dn in Dns:
            S = score(Dn); S[near] = -np.inf
            need.append(_need(S, sa, sb))
    return _pick(np.concatenate(need))


def null_delta_within(TB, score, shanks):
    """within-day control: early x late halves with every unit's own half removed (Kilosort identity, no depth)."""
    need = []
    for T in TB:
        for k in shanks:
            m = np.flatnonzero(T["shank"] == k)
            S = score(raw_dist(half(T, 0, m), half(T, 1, m))); s = np.diag(S).copy(); np.fill_diagonal(S, -np.inf)
            need.append(_need(S, s, s))
    return _pick(np.concatenate(need))


def within_day(TB, score, shanks, sessions, delta):
    hit, fal = [], []
    for si in sessions:
        T = TB[si]
        for k in shanks:
            m = np.flatnonzero(T["shank"] == k)
            S = score(raw_dist(half(T, 0, m), half(T, 1, m))); s = np.diag(S).copy()
            bb, ok = decide(S, s, s, delta, 1.0, True); hit += list(ok & (bb == np.arange(len(S))))
            Sn = S.copy(); np.fill_diagonal(Sn, -np.inf); fal += list(decide(Sn, s, s, delta, 1.0, True)[1])
    return float(np.mean(hit)), float(np.mean(fal))


def train_crossday(TB, score, SELF, iy, dw):
    """label-free cross-day numbers on the train shanks: matches at null <= 5% and triangle closure."""
    trb = pair_blocks(TB, score, SELF, TRAIN)
    M, dst = {}, {}
    for (sa, sb), bl in trb.items():
        d = min(null_delta_masked(bl, score, iy), dw); dst[(sa, sb)] = d
        ia, ib = SESS.index(sa), SESS.index(sb)
        mt = {}
        for (k, mA, mB, D, _, a_, b_) in bl:
            bb, ok = decide(score(D), a_, b_, None if np.isinf(d) else d, 1.0, True)
            for i in np.flatnonzero(ok):
                mt[(int(TB[ia]["unit"][mA[i]]), k)] = (int(TB[ib]["unit"][mB[bb[i]]]), k)
        M[(sa, sb)] = mt
    closed = conflict = 0
    for a, b, c in itertools.combinations(SESS, 3):                     # same classes as f25_triangles
        inv = {w: u for u, w in M[(a, c)].items()}
        for u, v in M[(a, b)].items():
            if v in M[(b, c)]:
                w = M[(b, c)][v]
                if M[(a, c)].get(u) == w:
                    closed += 1
                elif u in M[(a, c)] or w in inv:
                    conflict += 1
    n = {p: len(m) for p, m in M.items()}
    return dict(tr_n_near=sum(v for p, v in n.items() if f"{p[0]}->{p[1]}" in NEAR),
                tr_n_stretch=sum(v for p, v in n.items() if f"{p[0]}->{p[1]}" not in NEAR),
                tr_closed=closed, tr_conflict=conflict,
                tr_closed_frac=closed / max(closed + conflict, 1),
                tr_delta_med=float(np.median(list(dst.values()))))


def run_arms(arms, tag):
    t0 = time.time()
    TB, FE, scale, X, y = setup()
    iy = FE.index("depth")
    E2 = pd.read_csv("runs/e2_crossday/pairs.csv")
    tmp = f"{OUT}/tmp_{tag}"
    rows, heads = [], []
    for name in arms:
        cols = [FE.index(f) for g in name.split("+") for f in GROUPS[g]]
        w_, b = fit_nonneg(X[:, cols], y)
        w = np.zeros(len(FE)); w[cols] = w_
        score = lambda D, w=w, b=b: b - zfeat(D, scale).reshape(-1, len(FE)).dot(w).reshape(D.shape[:2])  # noqa: E731
        SELF = self_scores(TB, score)
        r = dict(arm=name, n_groups=len(name.split("+")), intercept=b, **{f"w_{f}": w[j] for j, f in enumerate(FE)})
        # ---- label-free, train shanks (selection)
        dw = null_delta_within(TB, score, TRAIN); r["delta_within"] = dw
        r.update(train_crossday(TB, score, SELF, iy, dw))
        r["tr_wd_hit"], r["tr_wd_false"] = within_day(TB, score, TRAIN, range(len(TB)), dw)
        # ---- test shanks (evaluation only)
        tb = pair_blocks(TB, score, SELF, TEST)
        dx = {p: null_delta_masked(bl, score, iy) for p, bl in tb.items()}
        dstar = {p: min(d, dw) for p, d in dx.items()}
        r["te_delta_cross_med"] = float(np.median(list(dx.values())))
        F25.load_tables = lambda TB=TB, score=score: (TB, score)
        F25.RULES = {"mutual + m1": (None, 1.0, True),                  # F25's figure needs >= 2 rules
                     "null ≤5%": (lambda sa, sb, d=dstar: (None if np.isinf(d[(sa, sb)]) else d[(sa, sb)]), 1.0, True)}
        try:
            with open(os.devnull, "w") as fh, contextlib.redirect_stdout(fh):
                H, _, TR = F29.main(out=tmp)
            H = H[H.rule == "null ≤5%"].assign(arm=name, delta=[dstar[tuple(map(int, p.split("->")))] for p in H.pair[H.rule == "null ≤5%"]])
            heads.append(H); TR = TR[TR.rule == "null ≤5%"]
        except Exception as ex:                                            # degenerate arm (e.g. width alone): F29's
            r["te_error"] = f"{type(ex).__name__}: {ex}"                    # tables fail when nothing is accepted
            H = pd.DataFrame(dict(pair=[f"{a}->{b}" for a, b in dstar], good_A_to_good=0, gg_either=0, n_good_good=0,
                                  recall=0.0))
            TR = pd.DataFrame(dict(units=["all"], closed=[0.0], conflict=[0.0], n_chains=[0]))
        r["te_delta_med"] = float(np.median(list(dstar.values())))
        r["te_wd_hit"], r["te_wd_false"] = within_day(TB, score, TEST, range(len(TB)), dw)   # held-out check of dw
        for lab, q in (("near", H[H.pair.isin(NEAR)]), ("stretch", H[~H.pair.isin(NEAR)])):
            r[f"te_gg_{lab}"] = int(q.good_A_to_good.sum())
            r[f"te_backed_{lab}"] = q.gg_either.sum() / max(q.n_good_good.sum(), 1)
            r[f"te_recall_{lab}"] = q.recall.mean()
        tri = TR[TR.units == "all"].fillna(0)                            # F25 stores shares per triple
        r["te_closed_frac"] = float((tri.closed * tri.n_chains).sum() / max(((tri.closed + tri.conflict) * tri.n_chains).sum(), 1e-9))
        auc = {"near": [], "stretch": []}
        for (sa, sb), bl in tb.items():
            ia, ib = SESS.index(sa), SESS.index(sb)
            e = E2[(E2.sess_a == sa) & (E2.sess_b == sb)]
            tp, fp = [], []
            for (k, mA, mB, D, _, _, _) in bl:
                S = score(D)
                ua = {int(u): i for i, u in enumerate(TB[ia]["unit"][mA])}; ub = {int(u): i for i, u in enumerate(TB[ib]["unit"][mB])}
                for u, v in zip(e.unit_a[e.shank == k], e.unit_b[e.shank == k]):
                    if int(u) in ua and int(v) in ub:
                        i, j = ua[int(u)], ub[int(v)]
                        tp.append(S[i, j]); fp.append(np.delete(S[i], j).max())
            tp, fp = np.array(tp), np.array(fp)
            a = float((tp[:, None] > fp[None]).mean() + 0.5 * (tp[:, None] == fp[None]).mean())
            auc["near" if f"{sa}->{sb}" in NEAR else "stretch"].append(a)
        r["te_auc_near"], r["te_auc_stretch"] = np.mean(auc["near"]), np.mean(auc["stretch"])
        rows.append(r)
        print(f"{name}: tr_closed {r['tr_closed']} tr_wd_false {r['tr_wd_false']:.3f} | te gg {r['te_gg_near']}/"
              f"{r['te_gg_stretch']} auc {r['te_auc_near']:.3f}/{r['te_auc_stretch']:.3f} ({time.time() - t0:.0f}s)", flush=True)
    import shutil
    shutil.rmtree(f"reports/figures/{os.path.basename(tmp)}", ignore_errors=True)   # F25's per-call figure
    return pd.DataFrame(rows), pd.concat(heads)


def collect():
    S = pd.concat([pd.read_csv(f"{OUT}/chunks/{f}") for f in sorted(os.listdir(f"{OUT}/chunks")) if f.startswith("chunk_")
                   and f.endswith(".csv")])
    H = pd.concat([pd.read_csv(f"{OUT}/chunks/{f}") for f in sorted(os.listdir(f"{OUT}/chunks")) if f.startswith("head_")])
    missing = sorted(set(all_arms()) - set(S.arm))
    print(f"{len(S)} arms collected, {len(missing)} missing" + (f": {missing[:10]}" if missing else ""))
    S = S.sort_values(["tr_closed", "n_groups"], ascending=[False, True]).reset_index(drop=True)
    S["rank"] = np.arange(1, len(S) + 1)
    S.to_csv(f"{OUT}/summary.csv", index=False); H.to_csv(f"{OUT}/headline.csv", index=False)
    cols = ["rank", "arm", "delta_within", "tr_wd_false", "tr_n_near", "tr_n_stretch", "tr_closed", "tr_closed_frac", "te_wd_false",
            "te_gg_near", "te_gg_stretch", "te_backed_stretch", "te_auc_near", "te_auc_stretch"]
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
    print("\nselection ranking (label-free, train shanks):\n" + S[cols].head(25).round(3).to_string(index=False))
    base = "shape+raw+width+depth+x+amp+rate"
    print("\nF2.4 clue set:\n" + S[S.arm == base][cols].round(3).to_string(index=False))
    print("\nbest by test consensus AUC across the stretch (evaluation only, not a selection rule):\n"
          + S.sort_values("te_auc_stretch", ascending=False)[cols].head(10).round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk", type=int)
    ap.add_argument("--nchunks", type=int, default=1)
    ap.add_argument("--arms", default=None, help="comma list of arms (group names joined by +)")
    ap.add_argument("--collect", action="store_true")
    a = ap.parse_args()
    os.makedirs(f"{OUT}/chunks", exist_ok=True)
    if a.collect:
        collect()
    else:
        arms = a.arms.split(",") if a.arms else all_arms()[a.chunk::a.nchunks]
        tag = f"local" if a.arms else f"{a.chunk:03d}"
        S, H = run_arms(arms, tag)
        dst = f"{OUT}/local" if a.arms else f"{OUT}/chunks"
        os.makedirs(dst, exist_ok=True)
        S.to_csv(f"{dst}/chunk_{tag}.csv", index=False); H.to_csv(f"{dst}/head_{tag}.csv", index=False)
