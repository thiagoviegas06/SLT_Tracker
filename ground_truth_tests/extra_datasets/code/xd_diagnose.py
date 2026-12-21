"""Where does our tracker lose correct matches? Stage-by-stage breakdown on the extra datasets (MEArec, extra-motion).

Step 'dump': reruns xd_ours.run_rec's fit + match (same code path, same rng) for both tests and both SLT clue versions
(codebook encoder = 'cb', SLT network histogram = 'slt') and saves, per recording, everything the decision uses:
score matrix S (h1 late CV half x h2 early CV half, after refine), own within-part scores sa / sb, delta, raw clue
distances D, unit ids, weights. Check: the decision rebuilt from the dump reproduces the saved runs
(ours / ours_norange / ours_slt / ours_norange_slt) exactly.
Step 'analyze': for every h1 unit with a true partner (re-sort: answer-key pairs; relabelled: every unit), the first
rule that loses it, in the order  partner missing -> best guess wrong -> not each other's best -> margin < 1 ->
range rule; plus each rule's own rejections among correct best guesses, the false matches each rule blocks, and
(MEArec, simulated truth) whether the competitor that beats / crowds the partner is the same simulated neuron.
AL032 is left out on purpose (held-out test for any rule change).
usage: python xd_diagnose.py dump [--motion rigid|nonrigid] | analyze [--motion rigid|nonrigid]   -> diagnose/dump/<test>_<clue>/<rec>.npz, diagnose/*.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import xd_ours as XO  # noqa: E402
import xd_config as C  # noqa: E402
import xd_inputs as I  # noqa: E402
import xd_relabel as XR  # noqa: E402
import xd_gt as X  # noqa: E402
from xd_ours import (F27, F32, FEATS, SHIFTS, apply, circ, decide, fit_nonneg, half, raw_dist, unit_table,  # noqa: E402
                     zfeat)
H = XO.H
RELABEL = XO.RELABEL
OUT = C.ROOT / "diagnose"
TESTS = {"resort": False, "relabel": True}
CLUES = {"cb": False, "slt": True}
MOTION = None          # None | "rigid" | "nonrigid": DREDge depth correction (xd_motion.py) before matching


def motion_correct(Tk, rec, si, test):
    """subtract DREDge's displacement from each unit-half's depth: the mean displacement over that half's snippet
    times (the halves session_units uses: the unit's snippets in time order, first / second half), evaluated at the
    unit-half's depth. Absolute times = part start + snippet time, as in xd_motion.py."""
    import xd_motion as M
    z = np.load(M.OUT / test / f"{rec}_{MOTION}.npz")
    Dm, tb, yb = z["displacement"].reshape(len(z["t"]), -1), z["t"], z["spatial_bins_um"]
    t = X.pairs_of(rec)[si]
    sn = np.load(XO.stage_dir(t) / "snippets.npz")
    ts = t["start"] / t["fs"] + sn["spike_times30"] / 30000.0; cl = sn["cluster_id"]
    off = si * RELABEL
    for i, u in enumerate(Tk["unit"]):
        tt = np.sort(ts[cl == int(u) - off]); k = len(tt) // 2
        for h, part in ((0, tt[:k]), (1, tt[k:])):
            y = Tk[f"depth{h}"][i]
            col = np.array([np.interp(part, tb, Dm[:, j]).mean() for j in range(Dm.shape[1])])
            Tk[f"depth{h}"][i] = y - (col[0] if len(col) == 1 else np.interp(y, yb, col))


def recs(test):
    return I.recs() if test == "resort" else XR.recs()


def dump_rec(rec, rng):
    """xd_ours.run_rec up to the decision, returning its inputs instead of the decision."""
    r, T = XO.build_rec(rec)
    U = pd.read_csv(XO.units_csv(rec))
    s1, s2 = U.cluster_id[U.half == "h1"], U.cluster_id[U.half == "h2"]
    sh_ch = np.zeros(len(r.channel_locations), np.int64)
    T1 = unit_table(r, 0, {int(u): "good" for u in s1}, sh_ch, rng)
    T2 = unit_table(r, 1, {int(u) + RELABEL: "good" for u in s2}, sh_ch, rng)
    for Tk, t, off in ((T1, T[0], 0), (T2, T[1], RELABEL)):
        lr = XO.full_lrate(t, Tk["unit"], off)
        Tk["lrate0"], Tk["lrate1"] = lr[:, 0], lr[:, 1]
        if XO.SLT_HIST:
            XO.slt_hist(Tk, t, off)
    if MOTION:
        test = "relabel" if XO.RELABEL_TEST else "resort"
        T1["depth0"], T1["depth1"] = T1["depth0"].copy(), T1["depth1"].copy()
        T2["depth0"], T2["depth1"] = T2["depth0"].copy(), T2["depth1"].copy()
        motion_correct(T1, rec, 0, test); motion_correct(T2, rec, 1, test)
    m = np.flatnonzero(T1["shank"] == 0)
    D = raw_dist(half(T1, 0, m), half(T1, 1, m)); ii = np.eye(len(m), dtype=bool)
    Pd, Nd = D[ii], D[~ii]
    sc = H.scale_of(Pd)
    Xf = np.r_[zfeat(Pd, sc), zfeat(Nd, sc)]; y = np.r_[np.ones(len(Pd)), np.zeros(len(Nd))]
    w, b = fit_nonneg(Xf, y)
    score = lambda D, w=w, b=b: b - zfeat(D, sc).reshape(-1, len(FEATS)).dot(w).reshape(D.shape[:2])  # noqa: E731
    dw = F32.null_delta_within([T1], score, (0,))
    iy = FEATS.index("depth")
    PA, PB = half(T1, 1), half(T2, 0)
    mA, mB = np.flatnonzero(T1["shank"] == 0), np.flatnonzero(T2["shank"] == 0)
    off = F27.refine(PA, PB, mA, mB, score, np.zeros(len(mB)))[0]
    PAk, PBc = {f: PA[f][mA] for f in FEATS}, apply(PA, PB, mA, mB, off)
    D = raw_dist(PAk, PBc)
    Dn = [raw_dist(PAk, dict(PBc, depth=circ(PBc["depth"], d))) for d in SHIFTS]
    sa, sb = H.selfs(T1, mA, score), H.selfs(T2, mB, score)
    d = min(F32.null_delta_masked([(0, mA, mB, D, Dn, sa, sb)], score, iy), dw)
    d = np.nan if np.isinf(d) else d
    Sn = np.stack([score(x) for x in Dn])                 # depth-shifted scores (known non-matches, roughly)
    # within-part early x late scores of every unit pair (diagonals = sa / sb): for the fragment flag in xd_rules.py
    W1 = score(raw_dist(half(T1, 0, mA), half(T1, 1, mA))); W2 = score(raw_dist(half(T2, 0, mB), half(T2, 1, mB)))
    return dict(S=score(D), Sn=Sn, sa=sa, sb=sb, delta=d, D=D, W1=W1, W2=W2, dw=dw, ua=T1["unit"][mA],
                ub=T2["unit"][mB] - RELABEL, w=w, b=b, scale=np.array([sc[f] for f in FEATS]),
                off=np.array([float(off[f]) if f in off and np.ndim(off[f]) == 0 else 0.0 for f in FEATS]))


def rebuild(z, use_range):
    d = None if (not use_range or np.isnan(z["delta"])) else float(z["delta"])
    return decide(z["S"], z["sa"], z["sb"], d, 1.0, True)


def dump():
    for test, rl in TESTS.items():
        XO.RELABEL_TEST = rl
        base = C.ROOT / ("relabel/trackers" if rl else "trackers") / "runs"
        for clue, sh in CLUES.items():
            XO.SLT_HIST = sh
            sfx = "_slt" if sh else ""
            od = OUT / "dump" / (f"{test}_{clue}" + (f"_dredge_{MOTION}" if MOTION else "")); od.mkdir(parents=True, exist_ok=True)
            for rec in recs(test):
                z = dump_rec(rec, np.random.default_rng(0))
                np.savez_compressed(od / f"{rec}.npz", **z)
                if MOTION:              # tracker outputs in xd_ours.py's format, for the scorers
                    for name, use_range in (("ours", True), ("ours_norange", False)):
                        best, acc = rebuild(z, use_range)
                        o = base / f"{name}{sfx}_dredge_{MOTION}"; o.mkdir(parents=True, exist_ok=True)
                        pd.DataFrame(dict(rec=rec, shank=0, h1_unit=z["ua"], best_h2=z["ub"][best], accepted=acc,
                                          score=z["S"][np.arange(len(best)), best],
                                          delta=z["delta"])).to_csv(o / f"{rec}.csv", index=False)
                    print(f"[diag] {test} {clue} dredge {MOTION} {rec}: done", flush=True)
                    continue
                ok = []
                for sub, rng_ in ((f"ours{sfx}", True), (f"ours_norange{sfx}", False)):
                    R = pd.read_csv(base / sub / f"{rec}.csv")
                    best, acc = rebuild(z, rng_)
                    ok.append(np.array_equal(R.h1_unit.values, z["ua"]) and
                              np.array_equal(R.best_h2.values, z["ub"][best]) and np.array_equal(R.accepted.values, acc))
                print(f"[diag] {test} {clue} {rec}: {len(z['ua'])} x {len(z['ub'])}, reproduces ours/norange: {ok}",
                      flush=True)


# ---------------------------------------------------------------- analysis
def truth_maps(test, rec):
    """partner of each h1 unit (dict), h1 / h2 no-partner sets, simulated neuron per h1 / h2 unit (MEArec, else {})."""
    if test == "resort":
        kname = "truth" if rec.startswith("mearec") else "ks"
        pairs, n1, n2 = (__import__("xd_score").key)(rec, kname)
        part = {a: b for a, b in pairs}
        neu1 = neu2 = {}
        if rec.startswith("mearec"):
            G = pd.read_csv(C.ROOT / "gt" / f"{rec}_truth_units.csv")
            parts = list(dict.fromkeys(G.part))
            ok = G.purity >= 0.5
            neu1 = dict(zip(G.cluster_id[(G.part == parts[0]) & ok], G.ref_unit[(G.part == parts[0]) & ok]))
            neu2 = dict(zip(G.cluster_id[(G.part == parts[1]) & ok], G.ref_unit[(G.part == parts[1]) & ok]))
        return part, n1, n2, neu1, neu2
    U = pd.read_csv(XR.RL / "units" / f"{rec}.csv")
    part = {int(c): int(c) for c in U.cluster_id}
    neu1 = neu2 = {}
    if "true_unit1" in U:
        neu1 = dict(zip(U.cluster_id[U.purity1 >= 0.5], U.true_unit1[U.purity1 >= 0.5]))
        neu2 = dict(zip(U.cluster_id[U.purity2 >= 0.5], U.true_unit2[U.purity2 >= 0.5]))
    return part, set(), set(), neu1, neu2


def analyze():
    rows, frows = [], []
    for test in TESTS:
        for clue in CLUES:
            for rec in recs(test):
                z = dict(np.load(OUT / "dump" / (f"{test}_{clue}" + (f"_dredge_{MOTION}" if MOTION else "")) / f"{rec}.npz"))
                S, sa, sb, ua, ub = z["S"], z["sa"], z["sb"], z["ua"], z["ub"]
                part, n1, n2, neu1, neu2 = truth_maps(test, rec)
                ia = {int(u): i for i, u in enumerate(ua)}; ib = {int(u): j for j, u in enumerate(ub)}
                best = S.argmax(1); v = S[np.arange(len(S)), best]
                srt = np.sort(S, 1); second = srt[:, -2] if S.shape[1] > 1 else np.full(len(S), -np.inf)
                mutual = S[:, best].argmax(0) == np.arange(len(S))
                margin_ok = (v - second) >= 1.0
                d = z["delta"]
                range_ok = np.ones(len(S), bool) if np.isnan(d) else v >= np.minimum(sa, sb[best]) - d
                fam = "MEArec" if rec.startswith("mearec") else "extra-motion"
                common = dict(test=test, clue=clue, dataset=fam, rec=rec)
                for a, bt in part.items():
                    if a not in ia:
                        continue                                  # not in our unit table (too few snippets)
                    i = ia[a]
                    if bt not in ib:
                        stage = "partner not in our units"
                    elif best[i] != ib[bt]:
                        stage = "best guess wrong"
                    elif not mutual[i]:
                        stage = "not each other's best"
                    elif not margin_ok[i]:
                        stage = "margin < 1"
                    elif not range_ok[i]:
                        stage = "range rule"
                    else:
                        stage = "accepted"
                    j = ib.get(bt, -1)
                    # the competitor: the h2 unit that beat the partner (best wrong) or the runner-up (margin); for
                    # 'not mutual': the h1 unit the partner prefers
                    comp_same = np.nan
                    if neu1 and j >= 0 and a in neu1:
                        if stage == "best guess wrong":
                            comp_same = float(neu2.get(int(ub[best[i]]), -1) == neu1[a])
                        elif stage == "margin < 1":
                            o = np.argsort(S[i])[::-1]; ru = o[1] if o[0] == j else o[0]
                            comp_same = float(neu2.get(int(ub[ru]), -1) == neu1[a])
                        elif stage == "not each other's best":
                            comp_same = float(neu1.get(int(ua[S[:, j].argmax()]), -2) == neu1[a])
                    rank = int((S[i] > S[i, j]).sum()) + 1 if j >= 0 else -1
                    rows.append(dict(**common, h1=a, stage=stage, partner_rank=rank,
                                     top1_ok=bool(j >= 0 and best[i] == j), mutual=bool(mutual[i]),
                                     margin_ok=bool(margin_ok[i]), range_ok=bool(range_ok[i]),
                                     gap=float(v[i] - second[i]), score=float(v[i]),
                                     partner_score=float(S[i, j]) if j >= 0 else np.nan, comp_same_neuron=comp_same,
                                     dy=float(z["D"][i, j, FEATS.index("depth")]) if j >= 0 else np.nan))
                # false matches: mutual-best pairs that are wrong (wrong partner or a no-partner unit), and which
                # rule would stop them
                t2 = {b_: a_ for a_, b_ in part.items()}
                for i in np.flatnonzero(mutual):
                    a, bb = int(ua[i]), int(ub[best[i]])
                    if part.get(a) == bb:
                        continue
                    kind = ("no-partner unit" if (a in n1 or bb in n2) else
                            "wrong partner" if (a in part or bb in t2) else "unscored")
                    same = np.nan
                    if neu1 and a in neu1:
                        same = float(neu2.get(bb, -1) == neu1[a])
                    frows.append(dict(**common, h1=a, h2=bb, kind=kind, margin_ok=bool(margin_ok[i]),
                                      range_ok=bool(range_ok[i]), gap=float(v[i] - second[i]), score=float(v[i]),
                                      same_neuron=same))
    R, F = pd.DataFrame(rows), pd.DataFrame(frows)
    (OUT).mkdir(exist_ok=True)
    sx = f"_dredge_{MOTION}" if MOTION else ""
    R.to_csv(OUT / f"true_pairs_stage{sx}.csv", index=False); F.to_csv(OUT / f"false_mutual{sx}.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    order = ["partner not in our units", "best guess wrong", "not each other's best", "margin < 1", "range rule",
             "accepted"]
    for test in TESTS:
        print(f"\n===== {test}: where each true pair ends up (first rule that loses it) =====")
        T = R[R.test == test].groupby(["dataset", "clue", "stage"]).size().unstack(fill_value=0)
        T = T.reindex(columns=[o for o in order if o in T.columns]); T["total"] = T.sum(1)
        print(T.to_string())
        print(f"\n--- {test}: per recording (codebook clue) ---")
        T = R[(R.test == test) & (R.clue == "cb")].groupby(["rec", "stage"]).size().unstack(fill_value=0)
        print(T.reindex(columns=[o for o in order if o in T.columns]).to_string())
        print(f"\n--- {test}: each rule alone, among correct best guesses (rejected / correct best guesses) ---")
        G = R[(R.test == test) & R.top1_ok].groupby(["dataset", "clue"])
        print(pd.DataFrame({"correct best": G.size(), "not mutual": G.apply(lambda x: (~x.mutual).sum()),
                            "margin<1": G.apply(lambda x: (~x.margin_ok).sum()),
                            "range": G.apply(lambda x: (~x.range_ok).sum()),
                            "median gap (correct)": G.gap.median().round(2)}).to_string())
        sub = R[(R.test == test) & R.comp_same_neuron.notna()]
        if len(sub):
            print(f"\n--- {test}, MEArec: competitor is the SAME simulated neuron (oversplit) ---")
            print(sub.groupby(["clue", "stage"]).comp_same_neuron.agg(["size", "mean"]).round(2).to_string())
        print(f"\n--- {test}: false mutual-best pairs and what stops them ---")
        Fq = F[F.test == test]
        if len(Fq):
            G = Fq.groupby(["dataset", "clue", "kind"])
            print(pd.DataFrame({"n": G.size(), "margin stops": G.apply(lambda x: (~x.margin_ok).sum()),
                                "range stops": G.apply(lambda x: (~x.range_ok).sum()),
                                "pass both": G.apply(lambda x: (x.margin_ok & x.range_ok).sum()),
                                "same neuron": G.same_neuron.mean().round(2)}).to_string())


if __name__ == "__main__":
    if "--motion" in sys.argv:
        MOTION = sys.argv[sys.argv.index("--motion") + 1]
    {"dump": dump, "analyze": analyze}[sys.argv[1]]()
