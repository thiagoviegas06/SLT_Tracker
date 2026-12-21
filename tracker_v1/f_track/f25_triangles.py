"""F2.5: 3-session consistency of the proxy matcher (label-free judge), sessions 0, 1, 3, 4 (11-21, 11-22, 12-13, 01-07).

Model frozen as F2.4 (code/f23_overmatch.build: F2.1 halves model fitted on train shanks 1-2 of sessions 0/1/3,
non-negative weights, own10u positions). Session 4 enters only as test data (F2.5 prep: runs/f22_fullshank_s4/).
For every session pair a < b on test shanks 0/3: A's late half vs B's early half, B corrected towards A per shank
(label-free, f21_proxy.correct), matches accepted by the F2.4 rules (mutual best + margin 1, own range delta 2 / 3).
Triangle closure (label-free) for each triple a < b < c: every accepted chain u (a) -> v (b) -> w (c) is
  closed     the direct a -> c match is u -> w
  conflict   the direct match gives u, or w, a different partner
  open       neither u nor w is matched directly
Chance: the c-side partners of the b -> c matches permuted within shank (200 draws), closure recomputed.
Evaluation only: E2 consensus pairs per session pair (recall, top-1, false match with the partner removed) and, for
good-good matches, support by pyDANT or UnitMatch links (separately). pyDANT clusters and UnitMatch UIDs close every
triangle by construction, so they give no closure reference.
Usage: python code/f25_triangles.py -> runs/f25_triangles/, reports/figures/f25/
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
from f21_proxy import FEATS, TEST, correct, half, raw_dist  # noqa: E402
from f23_overmatch import build  # noqa: E402
from f24_selfrange import decide  # noqa: E402
from e2_crossday_pairs import DANT_V, MAPPING, UM, pairs  # noqa: E402

OUT, FIG = "runs/f25_triangles", "reports/figures/f25"
SESS = [0, 1, 3, 4]                                                       # session_id0; tables 0-2 from F2.1, 3 = F2.5 prep
DATES = {0: "11-21", 1: "11-22", 3: "12-13", 4: "01-07"}
RULES = {"mutual + m1": (None, 1.0, True), "mutual + m1 + δ3": (3.0, 1.0, True), "mutual + m1 + δ2": (2.0, 1.0, True)}
N_PERM = 200


def session4_table():
    T = dict(np.load("runs/f22_fullshank_s4/units.npz", allow_pickle=True)["tables"][0])
    P = pd.read_csv("runs/f22_fullshank_s4/positions.csv")
    for h in (0, 1):
        q = P[(P.sess == 0) & (P.half == h)].set_index("unit")
        for k in ("depth", "x"):
            T[f"{k}{h}"] = q.loc[T["unit"], f"own10u_{k}"].values
    return T


def load_tables():
    """F2.4 unit tables (sessions 0/1/3 + session 4, own10u positions) and the frozen score function."""
    TB, score = build("own10u", True)
    TB.append(session4_table())
    return TB, score


def main(corrector=None, out=None, fig=None):
    """corrector(sa, sb, k, PA, PB, mA, mB) -> (corrected B features, offsets, n pairs used); default f21_proxy.correct
    (F2.6 plugs in other motion estimates). out / fig: output directories."""
    global OUT, FIG
    OUT, FIG = out or OUT, fig or FIG
    os.makedirs(OUT, exist_ok=True); os.makedirs(FIG, exist_ok=True)
    t0 = time.time()
    rng = np.random.default_rng(0)
    TB, score = load_tables()
    SELF = []
    for T in TB:
        v = np.full(len(T["unit"]), np.nan)
        for k in sorted(set(T["shank"])):
            m = np.flatnonzero(T["shank"] == k)
            v[m] = np.diag(score(raw_dist(half(T, 0, m), half(T, 1, m))))
        SELF.append(v)

    # evaluation-only references: E2 consensus and each tracker's own links (good units only)
    E2 = pd.read_csv("runs/e2_crossday/pairs.csv")
    um = pd.read_csv(MAPPING); s_um = um.session_id0.to_numpy()
    g_d = np.load(os.path.join(DANT_V, "IdxCluster.npy")).ravel().astype(int)
    g_u = np.asarray(np.load(UM)["intermediate"]).astype(int)
    key = lambda i: (int(um.kilosort_cluster_id[i]), int(um.shank[i]))  # noqa: E731

    # ---- every session pair: scores, matches per rule, consensus metrics
    M = {}                                                                # (a, b, rule) -> {(unit, shank): (unit, shank)}
    Q = [{(int(u), int(k)): q for u, k, q in zip(T["unit"], T["shank"], T["quality"])} for T in TB]
    prow, offs = [], []
    for ia, ib in itertools.combinations(range(len(SESS)), 2):
        sa, sb = SESS[ia], SESS[ib]
        TA, TBb = TB[ia], TB[ib]
        PA, PB = half(TA, 1), half(TBb, 0)
        e = E2[(E2.sess_a == sa) & (E2.sess_b == sb) & E2.shank.isin(TEST)]
        PDk = {(key(i), key(j)) for i, j in pairs(g_d, s_um, sa, sb)}
        PUk = {(key(i), key(j)) for i, j in pairs(g_u, s_um, sa, sb)}
        blocks = []
        for k in TEST:
            mA, mB = np.flatnonzero(TA["shank"] == k), np.flatnonzero(TBb["shank"] == k)
            PBc, off, nmut = (correct(PA, PB, mA, mB) if corrector is None else
                              corrector(sa, sb, k, PA, PB, mA, mB))
            offs.append(dict(pair=f"{sa}->{sb}", shank=k, n_mutual_shape=nmut, depth_shift_um=off["depth"],
                             x_shift_um=off["x"], pydant_motion_um=float(e[e.shank == k].motion_um.median())
                             if (e.shank == k).any() else np.nan))
            S = score(raw_dist({f: PA[f][mA] for f in FEATS}, PBc))
            ua = {int(u): i for i, u in enumerate(TA["unit"][mA])}; ub = {int(u): i for i, u in enumerate(TBb["unit"][mB])}
            cp = [(ua[u], ub[v]) for u, v in zip(e.unit_a[e.shank == k], e.unit_b[e.shank == k]) if u in ua and v in ub]
            blocks.append((k, mA, mB, S, cp))
        for rname, (delta, margin, mutual) in RULES.items():
            delta = delta(sa, sb) if callable(delta) else delta              # per-pair delta (F2.10 automatic delta)
            mt, rec, fm, top1, n_a = {}, [], [], [], 0
            for k, mA, mB, S, cp in blocks:
                b, ok = decide(S, SELF[ia][mA], SELF[ib][mB], delta, margin, mutual)
                n_a += len(mA)
                for i in np.flatnonzero(ok):
                    mt[(int(TA["unit"][mA[i]]), k)] = (int(TBb["unit"][mB[b[i]]]), k)
                for i, j in cp:
                    rec.append(bool(ok[i] and b[i] == j)); top1.append(bool(S[i].argmax() == j))
                    Sn = S.copy(); Sn[:, j] = -np.inf
                    fm.append(bool(decide(Sn, SELF[ia][mA], SELF[ib][mB], delta, margin, mutual, rows=np.array([i]))[1][0]))
            M[(ia, ib, rname)] = mt
            gg = [(u, v) for u, v in mt.items() if Q[ia][u] == "good" and Q[ib][v] == "good"]
            prow.append(dict(pair=f"{sa}->{sb}", dates=f"{DATES[sa]}->{DATES[sb]}", rule=rname, n_consensus=len(rec),
                             top1=np.mean(top1), recall=np.mean(rec), false_match_partner_gone=np.mean(fm),
                             a_matched=len(mt) / n_a, n_matches=len(mt),
                             n_mua_matches=sum(Q[ia][u] != "good" or Q[ib][v] != "good" for u, v in mt.items()),
                             n_good_good=len(gg), good_good_pydant=np.mean([p in PDk for p in gg]) if gg else np.nan,
                             good_good_unitmatch=np.mean([p in PUk for p in gg]) if gg else np.nan,
                             good_good_either=np.mean([p in PDk or p in PUk for p in gg]) if gg else np.nan))
        print(f"{sa}->{sb} done ({time.time() - t0:.0f}s)", flush=True)
    PR = pd.DataFrame(prow); PR.to_csv(f"{OUT}/pairs.csv", index=False)
    OF = pd.DataFrame(offs); OF.to_csv(f"{OUT}/corrections.csv", index=False)

    # ---- triangle closure
    trow = []
    for ia, ib, ic in itertools.combinations(range(len(SESS)), 3):
        for rname in RULES:
            Mab, Mbc, Mac = M[(ia, ib, rname)], M[(ib, ic, rname)], M[(ia, ic, rname)]
            inv_ac = {w: u for u, w in Mac.items()}
            chains = [(u, v, Mbc[v]) for u, v in Mab.items() if v in Mbc]

            def classify(ch):
                out = []
                for u, _, w in ch:
                    if Mac.get(u) == w:
                        out.append("closed")
                    elif u in Mac or w in inv_ac:
                        out.append("conflict")
                    else:
                        out.append("open")
                return np.array(out)

            cls = classify(chains)
            good = np.array([Q[ia][u] == "good" and Q[ib][v] == "good" and Q[ic][w] == "good" for u, v, w in chains], bool)
            # chance: c-side partners of the b -> c matches shuffled within shank
            null = []
            for _ in range(N_PERM):
                Mp = dict(Mbc)
                for k in TEST:
                    ks = [v for v in Mbc if v[1] == k]
                    perm = rng.permutation([Mbc[v] for v in ks])
                    Mp.update({v: tuple(w) for v, w in zip(ks, perm)})
                ch = [(u, v, Mp[v]) for u, v in Mab.items() if v in Mp]
                null.append(np.mean(classify(ch) == "closed") if ch else np.nan)
            for sub, msk in (("all", np.ones(len(chains), bool)), ("good-good-good", good), ("involves MUA", ~good)):
                c = cls[msk]
                trow.append(dict(triple=f"{SESS[ia]},{SESS[ib]},{SESS[ic]}",
                                 dates=f"{DATES[SESS[ia]]}/{DATES[SESS[ib]]}/{DATES[SESS[ic]]}", rule=rname, units=sub,
                                 n_chains=len(c), closed=np.mean(c == "closed") if len(c) else np.nan,
                                 conflict=np.mean(c == "conflict") if len(c) else np.nan,
                                 open=np.mean(c == "open") if len(c) else np.nan,
                                 chance_closed=float(np.nanmean(null)) if sub == "all" else np.nan,
                                 n_direct=len(Mac)))
    TR = pd.DataFrame(trow); TR.to_csv(f"{OUT}/triangles.csv", index=False)
    pd.to_pickle({f"{SESS[a]}->{SESS[b]}|{r}": m for (a, b, r), m in M.items()}, f"{OUT}/matches.pkl")

    # ---- figure: closure per triple (rule mutual + m1 + δ2), all / good / MUA
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(1, len(RULES), figsize=(14, 4.2), sharey=True)
    colours = {"closed": "#2a9d5c", "conflict": "#d6361e", "open": "#b9c0c7"}
    for ax, rname in zip(axs, RULES):
        q = TR[TR.rule == rname].reset_index(drop=True)
        x = np.arange(len(q))
        bottom = np.zeros(len(q))
        for c in ("closed", "conflict", "open"):
            ax.bar(x, q[c].fillna(0), 0.75, bottom=bottom, color=colours[c], label=c); bottom += q[c].fillna(0)
        ch = q.chance_closed.values
        ax.scatter(x[np.isfinite(ch)], ch[np.isfinite(ch)], marker="_", s=180, color="k", zorder=3, label="chance closed")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{t}\n{u.replace('good-good-good', 'good').replace('involves MUA', 'MUA')}\nn={n}"
                            for t, u, n in zip(q.triple, q.units, q.n_chains)], fontsize=6.5)
        ax.set_title(rname, fontsize=9)
    axs[0].set_ylabel("share of A→B→C chains"); axs[0].legend(fontsize=7, frameon=False, loc="lower left")
    fig.suptitle("F2.5 triangle closure, test shanks 0/3 (sessions 0 = 11-21, 1 = 11-22, 3 = 12-13, 4 = 01-07)", fontsize=9)
    fig.tight_layout(); fig.savefig(f"{FIG}/f25_closure.png", dpi=150); plt.close(fig)

    json.dump(dict(sessions=SESS, rules={k: [x if not callable(x) else "per pair" for x in v] for k, v in RULES.items()},
                   test_shanks=TEST, n_perm=N_PERM,
                   seconds=time.time() - t0), open(f"{OUT}/config.json", "w"), indent=1)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
    print("\ncorrections (label-free) vs pyDANT motion (eval only):\n" + OF.round(2).to_string(index=False))
    print("\nsession pairs:\n" + PR.round(3).to_string(index=False))
    print("\ntriangles:\n" + TR.round(3).to_string(index=False))
    print(f"done ({time.time() - t0:.0f}s)")
    return PR, TR, OF


if __name__ == "__main__":
    main()
