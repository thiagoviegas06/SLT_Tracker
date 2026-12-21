"""F2.11: own-range delta chosen per session pair from a label-free "no partner" null.

Matcher and correction as F2.9 (frozen F2.4 model, DREDge nonrigid default, other offsets re-estimated with depth fixed).
Null: after the correction, day B's depths are shifted circularly along the shank (lo + ((y - lo + D) mod L), the
shank's own 2880-3585 um span) by D in SHIFTS. No unit then has its true partner nearby, while shapes, x, amplitude,
width, rate and unit density stay real. Null false rate(delta) = share of day-A units that accept a match under
mutual best + margin 1 + own range delta, pooled over shifts and test shanks. Only the unit's own shank is used.
Rule (declared before results): delta* = the largest delta on DELTAS whose null false rate <= TARGET (primary 5%;
2% and 10% reported); if no own range (delta = inf) already passes, delta* = inf.
Validity check within day (Kilosort halves give the truth): the same null on early vs late halves, against the real
"every true partner removed" false rate, for every delta.
Across days: the F2.9 headline (f29_headline.main) with the null-calibrated rules next to the earlier ones.
Usage: python code/f211_nulldelta.py -> runs/f211_nulldelta/, reports/figures/f211/
"""
from __future__ import annotations

import contextlib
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
import f25_triangles as F25  # noqa: E402
import f27_dredge as F27  # noqa: E402
import f29_headline as F29  # noqa: E402

OUT, FIG = "runs/f211_nulldelta", "reports/figures/f211"
SHIFTS = [150.0, 200.0, 250.0, 300.0, 350.0]
DELTAS = np.r_[np.arange(-3.0, 12.01, 0.25), np.inf]
TARGETS = (0.05, 0.02, 0.10)
LO, HI = 2880.0, 3585.0


def circ(y, d):
    return LO + np.mod(y - LO + d, HI - LO)


def accept_rate(blocks, deltas):
    """blocks: list of (S, s_rows, s_cols); share of rows accepting a match for every delta (inf = no own range)."""
    out = []
    for dl in deltas:
        n = acc = 0
        for S, sa, sb in blocks:
            ok = decide(S, sa, sb, None if np.isinf(dl) else dl, 1.0, True)[1]
            acc += ok.sum(); n += len(ok)
        out.append(acc / n)
    return np.array(out)


def pick(deltas, rate, target):
    ok = deltas[rate <= target]
    return float(ok.max()) if len(ok) else float(deltas.min())


def main():
    os.makedirs(OUT, exist_ok=True); os.makedirs(FIG, exist_ok=True)
    t0 = time.time()
    F27.OUT = json.load(open("runs/f28_dredge_tune/DEFAULT.json"))["dir"]
    TB, score = F25.load_tables()
    SESS = F25.SESS
    SELF = []
    for T in TB:
        v = np.full(len(T["unit"]), np.nan)
        for k in sorted(set(T["shank"])):
            m = np.flatnonzero(T["shank"] == k)
            v[m] = np.diag(score(raw_dist(half(T, 0, m), half(T, 1, m))))
        SELF.append(v)

    # ---- within day: null vs the real "every true partner removed" rate
    wrows = []
    for si, T in enumerate(TB):
        real, null = [], []
        for k in TEST:
            m = np.flatnonzero(T["shank"] == k)
            P0, P1 = half(T, 0, m), half(T, 1, m)
            S = score(raw_dist(P0, P1)); s = np.diag(S).copy()
            Sn = S.copy(); np.fill_diagonal(Sn, -np.inf); real.append((Sn, s, s))
            for d in SHIFTS:
                null.append((score(raw_dist(P0, dict(P1, depth=circ(P1["depth"], d)))), s, s))
        r_real, r_null = accept_rate(real, DELTAS), accept_rate(null, DELTAS)
        hit = []
        for dl in DELTAS:
            h = []
            for k in TEST:
                m = np.flatnonzero(T["shank"] == k)
                S = score(raw_dist(half(T, 0, m), half(T, 1, m))); s = np.diag(S)
                b, ok = decide(S, s, s, None if np.isinf(dl) else dl, 1.0, True); h += list(ok & (b == np.arange(len(S))))
            hit.append(np.mean(h))
        for dl, a, b_, h in zip(DELTAS, r_real, r_null, hit):
            wrows.append(dict(session=SESS[si], delta=dl, false_all_gone=a, null_false=b_, hit=h))
    W = pd.DataFrame(wrows); W.to_csv(f"{OUT}/within_day.csv", index=False)

    # ---- across days: null curve and delta* per pair
    crow, CURVE, DSTAR = [], {}, {}
    for ia, ib in itertools.combinations(range(len(SESS)), 2):
        sa, sb = SESS[ia], SESS[ib]
        PA, PB = half(TB[ia], 1), half(TB[ib], 0)
        null = []
        for k in TEST:
            mA, mB = np.flatnonzero(TB[ia]["shank"] == k), np.flatnonzero(TB[ib]["shank"] == k)
            SD = F27.session_disp(k, "nonrigid")
            dB = SD[sb](PB["depth"][mB]) - SD[sa](PB["depth"][mB])
            off = F27.refine(PA, PB, mA, mB, score, dB)[0]
            PAk, PBc = {f: PA[f][mA] for f in FEATS}, apply(PA, PB, mA, mB, off)
            for d in SHIFTS:
                null.append((score(raw_dist(PAk, dict(PBc, depth=circ(PBc["depth"], d)))), SELF[ia][mA], SELF[ib][mB]))
        rate = accept_rate(null, DELTAS); CURVE[(sa, sb)] = rate
        for tg in TARGETS:
            DSTAR[(sa, sb, tg)] = pick(DELTAS, rate, tg)
        crow.append(dict(pair=f"{sa}->{sb}", null_false_no_range=rate[-1],
                         **{f"delta_{int(tg * 100)}pct": DSTAR[(sa, sb, tg)] for tg in TARGETS}))
    D = pd.DataFrame(crow); D.to_csv(f"{OUT}/deltas.csv", index=False)
    pd.DataFrame({f"{a}->{b}": r for (a, b), r in CURVE.items()}, index=DELTAS).to_csv(f"{OUT}/null_curves.csv")

    F25.RULES = {"mutual + m1": (None, 1.0, True), "mutual + m1 + δ2": (2.0, 1.0, True)}
    for tg in TARGETS:
        F25.RULES[f"null ≤{int(tg * 100)}%"] = (lambda sa, sb, tg=tg: (None if np.isinf(DSTAR[(sa, sb, tg)])
                                                                      else DSTAR[(sa, sb, tg)]), 1.0, True)
    with open(f"{OUT}/headline.log", "w") as fh, contextlib.redirect_stdout(fh):
        H, C, TR = F29.main(out=f"{OUT}/headline")
    TR["closed_decided"] = TR.closed / (TR.closed + TR.conflict)
    TR.to_csv(f"{OUT}/triangles.csv", index=False)

    # ---- figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    xs = np.where(np.isinf(DELTAS), 13.0, DELTAS)
    for s, c in zip(SESS, ("#2a78d6", "#d9561a", "#2a9d5c", "#9a6fd0")):
        w = W[W.session == s]
        ax[0].plot(xs, w.false_all_gone, color=c, lw=1.4, label=f"{F25.DATES[s]} real, every partner removed")
        ax[0].plot(xs, w.null_false, color=c, lw=1.2, ls="--", label=f"{F25.DATES[s]} null (circular depth shift)")
    ax[0].set_title("Within day: null vs real false rate", fontsize=9); ax[0].legend(fontsize=6, frameon=False)
    for (a, b), r in CURVE.items():
        ax[1].plot(xs, r, lw=1.2, label=f"{F25.DATES[a]}→{F25.DATES[b]}")
    ax[1].axhline(0.05, color="#999", ls=":", lw=1)
    ax[1].set_title("Across days: null false rate by δ", fontsize=9); ax[1].legend(fontsize=6.5, frameon=False)
    for a_ in ax:
        a_.set_xlabel("own-range δ (log-odds; 13 = no own range)"); a_.set_ylabel("share of A units accepting a match")
    fig.tight_layout(); fig.savefig(f"{FIG}/f211_null.png", dpi=150); plt.close(fig)

    json.dump(dict(shifts=SHIFTS, deltas=[-3, 12, 0.25], targets=TARGETS, seconds=time.time() - t0),
              open(f"{OUT}/config.json", "w"), indent=1)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
    show = W[W.delta.isin([0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, np.inf])]
    print("within day:\n" + show.round(3).to_string(index=False))
    print("\ndelta* per pair:\n" + D.round(2).to_string(index=False))
    H["gg_backed"] = H.gg_either / H.n_good_good
    cols = ["pair", "rule", "good_A_to_good", "gg_backed", "cover_pydant", "cover_unitmatch", "recall",
            "false_match_partner_gone", "n_matches_all", "n_mua_matches"]
    print("\nacross days:\n" + H[cols].round(3).to_string(index=False))
    t = TR[TR.units == "all"].pivot_table(index="triple", columns="rule", values="closed_decided")
    print("\ntriangles, decided closure (all units):\n" + t.round(3).to_string())
    print(f"done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
