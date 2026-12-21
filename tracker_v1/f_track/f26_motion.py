"""F2.6: consistent motion for the proxy matcher, then F2.5 rerun (sessions 0, 1, 3, 4; test shanks 0/3).

F2.5 found the label-free shift into session 3 wrong (0 -> 3: 29.6 / 27.1 um vs pyDANT 7.0 / 14.5) and not additive
along paths. Two per-edge estimators (B towards A, per shank, label-free), each used directly or through a joint fit:
  shape   F2.1's: median offsets over mutual-best raw-shape pairs with cos >= 0.98 (f21_proxy.correct)
  scan    slide B's depth over GRID; at each shift count the mutual-best pairs the frozen matcher scores above log-odds
          0; take the best shift, re-estimate every scalar offset (median) from those pairs; repeat N_ITER times
  joint   one offset per session and shank (session 0 = 0) from all 6 edges by weighted L1 (IRLS), weights = number of
          pairs behind each edge; every edge then uses o_b - o_a (path-consistent by construction)
Reference arm (EVALUATION ONLY, not a method): pyDANT's motion as the depth offset, other offsets from shape.
Shape fingerprints are centred as in f21_proxy.correct for every variant. Each variant is scored by f25_triangles.main.
Depth-dependence diagnostic: slope of (depth_B - depth_A) on depth_A over the final mutual pairs of scan_joint.
Usage: python code/f26_motion.py -> runs/f26_motion/, reports/figures/f26/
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
from f21_proxy import FEATS, SCAL, SHAPE, TEST, correct, half, raw_dist  # noqa: E402
import f25_triangles as F25  # noqa: E402

OUT, FIG = "runs/f26_motion", "reports/figures/f26"
GRID = np.arange(-80.0, 80.5, 1.0)
N_ITER = 3


def apply(PA, PB, mA, mB, off):
    out = {f: PB[f][mB] - off[f] for f in SCAL}
    for f in SHAPE:
        out[f] = PB[f][mB] - PB[f][mB].mean(0) + PA[f][mA].mean(0)
    return out


def mutual_pos(S):
    j = S.argmax(1); i = np.arange(len(S))
    ok = (S.argmax(0)[j] == i) & (S[i, j] > 0)
    return i[ok], j[ok]


def scan(PA, PB, mA, mB, score, off0):
    PAk = {f: PA[f][mA] for f in FEATS}
    off = dict(off0)
    curves = []
    for _ in range(N_ITER):
        obj = []
        for s in GRID:
            S = score(raw_dist(PAk, apply(PA, PB, mA, mB, dict(off, depth=s))))
            i, j = mutual_pos(S)
            obj.append(len(i) + 1e-3 * S[i, j].sum())
        obj = np.array(obj); curves.append(obj)
        S = score(raw_dist(PAk, apply(PA, PB, mA, mB, dict(off, depth=GRID[obj.argmax()]))))
        i, j = mutual_pos(S)
        off = {f: float(np.median(PB[f][mB][j] - PA[f][mA][i])) for f in SCAL}
    return off, len(i), curves[-1]


def joint(edges, sessions):
    """edges: list of (a, b, d, w) -> {(a, b): o_b - o_a} by weighted L1 with o[sessions[0]] = 0."""
    idx = {s: n for n, s in enumerate(sessions)}
    A = np.zeros((len(edges), len(sessions))); d = np.array([e[2] for e in edges]); w0 = np.array([e[3] for e in edges], float)
    for r, (a, b, _, _) in enumerate(edges):
        A[r, idx[b]] += 1; A[r, idx[a]] -= 1
    A = A[:, 1:]
    w = w0.copy()
    for _ in range(100):
        o = np.linalg.lstsq(A * np.sqrt(w)[:, None], d * np.sqrt(w), rcond=None)[0]
        w = w0 / np.maximum(np.abs(A @ o - d), 0.5)
    o = np.r_[0.0, o]
    return {(a, b): float(o[idx[b]] - o[idx[a]]) for a, b, _, _ in edges}


def main():
    os.makedirs(OUT, exist_ok=True); os.makedirs(FIG, exist_ok=True)
    t0 = time.time()
    TB, score = F25.load_tables()
    SESS = F25.SESS
    E2 = pd.read_csv("runs/e2_crossday/pairs.csv")

    EST = {"shape": {}, "scan": {}}                                       # (sa, sb, k) -> (offsets, n pairs)
    CURVES = {}
    for ia, ib in itertools.combinations(range(len(SESS)), 2):
        sa, sb = SESS[ia], SESS[ib]
        PA, PB = half(TB[ia], 1), half(TB[ib], 0)
        for k in TEST:
            mA, mB = np.flatnonzero(TB[ia]["shank"] == k), np.flatnonzero(TB[ib]["shank"] == k)
            _, off, n = correct(PA, PB, mA, mB)
            EST["shape"][(sa, sb, k)] = (off, n)
            off2, n2, cur = scan(PA, PB, mA, mB, score, off)
            EST["scan"][(sa, sb, k)] = (off2, n2); CURVES[(sa, sb, k)] = cur
    print(f"edge estimates done ({time.time() - t0:.0f}s)", flush=True)

    OFF = {"shape_direct": {}, "shape_joint": {}, "scan_direct": {}, "scan_joint": {}, "pydant_ref": {}}
    for est in ("shape", "scan"):
        for key, (off, _) in EST[est].items():
            OFF[f"{est}_direct"][key] = off
        for k in TEST:
            fit = {f: joint([(a, b, EST[est][(a, b, kk)][0][f], max(EST[est][(a, b, kk)][1], 1))
                             for (a, b, kk) in EST[est] if kk == k], SESS) for f in SCAL}
            for (a, b) in fit["depth"]:
                OFF[f"{est}_joint"][(a, b, k)] = {f: fit[f][(a, b)] for f in SCAL}
    for (a, b, k), (off, _) in EST["shape"].items():
        e = E2[(E2.sess_a == a) & (E2.sess_b == b) & (E2.shank == k)]
        OFF["pydant_ref"][(a, b, k)] = dict(off, depth=float(e.motion_um.median()))

    # offsets table + label-free additivity residual of the direct estimates
    rows = []
    for key in EST["shape"]:
        rows.append(dict(pair=f"{key[0]}->{key[1]}", shank=key[2], n_shape=EST["shape"][key][1], n_scan=EST["scan"][key][1],
                         **{f"depth_{v}": OFF[v][key]["depth"] for v in OFF}))
    DO = pd.DataFrame(rows); DO.to_csv(f"{OUT}/depth_offsets.csv", index=False)
    add = []
    for k in TEST:
        for a, b, c in itertools.combinations(SESS, 3):
            for v in ("shape_direct", "scan_direct", "pydant_ref"):
                r = OFF[v][(a, b, k)]["depth"] + OFF[v][(b, c, k)]["depth"] - OFF[v][(a, c, k)]["depth"]
                add.append(dict(shank=k, triple=f"{a},{b},{c}", variant=v, residual_um=r))
    AD = pd.DataFrame(add); AD.to_csv(f"{OUT}/additivity.csv", index=False)

    # score every variant with the F2.5 machinery
    PRs, TRs = [], []
    for v, off in OFF.items():
        corr = lambda sa, sb, k, PA, PB, mA, mB, off=off: (apply(PA, PB, mA, mB, off[(sa, sb, k)]), off[(sa, sb, k)], -1)  # noqa: E731
        PR, TR, _ = F25.main(corr, out=f"{OUT}/{v}", fig=f"{FIG}/{v}")
        PRs.append(PR.assign(variant=v)); TRs.append(TR.assign(variant=v))
        print(f"== {v} scored ({time.time() - t0:.0f}s)", flush=True)
    PR = pd.concat(PRs); TR = pd.concat(TRs)
    TR["closed_decided"] = TR.closed / (TR.closed + TR.conflict)
    PR.to_csv(f"{OUT}/pairs_all.csv", index=False); TR.to_csv(f"{OUT}/triangles_all.csv", index=False)

    # depth dependence of the remaining motion (scan_joint final mutual pairs)
    dep = []
    for ia, ib in itertools.combinations(range(len(SESS)), 2):
        sa, sb = SESS[ia], SESS[ib]
        PA, PB = half(TB[ia], 1), half(TB[ib], 0)
        for k in TEST:
            mA, mB = np.flatnonzero(TB[ia]["shank"] == k), np.flatnonzero(TB[ib]["shank"] == k)
            S = score(raw_dist({f: PA[f][mA] for f in FEATS}, apply(PA, PB, mA, mB, OFF["scan_joint"][(sa, sb, k)])))
            i, j = mutual_pos(S)
            dA = PA["depth"][mA][i]; dd = PB["depth"][mB][j] - dA
            b1, b0 = np.polyfit(dA, dd, 1) if len(i) > 5 else (np.nan, np.nan)
            dep.append(dict(pair=f"{sa}->{sb}", shank=k, n=len(i), slope_um_per_100um=100 * b1,
                            change_over_shank_um=705 * b1, mad_resid_um=float(np.median(np.abs(dd - (b0 + b1 * dA))))
                            if len(i) > 5 else np.nan))
    DP = pd.DataFrame(dep); DP.to_csv(f"{OUT}/depth_dependence.csv", index=False)

    # figure: scan objective per edge with every estimate marked
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    keys = list(CURVES)
    fig, axs = plt.subplots(2, 6, figsize=(17, 5.2), sharex=True)
    marks = {"shape_direct": ("#d6361e", "--"), "scan_direct": ("#2a78d6", "-"), "scan_joint": ("#2a9d5c", ":"),
             "pydant_ref": ("#333333", "-.")}
    for n, key in enumerate(keys):
        ax = axs[TEST.index(key[2]), n // 2]
        ax.plot(GRID, CURVES[key], color="#8a96a3", lw=1)
        for v, (c, ls) in marks.items():
            ax.axvline(OFF[v][key]["depth"], color=c, ls=ls, lw=1.1, label=v)
        ax.set_title(f"{key[0]}→{key[1]} ({F25.DATES[key[0]]}→{F25.DATES[key[1]]}), shank {key[2]}", fontsize=8)
        if n // 2 == 0:
            ax.set_ylabel("mutual pairs with log-odds > 0")
    for ax in axs[-1]:
        ax.set_xlabel("depth shift of B (µm)")
    axs[0, 0].legend(fontsize=6.5, frameon=False)
    fig.tight_layout(); fig.savefig(f"{FIG}/f26_scan_curves.png", dpi=150); plt.close(fig)

    json.dump(dict(grid=[float(GRID[0]), float(GRID[-1]), 1.0], n_iter=N_ITER, variants=list(OFF),
                   seconds=time.time() - t0), open(f"{OUT}/config.json", "w"), indent=1)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
    print("\ndepth offsets (um):\n" + DO.round(1).to_string(index=False))
    print("\nadditivity residual |d_ab + d_bc - d_ac| (um), median per variant and shank:\n"
          + AD.assign(a=AD.residual_um.abs()).pivot_table(index="shank", columns="variant", values="a", aggfunc="median")
          .round(1).to_string())
    r = PR[PR.rule == "mutual + m1"]
    for col in ("top1", "recall", "good_good_either", "a_matched"):
        print(f"\n{col} (mutual + m1):\n" + r.pivot(index="pair", columns="variant", values=col).round(3).to_string())
    t = TR[(TR.rule == "mutual + m1")]
    for col in ("closed", "conflict", "closed_decided"):
        print(f"\ntriangles {col} (mutual + m1):\n" + t.pivot_table(index=["triple", "units"], columns="variant", values=col)
              .round(3).to_string())
    print("\ndepth dependence (scan_joint mutual pairs):\n" + DP.round(2).to_string(index=False))
    print(f"done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
