"""F3.10: waveform spatial decay as a clue (UnitMatch-style, measured on the waveform, every unit incl. MUA).

Stage `read` (~8 min): for every unit-half of the F2.4 tables (good + MUA), the same N_HALF random spikes per half as
f31_timing.stage_delay (same seed, same staged 10-channel reads, bandpass + CMR) -> half-mean waveform per probe channel
(channels seen in >= 1/5 of the spikes) -> peak-to-peak amplitude per channel -> weighted least-squares fit
log(ptp_c) = a - d_c / lambda over channels with ptp >= 10% of the peak, d_c = distance from the peak contact,
weights = ptp. Clue `wdec` = log lambda (lambda in um). Writes runs/f31_timing/wdecay.npz (`{session}|wdec{0,1}`).
Stage `eval` (~2 min): (1) half-to-half reliability on train shanks; (2) paired bootstrap (B resamples of units, test
shanks 0/3; also all four shanks) of clue sets with and without wdecay, one pooled equation and chain+ (F3.6 / F3.8
machinery: per-shank delta = min(cross-day masked null, within-day own-half-removed null), 5%):
  good + MUA pool: current clues +/- wdecay
  good pool:       current clues +/- wdecay; raw+depth+x+rate+lag +/- wdecay
Usage: python code/f310_wdecay.py --stage read|eval  -> runs/f310_wdecay/
"""
from __future__ import annotations

import argparse
import itertools
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, "code")
import f31_timing as F31  # noqa: E402

OUT = "runs/f310_wdecay"
SESS = F31.SESS
MINFRAC = 0.10


def decay_fit(S, xy):
    """S (C, T) mean waveform, xy (C, 2) -> log decay length (um) or nan."""
    ptp = np.ptp(S, -1); p = ptp.argmax()
    d = np.linalg.norm(xy - xy[p], axis=1)
    m = ptp >= MINFRAC * ptp[p]
    if m.sum() < 4 or np.ptp(d[m]) < 1:
        return np.nan
    y, x, w = np.log(ptp[m]), d[m], ptp[m]
    X = np.c_[np.ones(m.sum()), x]
    beta = np.linalg.lstsq(X * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)[0]
    return float(np.log(-1 / beta[1])) if beta[1] < 0 else np.nan


def stage_read():
    t0 = time.time()
    rng = np.random.default_rng(F31.SEED)                                # same picks as the delay stage
    sys.path.insert(0, f"{F31.ROOT}/kilosort/ks_localization/code")
    import ksfrozen_pooled_data as KP
    from l2_data import read
    TB, _ = F31.F25.load_tables()
    A_ = KP.ANIMALS["AL032"]
    rec = KP.load_ksfrozen_pooled(sessions=[A_["sessions"][s] for s in SESS], mode="bandpass_cmr", good_units_only=False, animal="AL032")
    loc = np.asarray(rec.channel_locations, np.float64); C = loc.shape[0]
    print(f"loaded {len(rec.cluster_id):,} spikes ({time.time() - t0:.0f}s)", flush=True)
    out = {}
    for si, (s, T) in enumerate(zip(SESS, TB)):
        rows_s = np.flatnonzero(rec.session_idx == si)
        rows_s = rows_s[np.argsort(rec.spike_times[rows_s], kind="stable")]
        cl = rec.cluster_id[rows_s]
        o = np.argsort(cl, kind="stable"); cls, st = np.unique(cl[o], return_index=True)
        G = dict(zip(cls.tolist(), np.split(rows_s[o], st[1:])))
        picks, owner = [], []
        for ui, u in enumerate(T["unit"]):
            r = G[int(u)]; h = len(r) // 2
            for hh, pr in enumerate((r[:h], r[h:])):
                q = np.sort(rng.permutation(pr)[:F31.N_HALF]); picks.append(q); owner.append(np.full(len(q), 2 * ui + hh))
        rows, own = np.concatenate(picks), np.concatenate(owner)
        Y = read(rec, rows); nb = rec.channel_lookup[rec.spike_channels[rows]]
        nU = len(T["unit"]); res = {f"wdec{h}": np.full(nU, np.nan) for h in (0, 1)}
        for g in range(2 * nU):
            m = own == g; ui, hh = divmod(g, 2)
            Sm = np.zeros((C, Y.shape[-1])); cnt = np.zeros(C)
            np.add.at(Sm, nb[m].ravel(), Y[m].reshape(-1, Y.shape[-1])); np.add.at(cnt, nb[m].ravel(), 1)
            ch = np.flatnonzero(cnt >= max(1, m.sum() // 5))
            if len(ch) >= 4:
                res[f"wdec{hh}"][ui] = decay_fit(Sm[ch] / cnt[ch, None], loc[ch])
        out[str(s)] = res
        print(f"session {s}: {nU} units, both halves ok {np.mean(np.isfinite(res['wdec0']) & np.isfinite(res['wdec1'])):.2f}, "
              f"median lambda {np.exp(np.nanmedian(res['wdec0'])):.1f} um ({time.time() - t0:.0f}s)", flush=True)
    np.savez(f"{F31.OUT}/wdecay.npz", **{f"{s}|{k}": v for s, r in out.items() for k, v in r.items()})
    print(f"-> {F31.OUT}/wdecay.npz ({time.time() - t0:.0f}s)")


def stage_eval(B):
    import json
    import f21_proxy as F21
    import f27_dredge as F27
    import f36_pershank as F36
    import f38_fullpool as F38
    import f39_chain_sweep as F39
    t0 = time.time(); os.makedirs(OUT, exist_ok=True)
    F27.OUT = json.load(open("runs/f28_dredge_tune/DEFAULT.json"))["dir"]
    TBall, _ = F31.F25.load_tables(); F31.add_clues(TBall, {"delay", "lag", "decay", "wdecay"})
    # ---- reliability (train shanks, per pool)
    rel = []
    for pool, TB in (("good + MUA", TBall), ("good", F31.good_only(TBall))):
        a0, a1 = [], []
        for T in TB[:3]:
            m = np.isin(T["shank"], (1, 2)); a0.append(T["wdec0"][m]); a1.append(T["wdec1"][m])
        a0, a1 = np.concatenate(a0), np.concatenate(a1)
        within = 1.4826 * np.median(np.abs((a0 - a1) - np.median(a0 - a1))) / np.sqrt(2)
        between = np.std(0.5 * (a0 + a1))
        rel.append(dict(pool=pool, n=len(a0), median_lambda_um=float(np.exp(np.median(a0))), between_over_within=between / within,
                        corr_halves=float(np.corrcoef(a0, a1)[0, 1])))
    print(pd.DataFrame(rel).round(3).to_string(index=False), flush=True)
    pd.DataFrame(rel).to_csv(f"{OUT}/reliability.csv", index=False)
    # ---- paired bootstrap per pool
    SD = {k: F27.session_disp(k, "nonrigid") for k in F36.SHANKS}
    from e2_crossday_pairs import DANT_V, MAPPING, UM, pairs            # tracker links + consensus (evaluation only)
    um = pd.read_csv(MAPPING); s_um = um.session_id0.to_numpy()
    key = lambda i: (int(um.kilosort_cluster_id[i]), int(um.shank[i]))  # noqa: E731
    g_d = np.load(os.path.join(DANT_V, "IdxCluster.npy")).ravel().astype(int); g_u = np.asarray(np.load(UM)["intermediate"]).astype(int)
    L = {(sa, sb): {(key(i), key(j)) for g in (g_d, g_u) for i, j in pairs(g, s_um, sa, sb)} for sa, sb in itertools.combinations(SESS, 2)}
    E2 = pd.read_csv("runs/e2_crossday/pairs.csv")
    iy = F21.FEATS.index("depth")
    CUR = "shape+raw+width+depth+x+amp+rate"
    plans = {"full": (TBall, [CUR, CUR + "+wdecay"]),
             "good": (F31.good_only(TBall), [CUR, CUR + "+wdecay", "raw+depth+x+rate+lag", "raw+depth+x+rate+lag+wdecay"])}
    allrows, allpts = [], []
    for pool, (TB, sets) in plans.items():
        RR = {(c, m): F38.records(TB, m, L, E2, SD, iy, clues=c) for c in sets for m in ("pooled", "chain+")}
        print(f"{pool}: records ({time.time() - t0:.0f}s)", flush=True)
        for scope, sh in (("test 0/3", (0, 3)), ("all 4 shanks", F36.SHANKS)):
            Rs = {k: F39.subset(R, sh) for k, R in RR.items()}
            full = F39.full_idx(TB, next(iter(Rs.values())))
            full["wd"] = {(j, k): np.arange(int((TB[j]["shank"] == k).sum())) for j in range(len(SESS)) for k in sh}
            pt = pd.DataFrame({f"{c} | {m}": F38.stats(R, full) for (c, m), R in Rs.items()}).T
            allpts.append(pt.assign(pool=pool, scope=scope))
            rng = np.random.default_rng(0); BT = {k: [] for k in Rs}
            for _ in range(B):
                idx = {kind: {b: rng.integers(0, len(ix), len(ix)) for b, ix in full[kind].items()} for kind in full}
                for k, R in Rs.items():
                    BT[k].append(F38.stats(R, idx))
            BT = {k: pd.DataFrame(v) for k, v in BT.items()}
            comps = [((c + "+wdecay", m), (c, m)) for c in sets if not c.endswith("wdecay") for m in ("pooled", "chain+")]
            comps += [((CUR + "+wdecay", "chain+"), (CUR, "pooled"))]
            for x, ref in comps:
                for met in ("matches", "matches_near", "matches_stretch", "gg", "recall_near", "recall_stretch", "backed_stretch", "wd_false", "chain4_ok"):
                    d = (BT[x][met] - BT[ref][met]).to_numpy(float)
                    allrows.append(dict(pool=pool, scope=scope, compare=f"{x[0]} | {x[1]}  vs  {ref[0]} | {ref[1]}", metric=met,
                                        ref=pt.loc[f"{ref[0]} | {ref[1]}", met], new=pt.loc[f"{x[0]} | {x[1]}", met],
                                        diff=pt.loc[f"{x[0]} | {x[1]}", met] - pt.loc[f"{ref[0]} | {ref[1]}", met],
                                        lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5)))
    C = pd.DataFrame(allrows); C.to_csv(f"{OUT}/paired_diffs.csv", index=False)
    P = pd.concat(allpts); P.to_csv(f"{OUT}/point.csv")
    pd.set_option("display.width", 260); pd.set_option("display.max_colwidth", 80); pd.set_option("display.max_rows", 400)
    key = C[C.metric.isin(["matches", "matches_stretch", "gg", "recall_near", "recall_stretch", "wd_false"])]
    print(key.round(3).to_string(index=False))
    W = []
    print(f"done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", choices=["read", "eval"], required=True)
    ap.add_argument("--B", type=int, default=2000); a = ap.parse_args()
    stage_read() if a.stage == "read" else stage_eval(a.B)
