"""F3.1: timing clues for the proxy matcher. Stage `delay`: per-spike contact delay, averaged per unit-half.

For every unit of the F2.4 tables (sessions 0/1/3/4 = 11-21, 11-22, 12-13, 01-07; all shanks, good + MUA, the same units
and the same early / late halves by spike count as f12_crossday.session_units), N_HALF random spikes per half are read
from the staged frozen-KS data (10 channels around the template, 90 samples, bandpass + CMR, DC removed).
Per spike:
  peak contact p = largest peak-to-peak; polarity from its largest excursion (trough or peak); waveforms sign-flipped so
  that excursion is positive. Excursion time per contact = argmax within +-WIN samples of p's, parabolic sub-sample
  refinement. Contacts kept if their excursion >= AMIN x p's (and not at the window edge).
  Fit (weighted by excursion^2, no intercept, kept contacts other than p):  dt_c = k_r * |r_c - r_p| + k_y * (y_c - y_p)
  k_r: how much later the excursion arrives per um away from the peak contact (samples / 100 um);
  k_y: extra delay per um up the shank (away from the tip; samples / 100 um).
Per unit-half: median over spikes (`spk`), and the same fit on the half's mean waveform per probe channel (`mean`,
channels seen in >= N_HALF / 5 spikes). Both are label-free; which one enters the matcher is chosen on within-day
half-to-half reliability on the train shanks only.
Writes runs/f31_timing/delay.npz: per session (table order) dly_{spk,mean}_{r,y}{0,1}, n_ok{0,1}.
Usage: python code/f31_timing.py --stage delay
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, "code")
import f25_triangles as F25  # noqa: E402

ROOT = "/scratch/tjv235/lab_research/fall_2026/ICLR_push"
OUT = "runs/f31_timing"
SESS = [0, 1, 3, 4]
N_HALF, WIN, AMIN, SEED = 100, 12, 0.25, 0


def excursion_times(Z, t0):
    """Z (n, C, T) sign-flipped so the event is positive; t0 (n,) peak-contact time. -> times (n, C), amps (n, C), ok."""
    n, C, T = Z.shape
    lo = np.clip(t0 - WIN, 1, T - 2)
    idx = lo[:, None] + np.arange(2 * WIN + 1)[None]                     # (n, W)
    idx = np.clip(idx, 1, T - 2)
    seg = np.take_along_axis(Z, np.broadcast_to(idx[:, None, :], (n, C, idx.shape[1])), axis=2)
    j = seg.argmax(-1)                                                     # (n, C)
    t = np.take_along_axis(np.broadcast_to(idx[:, None, :], seg.shape), j[..., None], -1)[..., 0]
    a = np.take_along_axis(Z, t[..., None], -1)[..., 0]
    am, ap = (np.take_along_axis(Z, (t + s)[..., None], -1)[..., 0] for s in (-1, 1))
    den = am - 2 * a + ap
    dlt = np.where(den < 0, 0.5 * (am - ap) / np.where(den < 0, den, -1), 0.0)
    edge = (j == 0) | (j == seg.shape[-1] - 1)
    return t + np.clip(dlt, -0.5, 0.5), a, ~edge


def delay_fit(Y, xy):
    """Y (n, C, T) uV, xy (n, C, 2) contact positions (NaN = unseen). -> k_r, k_y (n,) in samples / 100 um."""
    Yf = np.nan_to_num(Y)
    ptp = np.ptp(Yf, -1); ptp[np.isnan(xy[..., 0])] = -1
    p = ptp.argmax(1); n = len(Y); ar = np.arange(n)
    w = Yf[ar, p]
    sgn = np.where(np.abs(w.min(1)) >= np.abs(w.max(1)), -1.0, 1.0)
    Z = Yf * sgn[:, None, None]
    t0 = Z[ar, p].argmax(1)
    t, a, ok = excursion_times(Z, t0)
    ok &= (a >= AMIN * a[ar, p][:, None]) & ~np.isnan(xy[..., 0])
    ok[ar, p] = False
    dt = t - t[ar, p][:, None]
    d = np.linalg.norm(np.nan_to_num(xy) - xy[ar, p][:, None], axis=-1)
    dy = np.nan_to_num(xy[..., 1]) - xy[ar, p, 1][:, None]
    W = np.where(ok, a ** 2, 0.0)
    s_dd, s_dy, s_yy = (W * d * d).sum(1), (W * d * dy).sum(1), (W * dy * dy).sum(1)
    b_d, b_y = (W * d * dt).sum(1), (W * dy * dt).sum(1)
    det = s_dd * s_yy - s_dy ** 2
    good = (ok.sum(1) >= 3) & (det > 1e-9 * np.maximum(s_dd * s_yy, 1e-12))
    kr = np.where(good, (b_d * s_yy - b_y * s_dy) / np.where(good, det, 1), np.nan)
    ky = np.where(good, (b_y * s_dd - b_d * s_dy) / np.where(good, det, 1), np.nan)
    return 100 * kr, 100 * ky


def stage_delay():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    sys.path.insert(0, f"{ROOT}/kilosort/ks_localization/code")
    sys.path.insert(0, "code")
    import ksfrozen_pooled_data as KP
    from l2_data import read
    TB, _ = F25.load_tables()
    A_ = KP.ANIMALS["AL032"]
    names = [A_["sessions"][s] for s in SESS]
    rec = KP.load_ksfrozen_pooled(sessions=names, mode="bandpass_cmr", good_units_only=False, animal="AL032")
    loc = np.asarray(rec.channel_locations, np.float64)
    print(f"loaded {len(rec.cluster_id):,} spikes ({time.time() - t0:.0f}s)", flush=True)
    out = {}
    for si, (s, T) in enumerate(zip(SESS, TB)):
        rows_s = np.flatnonzero(rec.session_idx == si)
        rows_s = rows_s[np.argsort(rec.spike_times[rows_s], kind="stable")]
        cl = rec.cluster_id[rows_s]
        o = np.argsort(cl, kind="stable"); cls, st = np.unique(cl[o], return_index=True)
        groups = np.split(rows_s[o], st[1:])
        G = dict(zip(cls.tolist(), groups))
        picks, owner = [], []
        for ui, u in enumerate(T["unit"]):
            r = G[int(u)]                                                  # time-ordered (stable sort)
            h = len(r) // 2
            for hh, pr in enumerate((r[:h], r[h:])):
                q = np.sort(rng.permutation(pr)[:N_HALF]); picks.append(q); owner.append(np.full(len(q), 2 * ui + hh))
        rows, own = np.concatenate(picks), np.concatenate(owner)
        Y = read(rec, rows)
        nb = rec.channel_lookup[rec.spike_channels[rows]]
        xy = loc[nb]
        kr, ky = delay_fit(Y, xy)
        nU = len(T["unit"])
        res = {f"dly_spk_{c}{h}": np.full(nU, np.nan) for c in "ry" for h in (0, 1)}
        res.update({f"dly_mean_{c}{h}": np.full(nU, np.nan) for c in "ry" for h in (0, 1)})
        res.update({f"n_ok{h}": np.zeros(nU, int) for h in (0, 1)})
        C = loc.shape[0]
        for g in range(2 * nU):
            m = own == g; ui, hh = divmod(g, 2)
            v = np.isfinite(kr[m])
            res[f"n_ok{hh}"][ui] = int(v.sum())
            if v.sum() >= 5:
                res[f"dly_spk_r{hh}"][ui] = float(np.median(kr[m][v])); res[f"dly_spk_y{hh}"][ui] = float(np.median(ky[m][v]))
            S = np.zeros((C, Y.shape[-1])); cnt = np.zeros(C)
            np.add.at(S, nb[m].ravel(), Y[m].reshape(-1, Y.shape[-1])); np.add.at(cnt, nb[m].ravel(), 1)
            ch = np.flatnonzero(cnt >= max(1, m.sum() // 5))
            if len(ch) >= 4:
                a, b = delay_fit((S[ch] / cnt[ch, None])[None], loc[ch][None])
                res[f"dly_mean_r{hh}"][ui], res[f"dly_mean_y{hh}"][ui] = a[0], b[0]
        out[str(s)] = res
        ok = np.isfinite(res["dly_spk_r0"]) & np.isfinite(res["dly_spk_r1"])
        print(f"session {s}: {nU} units, {len(rows):,} spikes, per-spike fit ok {np.isfinite(kr).mean():.2f}, "
              f"units with both halves {ok.mean():.2f}; median k_r {np.nanmedian(res['dly_spk_r0']):.2f}, "
              f"k_y {np.nanmedian(res['dly_spk_y0']):.2f} samples/100 um ({time.time() - t0:.0f}s)", flush=True)
    os.makedirs(OUT, exist_ok=True)
    np.savez(f"{OUT}/delay.npz", **{f"{s}|{k}": v for s, r in out.items() for k, v in r.items()})
    print(f"-> {OUT}/delay.npz ({time.time() - t0:.0f}s)")


DELAY_VARIANT = "mean"          # chosen before any matching result: between/within ratio (train shanks, all units)
                                # mean 3.55 / 5.22 (r / y) vs spk 2.95 / 3.53


def add_clues(TB, which):
    """Attach the timing clues to the unit tables (in place) and register them as scalar features (f21_proxy.FEATS /
    SCAL are shared list objects, so every F2 module sees them). Missing half -> the other half; both missing -> the
    session-shank median (contributes ~nothing)."""
    import f21_proxy as F21
    src = {}
    if "delay" in which:
        z = np.load(f"{OUT}/delay.npz")
        src.update({"dly_r": lambda s, h: z[f"{s}|dly_{DELAY_VARIANT}_r{h}"],
                    "dly_y": lambda s, h: z[f"{s}|dly_{DELAY_VARIANT}_y{h}"]})
    if "wdecay" in which:                                              # F3.10 waveform decay (f310_wdecay.py)
        zw = np.load(f"{OUT}/wdecay.npz")
        src["wdec"] = lambda s, h, zw=zw: zw[f"{s}|wdec{h}"]
    for grp in ("lag", "decay"):
        if grp in which:
            zl = np.load(f"{OUT}/slt.npz")
            for f in SLT_GROUPS[grp]:
                src[f] = lambda s, h, f=f, zl=zl: zl[f"{s}|{f}{h}"]
    for s, T in zip(SESS, TB):
        for f, get in src.items():
            v0, v1 = np.array(get(s, 0), float), np.array(get(s, 1), float)
            v0 = np.where(np.isnan(v0), v1, v0); v1 = np.where(np.isnan(v1), v0, v1)
            for k in np.unique(T["shank"]):
                m = T["shank"] == k
                med = np.nanmedian(np.r_[v0[m], v1[m]])
                v0[m & np.isnan(v0)] = med; v1[m & np.isnan(v1)] = med
            T[f"{f}0"], T[f"{f}1"] = v0, v1
    for f in src:
        if f not in F21.FEATS:
            F21.FEATS.append(f); F21.SCAL.append(f)
    return list(src)


NEAR_UM = 30.0                  # --neg near: negatives only from other units within this depth (hard negatives)
SLT_GROUPS = {"lag": ["lag_dom", "lag_spr"], "decay": ["dec_lam", "dec_z"]}
SLT_TAG = "nnv4_nn4_al032_frozen"      # the submitted network (continuous per-source lags)
SLT_ROOT = f"{ROOT}/al032_NN/runs/ksfrozen_al032_12sess_bandpass_cmr_good_shankall"
SLT_JOIN = f"{ROOT}/kilosort/ks_localization/runs_multipole_fit/ksfrozen_al032_12sess_bandpass_cmr_good_shankall/" \
           "ksjoin_uo_exp_M16_R4_s10_P2c35.npz"
SLT_DICT = f"{ROOT}/code_reconstruction_thiago/repo/spikelocalizationtensor/zncc/runs/lattice/" \
           "codebook_lrn512_ksfrozen_al032_12sess_shankall_good_exp_M8_kmeans_mpfix.pt"


def stage_slt():
    """Per-spike SLT decomposition (submitted NN4 network; R = 4 sources, each site n, atom q, lag tau, amplitude a;
    Kilosort-good units only) -> per unit-half medians (lag) / means (decay: per-site values are discrete) of
      lag_dom   lag of the largest-amplitude source (samples; positive = atom later)
      lag_spr   amplitude-weighted SD of the active sources' lags (samples; 0 for one source): the delay between
                sources inside one spike
      dec_lam   log decay length of the dominant source's site (footprint exp(-d / lambda), um)
      dec_z     distance of the dominant source from the probe plane (um)
    Halves = first / second half of the unit's spikes in time order (same split as the unit tables). MUA: NaN."""
    import glob
    import torch
    t0 = time.time()
    J = np.load(SLT_JOIN)
    sidx, clu = J["session_idx"], J["cluster_id"]
    lam_site = np.asarray(torch.load(SLT_DICT, map_location="cpu", weights_only=False)["site_sigma"], np.float64)
    TB, _ = F25.load_tables()
    acc = {k: [] for k in ("row", "lag_dom", "lag_spr", "dec_lam", "dec_z")}
    for f in sorted(glob.glob(f"{SLT_ROOT}/parts_{SLT_TAG}/mpart_{SLT_TAG}_*of012.npz")):
        z = np.load(f)
        row = z["spike_index"]
        m = np.isin(sidx[row], SESS)
        if not m.any():
            continue
        amp = z["source_amp"][m].astype(np.float64); lag = z["source_shift_float"][m].astype(np.float64)
        site = z["source_index"][m]; pos = z["source_pos"][m]
        act = amp > 0
        dom = np.where(act, amp, -1).argmax(1); ar = np.arange(len(dom))
        w = np.where(act, amp, 0.0); ws = w.sum(1)
        mu = (w * lag).sum(1) / np.maximum(ws, 1e-12)
        acc["row"].append(row[m]); acc["lag_dom"].append(lag[ar, dom])
        acc["lag_spr"].append(np.sqrt((w * (lag - mu[:, None]) ** 2).sum(1) / np.maximum(ws, 1e-12)))
        acc["dec_lam"].append(np.log(lam_site[np.maximum(site[ar, dom], 0)]))
        acc["dec_z"].append(pos[ar, dom, 2].astype(np.float64))
        print(f"{os.path.basename(f)}: {m.sum():,} spikes ({time.time() - t0:.0f}s)", flush=True)
    A = {k: np.concatenate(v) for k, v in acc.items()}
    o = np.argsort(A["row"]); A = {k: v[o] for k, v in A.items()}       # pooled rows are time-ordered per session
    out = {}
    for s, T in zip(SESS, TB):
        ms = sidx[A["row"]] == s
        cl = clu[A["row"][ms]]
        oo = np.argsort(cl, kind="stable"); u_, st = np.unique(cl[oo], return_index=True)
        G = dict(zip(u_.tolist(), np.split(np.flatnonzero(ms)[oo], st[1:])))
        nU = len(T["unit"])
        for f in ("lag_dom", "lag_spr", "dec_lam", "dec_z"):
            for h in (0, 1):
                out[f"{s}|{f}{h}"] = np.full(nU, np.nan)
        n_hit = 0
        for ui, u in enumerate(T["unit"]):
            r = G.get(int(u))
            if r is None or T["quality"][ui] != "good":
                continue
            n_hit += 1; hh = len(r) // 2
            for h, rr in enumerate((r[:hh], r[hh:])):
                for f in ("lag_dom", "lag_spr", "dec_lam", "dec_z"):
                    agg = np.mean if f.startswith("dec_") else np.median   # dec_*: discrete site values -> the
                    out[f"{s}|{f}{h}"][ui] = float(agg(A[f][rr]))           # median ties between halves (noise 0)
        print(f"session {s}: {n_hit} of {(T['quality'] == 'good').sum()} good units joined; medians "
              + ", ".join(f"{f} {np.nanmedian(out[f'{s}|{f}0']):.2f}" for f in ("lag_dom", "lag_spr", "dec_lam", "dec_z")),
              flush=True)
    np.savez(f"{OUT}/slt.npz", **out)
    print(f"-> {OUT}/slt.npz ({time.time() - t0:.0f}s)")


def good_only(TB):
    """unit tables restricted to Kilosort-good units (the SLT outputs exist only for those)."""
    out = []
    for T in TB:
        m = T["quality"] == "good"
        out.append({k: (v[m] if isinstance(v, np.ndarray) and len(v) == len(m) else v) for k, v in T.items()})
    return out


def stage_eval(arms, neg="all", pool="all", tag=""):
    """Refit the non-negative halves model per arm (train shanks 1-2, sessions 0/1/3, as F2.4) and evaluate on the test
    shanks like F2.11 / F2.12: within-day hit and every-partner-removed false rate at the median delta*, and the
    cross-day headline at mutual + m1 + delta*(null <= 5%). Trackers and consensus are evaluation only."""
    import contextlib
    import json
    import pandas as pd
    import f21_proxy as F21
    import f27_dredge as F27
    import f29_headline as F29
    from f21_proxy import TEST, TRAIN, half, raw_dist, zfeat
    from f24_selfrange import decide
    from f212_selftrain import fit_nonneg, pair_blocks, null_delta, self_scores
    t0 = time.time()
    F27.OUT = json.load(open("runs/f28_dredge_tune/DEFAULT.json"))["dir"]
    TB, _ = F25.load_tables()
    base = list(F21.FEATS)
    add_clues(TB, {c for _, add in arms.values() for c in add})
    if pool == "good":
        TB = good_only(TB)
    FE = F21.FEATS
    GROUP = {"delay": ["dly_r", "dly_y"], **SLT_GROUPS}
    # noise scales and the halves training set exactly as F2.4 (train shanks, sessions 0/1/3)
    pos, negs = [], []
    for T in TB[:3]:
        for k in TRAIN:
            m = np.flatnonzero(T["shank"] == k)
            D = raw_dist(half(T, 0, m), half(T, 1, m)); ii = np.eye(len(m), dtype=bool)
            nm = ~ii if neg == "all" else ~ii & (np.abs(D[..., FE.index("depth")]) < NEAR_UM)
            pos.append(D[ii]); negs.append(D[nm])
    Pd, Nd = np.concatenate(pos), np.concatenate(negs)
    scale = {f: (float(np.median(Pd[:, j])) if f in ("raw", "l1sc") else
                 float(1.4826 * np.median(np.abs(Pd[:, j] - np.median(Pd[:, j])))) + 1e-6) for j, f in enumerate(FE)}
    X = np.r_[zfeat(Pd, scale), zfeat(Nd, scale)]; y = np.r_[np.ones(len(Pd)), np.zeros(len(Nd))]
    out = f"{OUT}/eval" + ("" if neg == "all" else f"_{neg}") + ("" if pool == "all" else f"_{pool}") + tag
    os.makedirs(out, exist_ok=True)
    W, H_all, WD, AUC = [], [], [], []
    for name, (drop, add) in arms.items():
        cols = [FE.index(f) for f in base if f not in drop] + [FE.index(f) for g in add for f in GROUP[g]]
        w_, b = fit_nonneg(X[:, cols], y)
        w = np.zeros(len(FE)); w[cols] = w_
        score = lambda D, w=w, b=b: b - zfeat(D, scale).reshape(-1, len(FE)).dot(w).reshape(D.shape[:2])  # noqa: E731
        W.append(dict(arm=name, intercept=b, **{f: w[j] for j, f in enumerate(FE)}))
        SELF = self_scores(TB, score)
        tb = pair_blocks(TB, score, SELF, TEST)
        dstar = {p: null_delta(bl, score) for p, bl in tb.items()}
        F25.load_tables = lambda TB=TB, score=score: (TB, score)
        F25.RULES = {"mutual + m1": (None, 1.0, True),
                     "null ≤5%": (lambda sa, sb, d=dstar: (None if np.isinf(d[(sa, sb)]) else d[(sa, sb)]), 1.0, True)}
        with open(f"{out}/{name}_headline.log", "w") as fh, contextlib.redirect_stdout(fh):
            H, _, _ = F29.main(out=f"{out}/{name}")
        H_all.append(H.assign(arm=name, delta=[dstar[tuple(map(int, p.split("->")))] for p in H.pair]))
        dmed = float(np.median(list(dstar.values())))
        for si, T in enumerate(TB):
            hit, fal = [], []
            for k in TEST:
                m = np.flatnonzero(T["shank"] == k)
                S = score(raw_dist(half(T, 0, m), half(T, 1, m))); s = np.diag(S).copy()
                bb, ok = decide(S, s, s, dmed, 1.0, True); hit += list(ok & (bb == np.arange(len(S))))
                Sn = S.copy(); np.fill_diagonal(Sn, -np.inf); fal += list(decide(Sn, s, s, dmed, 1.0, True)[1])
            WD.append(dict(arm=name, session=SESS[si], delta=dmed, hit=np.mean(hit), false_all_gone=np.mean(fal)))
        # consensus pair vs its best wrong candidate (partner removed), AUC per session pair (evaluation only)
        E2 = pd.read_csv("runs/e2_crossday/pairs.csv")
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
            AUC.append(dict(arm=name, pair=f"{sa}->{sb}", n=len(tp), auc=float((tp[:, None] > fp[None]).mean()
                                                                                + 0.5 * (tp[:, None] == fp[None]).mean())))
        print(f"{name}: fitted + evaluated ({time.time() - t0:.0f}s)", flush=True)
    Wd = pd.DataFrame(W); Wd.to_csv(f"{out}/weights.csv", index=False)
    H = pd.concat(H_all); H["gg_backed"] = H.gg_either / H.n_good_good; H.to_csv(f"{out}/headline.csv", index=False)
    WDd = pd.DataFrame(WD); WDd.to_csv(f"{out}/within_day.csv", index=False)
    A = pd.DataFrame(AUC); A.to_csv(f"{out}/consensus_auc.csv", index=False)
    json.dump(dict(arms=arms, pool=pool, neg=neg, near_um=NEAR_UM, delay_variant=DELAY_VARIANT, scale=scale, seconds=time.time() - t0),
              open(f"{out}/config.json", "w"), indent=1)
    pd.set_option("display.width", 250)
    print("\nweights:\n" + Wd.round(4).to_string(index=False))
    h = H[H.rule == "null ≤5%"]
    for col in ("delta", "good_A_to_good", "gg_backed", "cover_pydant", "cover_unitmatch", "recall"):
        print(f"\n{col} (null ≤5%):\n" + h.pivot(index="pair", columns="arm", values=col)[list(arms)].round(3).to_string())
    print("\nconsensus vs best wrong, AUC:\n" + A.pivot(index="pair", columns="arm", values="auc")[list(arms)].round(3).to_string())
    print("\nwithin day (test shanks, median delta*):\n" + WDd.pivot(index="session", columns="arm",
                                                                     values=["hit", "false_all_gone"]).round(3).to_string())
    # compact per-arm summary (one day + 25 d = 0->1, 3->4; stretch = the other four pairs)
    near = {"0->1", "3->4"}
    h = H[H.rule == "null ≤5%"]
    rows = []
    for name in arms:
        q = h[h.arm == name]; qa = A[A.arm == name]; wd = WDd[WDd.arm == name]
        rows.append(dict(arm=name, wd_hit=wd.hit.mean(), wd_false=wd.false_all_gone.mean(),
                         gg_near=int(q[q.pair.isin(near)].good_A_to_good.sum()), gg_stretch=int(q[~q.pair.isin(near)].good_A_to_good.sum()),
                         backed_near=q[q.pair.isin(near)].gg_either.sum() / q[q.pair.isin(near)].n_good_good.sum(),
                         backed_stretch=q[~q.pair.isin(near)].gg_either.sum() / q[~q.pair.isin(near)].n_good_good.sum(),
                         recall_near=q[q.pair.isin(near)].recall.mean(), recall_stretch=q[~q.pair.isin(near)].recall.mean(),
                         auc_near=qa[qa.pair.isin(near)].auc.mean(), auc_stretch=qa[~qa.pair.isin(near)].auc.mean()))
    SM = pd.DataFrame(rows); SM.to_csv(f"{out}/summary.csv", index=False)
    print("\nsummary (null ≤5%):\n" + SM.round(3).to_string(index=False))
    print(f"done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["delay", "slt", "eval", "swap"], required=True)
    ap.add_argument("--arms", default="base,delay", help="eval: comma list of base, delay, lag, decay, both, all")
    ap.add_argument("--neg", default="all", choices=["all", "near"], help="halves negatives: every other unit, or only those within NEAR_UM in depth")
    ap.add_argument("--pool", default="all", choices=["all", "good"], help="unit pool: good + MUA, or Kilosort-good only")
    a = ap.parse_args()
    ARMS = {"base": ((), ()), "delay": ((), ("delay",)), "lag": ((), ("lag",)), "decay": ((), ("decay",)),
            "both": ((), ("delay", "lag")), "all": ((), ("delay", "lag", "decay"))}
    if a.stage == "delay":
        stage_delay()
    elif a.stage == "slt":
        stage_slt()
    elif a.stage == "eval":
        stage_eval({k: ARMS[k] for k in a.arms.split(",")}, a.neg, a.pool)
    else:                                                                  # swap: drop one clue x add one group
        grid = {}
        for d in (None, "l1sc", "depth", "x", "lamp", "lrate"):
            for g in (None, "delay", "lag", "decay"):
                grid[f"-{d or 'none'} +{g or 'none'}"] = ((d,) if d else (), (g,) if g else ())
        stage_eval(grid, a.neg, a.pool, tag="_swap")
