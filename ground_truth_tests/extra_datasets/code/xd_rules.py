"""Rule sweep for our tracker's accept rules (range rule, margin rule) on the extra datasets, DREDge rigid.

Step 'dump': xd_diagnose.dump_rec again (same fit + match, DREDge rigid), now also saving the within-part score
matrices W1 / W2 -> diagnose/dump_w/<test>_<clue>/<rec>.npz. Does not touch diagnose/dump or any runs/ folder.
Check printed per recording: S equals the earlier dump's S.
AL032 is left out on purpose (held-out test for the chosen rules).
Step 'sweep': every candidate rule on every dump, scored as the scorecard does -> diagnose/rules/.
Step 'write': the chosen rules (CHOSEN) as tracker outputs for the scorers.
usage: python xd_rules.py dump | sweep | write
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import xd_diagnose as XD  # noqa: E402

XO, C = XD.XO, XD.C
OUT = C.ROOT / "diagnose" / "dump_w"


def dump():
    XD.MOTION = "rigid"
    for test, rl in XD.TESTS.items():
        XO.RELABEL_TEST = rl
        for clue, sh in XD.CLUES.items():
            XO.SLT_HIST = sh
            od = OUT / f"{test}_{clue}"; od.mkdir(parents=True, exist_ok=True)
            for rec in XD.recs(test):
                if (od / f"{rec}.npz").exists():
                    continue
                t = time.time()
                z = XD.dump_rec(rec, np.random.default_rng(0))
                old = np.load(C.ROOT / "diagnose" / "dump" / f"{test}_{clue}_dredge_rigid" / f"{rec}.npz")
                same = old["S"].shape == z["S"].shape and np.allclose(old["S"], z["S"], equal_nan=True)
                np.savez_compressed(od / f"{rec}.npz", **z)
                print(f"[rules] {test} {clue} {rec}: {z['S'].shape}, S equals earlier dump: {same}, "
                      f"{time.time() - t:.0f}s", flush=True)


# ---------------------------------------------------------------- rules
DELTAS = np.arange(-3.0, 60.01, 0.25)                     # f32_sweep.DELTAS_SWEEP without its inf
MASK_UM = 50.0


def alike(W, s, c):
    """Fragment flag, no labels: units j, k of one part look like ONE unit when their early x late score (either
    order) reaches the lower of their two own split-half scores minus c. c = None: flag nothing."""
    if c is None:
        return np.zeros(W.shape, bool)
    M = np.maximum(W, W.T) >= np.minimum(s[:, None], s[None, :]) - c
    np.fill_diagonal(M, False)
    return M


def _need(S, sa, sb, m):
    """per row: smallest delta at which (range rule, margin m, mutual) accepts it; inf = never (f32_sweep._need)."""
    r = np.arange(len(S)); best = S.argmax(1); v = S[r, best]
    second = np.sort(S, 1)[:, -2] if S.shape[1] > 1 else np.full(len(S), -np.inf)
    ok = ((v - second) >= m) & (S[:, best].argmax(0) == r) & np.isfinite(v)
    return np.where(ok, np.minimum(sa, sb[best]) - v, np.inf)


def _pick(need, alpha):
    rate = np.array([(need <= d).mean() for d in DELTAS])
    if np.isfinite(need).mean() <= alpha:
        return np.nan                                     # even an unlimited slack keeps the null rate under alpha
    ok = DELTAS[rate <= alpha]
    return float(ok.max()) if len(ok) else float(DELTAS.min())


def delta_of(z, A1, m, alpha, iy):
    """the range rule's slack from the two known-wrong controls (as hs_ours: the stricter of the two), with
    fragment-like pairs (A1) removed from the within-part control."""
    near = np.abs(z["D"][..., iy]) < MASK_UM
    need = []
    for Sn in z["Sn"]:
        s = Sn.copy(); s[near] = -np.inf
        need.append(_need(s, z["sa"], z["sb"], m))
    d_shift = _pick(np.concatenate(need), alpha)
    W = z["W1"].copy(); np.fill_diagonal(W, -np.inf); W[A1] = -np.inf
    d_within = _pick(_need(W, z["sa"], z["sa"], m), alpha)
    return np.nanmin([d_shift, d_within]) if not (np.isnan(d_shift) and np.isnan(d_within)) else np.nan, d_shift, d_within


def tau_of(z, A1, A2, alpha):
    """absolute cutoff: the (1 - alpha) quantile of each unit's best OTHER-unit within-part score (fragments out)."""
    v = []
    for W, A in ((z["W1"], A1), (z["W2"], A2)):
        W = W.copy(); np.fill_diagonal(W, -np.inf); W[A] = -np.inf
        v.append(W.max(1))
    v = np.concatenate(v); v = v[np.isfinite(v)]
    return np.quantile(v, 1 - alpha) if len(v) else -np.inf


def decide2(z, m, twoway, A1, A2, delta=None, tau=None):
    """(best column per row, accepted). Margin m against the best runner-up that is not a fragment of the winner
    (A2); twoway: the partner must also beat every other part-1 unit (fragments of this one, A1, skipped) by m."""
    S = z["S"]; r = np.arange(len(S)); best = S.argmax(1); v = S[r, best]
    Sr = S.copy(); Sr[r, best] = -np.inf; Sr[A2[best]] = -np.inf
    ok = (v - Sr.max(1)) >= m
    ok &= S[:, best].argmax(0) == r
    if twoway:
        Sc = S[:, best].T.copy(); Sc[r, r] = -np.inf; Sc[A1] = -np.inf
        ok &= (v - Sc.max(1)) >= m
    if delta is not None and not np.isnan(delta):
        ok &= v >= np.minimum(z["sa"], z["sb"][best]) - delta
    if tau is not None:
        ok &= v >= tau
    return best, ok


# ---------------------------------------------------------------- sweep
def truth(test, rec):
    """scorer for one recording: pred set -> (true pairs, found, bad), exactly as xd_score.py (re-sort; MEArec key =
    simulator truth) and xd_score_relabel.py ('all' units)."""
    import pandas as pd
    if test == "resort":
        import xd_score as XS
        pairs, n1, n2 = XS.key(rec, "truth" if rec.startswith("mearec") else "ks")

        def f(pred):
            q = XS.score(pred, pairs, n1, n2)
            return q["true_pairs"], q["found"], q["wrong"] + q["no_partner_matched"]
        return f
    units = set(pd.read_csv(XD.XR.RL / "units" / f"{rec}.csv").cluster_id)

    def g(pred):
        p = [(a, b) for a, b in pred if a in units]
        c = sum(a == b for a, b in p)
        return len(units), c, len(p) - c
    return g


def configs():
    """(name, m, twoway, c, range form, alpha). The first two are the existing rules (checks)."""
    out = [("orig", 1.0, False, None, "orig", None), ("norange", 1.0, False, None, "off", None)]
    for m in (0.25, 0.5, 1.0, 1.5, 2.0, 3.0):
        for tw in (False, True):
            for c in (None, 0.0, 1.0, 2.0):
                forms = [("off", None), ("orig", None)]
                forms += [("clean", a) for a in (0.05, 0.10, 0.20)] + [("abs", a) for a in (0.01, 0.05, 0.10, 0.20)]
                for form, a in forms:
                    out.append((f"m{m}_tw{int(tw)}_c{c}_{form}{'' if a is None else a}", m, tw, c, form, a))
    return out


def sweep():
    import pandas as pd
    iy = XD.FEATS.index("depth")
    rows, chk = [], []
    CF = configs()
    for test in XD.TESTS:
        for clue in XD.CLUES:
            for rec in XD.recs(test):
                z = dict(np.load(OUT / f"{test}_{clue}" / f"{rec}.npz"))
                sc = truth(test, rec); ua, ub = z["ua"], z["ub"]
                fam = "MEArec" if rec.startswith("mearec") else "extra-motion"
                d0, ds0, dw0 = delta_of(z, alike(z["W1"], z["sa"], None), 1.0, 0.05, iy)
                chk.append(dict(test=test, clue=clue, rec=rec, delta_saved=float(z["delta"]), delta_rebuilt=d0,
                                d_shift=ds0, d_within=dw0, dw_saved=float(z["dw"])))
                cache = {}
                for name, m, tw, c, form, a in CF:
                    if c not in cache:
                        cache[c] = (alike(z["W1"], z["sa"], c), alike(z["W2"], z["sb"], c))
                    A1, A2 = cache[c]
                    delta = tau = None
                    if form == "orig":
                        delta = float(z["delta"])
                    elif form == "clean":
                        k = ("d", c, m, a)
                        if k not in cache:
                            cache[k] = delta_of(z, A1, m, a, iy)[0]
                        delta = cache[k]
                    elif form == "abs":
                        k = ("t", c, a)
                        if k not in cache:
                            cache[k] = tau_of(z, A1, A2, a)
                        tau = cache[k]
                    best, ok = decide2(z, m, tw, A1, A2, delta, tau)
                    pred = set(zip(ua[ok].tolist(), ub[best[ok]].tolist()))
                    tp, found, bad = sc(pred)
                    rows.append(dict(cfg=name, m=m, twoway=tw, c=-1.0 if c is None else c, form=form,
                                     alpha=-1.0 if a is None else a, test=test, clue=clue, dataset=fam, rec=rec,
                                     true_pairs=tp, found=found, bad=bad))
    R = pd.DataFrame(rows); K = pd.DataFrame(chk)
    o = C.ROOT / "diagnose" / "rules"; o.mkdir(exist_ok=True)
    R.to_csv(o / "sweep_per_rec.csv", index=False); K.to_csv(o / "delta_check.csv", index=False)
    pd.set_option("display.width", 250)
    print("delta rebuilt == saved:", np.allclose(K.delta_saved, K.delta_rebuilt, equal_nan=True),
          "| within control binds:", int((K.d_within <= K.d_shift).sum()), "of", len(K))
    G = R[R.cfg.isin(["orig", "norange"])].groupby(["cfg", "clue", "test", "dataset"])[["true_pairs", "found", "bad"]].sum()
    G["recall"] = (100 * G.found / G.true_pairs).round(1); G["accuracy"] = (100 * G.found / (G.found + G.bad)).round(1)
    print(G.to_string())


# ---------------------------------------------------------------- chosen rules -> tracker outputs
CHOSEN = dict(m=1.0, c=1.0, alpha=0.2)   # 2026-11-11: fragment-aware margin + range rule with fragments out of its control


def write():
    """the chosen rules as tracker outputs in xd_ours.py's format -> runs/ours_frag{,_slt}_dredge_rigid/<rec>.csv
    (scored as 'Ours, fragment-aware rules, DREDge' / '... SLT network histogram ...' by the two scorers)."""
    import pandas as pd
    iy = XD.FEATS.index("depth"); m, c, a = CHOSEN["m"], CHOSEN["c"], CHOSEN["alpha"]
    for test, rl in XD.TESTS.items():
        base = C.ROOT / ("relabel/trackers" if rl else "trackers") / "runs"
        for clue, sh in XD.CLUES.items():
            o = base / f"ours_frag{'_slt' if sh else ''}_dredge_rigid"; o.mkdir(parents=True, exist_ok=True)
            for rec in XD.recs(test):
                z = dict(np.load(OUT / f"{test}_{clue}" / f"{rec}.npz"))
                A1, A2 = alike(z["W1"], z["sa"], c), alike(z["W2"], z["sb"], c)
                delta = delta_of(z, A1, m, a, iy)[0]
                best, ok = decide2(z, m, False, A1, A2, delta)
                pd.DataFrame(dict(rec=rec, shank=0, h1_unit=z["ua"], best_h2=z["ub"][best], accepted=ok,
                                  score=z["S"][np.arange(len(best)), best], delta=delta,
                                  h1_fragments=A1.sum(1), h2_fragments=A2.sum(1)[best])).to_csv(o / f"{rec}.csv", index=False)
            print(f"[rules] wrote {o}", flush=True)


if __name__ == "__main__":
    {"dump": dump, "sweep": sweep, "write": write}[sys.argv[1]]()
