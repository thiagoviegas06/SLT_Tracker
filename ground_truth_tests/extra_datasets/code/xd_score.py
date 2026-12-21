"""Score the trackers on the extra datasets (same metrics as HalfSession_GT/code/hs_score.py).

Answer keys (gt/, xd_gt.py), restricted to the unit set every method got (trackers/units/<rec>.csv):
  MEArec        'truth' = the simulator's spike trains (main);  'ks' = the whole-recording Kilosort sort (for
                comparison: how a Kilosort-based key, as used for AL032, differs from the truth)
  extra-motion  'ks' only (no true spikes)
Methods: UnitMatch [+ SLT = um_add] (top-1 per part-1 unit, symmetrised MatchProb > 0.5), pyDANT [+ SLT = dant_slt] (shared IdxCluster),
         Kilosort whole-recording (MEArec only: part units carrying the same whole-recording unit, xd_gt.py),
         ours (accepted mutual-best pairs, xd_ours.py).
Metrics: found / certain pairs = recall; wrong = predictions touching a certain-pair unit with the wrong partner;
         no-partner matched = no-partner units given any match; accuracy = found / (found + wrong + no-partner matched).
usage: python xd_score.py  -> trackers/results/per_rec.csv, summary.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import xd_config as C  # noqa: E402
import xd_inputs as I  # noqa: E402

TR = C.ROOT / "trackers"; GT = C.ROOT / "gt"
METHODS = ["UnitMatch", "pyDANT", "Kilosort whole-recording", "Ours (SLT codebook)", "Ours, no margin rule", "Ours, no range rule (margin kept)",
           "Ours, retrained codebook", "Ours, retrained codebook, no range rule",
           "Ours, k-means codebook", "Ours, k-means codebook, no range rule",
           "UnitMatch + SLT", "pyDANT + SLT", "Ours, SLT network histogram",
           "Ours, SLT network histogram, no range rule",
           "Ours (SLT codebook), DREDge", "Ours, no range rule, DREDge",
           "Ours, SLT network histogram, DREDge", "Ours, SLT network histogram, no range rule, DREDge",
           "DeepUnitMatch", "DeepUnitMatch + SLT", "DeepUnitMatch, held-out model", "DeepUnitMatch, held-out model + SLT",
           "Ours, fragment-aware rules, DREDge", "Ours, SLT network histogram, fragment-aware rules, DREDge"]


def um(rec, mode="none"):
    d = TR / "runs" / (mode if mode.startswith("dum") else f"um_{mode}") / rec   # dum*: DeepUnitMatch_GT/code/dum_run.py
    P = np.load(d / "MatchProb.npy"); P = (P + P.T) / 2
    z = np.load(d / "UniqueIDs.npz"); sid, oid = z["session_id"].ravel(), z["original_ids"].ravel()
    a, b = np.flatnonzero(sid == 0), np.flatnonzero(sid == 1)
    Q = P[np.ix_(a, b)]; j = Q.argmax(1); keep = Q[np.arange(len(a)), j] > 0.5
    return set(zip(oid[a[keep]].tolist(), oid[b[j[keep]]].tolist()))


def dant(rec, arm="plain"):
    U = pd.read_csv(TR / "dant_input" / rec / "units.csv")
    U["cl"] = np.load(TR / "runs" / f"dant_{arm}" / rec / "IdxCluster.npy").ravel().astype(int)[U.dant_index]
    U = U[U.cl != -1]
    m = U[U.half == "h1"].merge(U[U.half == "h2"], on="cl")
    return set(zip(m.cluster_id_x.tolist(), m.cluster_id_y.tolist()))


def ks(rec):
    if not rec.startswith("mearec"):
        raise FileNotFoundError("n/a: the whole-recording sort is this dataset's answer key")
    B = pd.read_csv(GT / f"{rec}_ks_baseline.csv")
    return set(zip(B.h1_unit.tolist(), B.h2_unit.tolist()))


def ours(rec, sub="ours"):
    R = pd.read_csv(TR / "runs" / sub / f"{rec}.csv"); R = R[R.accepted]
    return set(zip(R.h1_unit.tolist(), R.best_h2.tolist()))


GET = dict(zip(METHODS, (um, dant, ks, ours, lambda r: ours(r, "ours_nomargin"),
                         lambda r: ours(r, "ours_norange"), lambda r: ours(r, "ours_cb"),
                         lambda r: ours(r, "ours_norange_cb"), lambda r: ours(r, "ours_km"),
                         lambda r: ours(r, "ours_norange_km"), lambda r: um(r, "add"),
                         lambda r: dant(r, "slt"), lambda r: ours(r, "ours_slt"),
                         lambda r: ours(r, "ours_norange_slt"), lambda r: ours(r, "ours_dredge_rigid"),
                         lambda r: ours(r, "ours_norange_dredge_rigid"), lambda r: ours(r, "ours_slt_dredge_rigid"),
                         lambda r: ours(r, "ours_norange_slt_dredge_rigid"),
                         lambda r: um(r, "dum_none"), lambda r: um(r, "dum_add"), lambda r: um(r, "dum6_none"), lambda r: um(r, "dum6_add"),
                         lambda r: ours(r, "ours_frag_dredge_rigid"), lambda r: ours(r, "ours_frag_slt_dredge_rigid"))))


def key(rec, name):
    U = pd.read_csv(TR / "units" / f"{rec}.csv")
    in1, in2 = set(U.cluster_id[U.half == "h1"]), set(U.cluster_id[U.half == "h2"])
    parts = list(dict.fromkeys(U.part))
    p = pd.read_csv(GT / f"{rec}_{name}_pairs.csv")
    pairs = {(a, b) for a, b in zip(p.h1_cluster, p.h2_cluster) if a in in1 and b in in2}
    n = pd.read_csv(GT / f"{rec}_{name}_nopartner.csv")
    nop1 = {c for q, c in zip(n.part, n.cluster_id) if q == parts[0] and c in in1}
    nop2 = {c for q, c in zip(n.part, n.cluster_id) if q == parts[1] and c in in2}
    return pairs, nop1, nop2


def score(pred, pairs, nop1, nop2):
    t1 = {a: b for a, b in pairs}; t2 = {b: a for a, b in pairs}
    found = len(pred & pairs)
    wrong = sum(1 for a, b in pred if (a, b) not in pairs and (a in t1 or b in t2))
    nh = len({a for a, _ in pred if a in nop1}) + len({b for _, b in pred if b in nop2})
    return dict(true_pairs=len(pairs), found=found, wrong=wrong, no_partner_units=len(nop1) + len(nop2),
                no_partner_matched=nh, matches_made=len(pred))


def main():
    rows = []
    for rec in I.recs():
        keys = ["truth", "ks"] if rec.startswith("mearec") else ["ks"]
        for kname in keys:
            pairs, n1, n2 = key(rec, kname)
            for m in METHODS:
                try:
                    pred = GET[m](rec)
                except FileNotFoundError as e:
                    if m != "Kilosort whole-recording" or rec.startswith("mearec"):
                        print(f"[score] {m} {rec}: missing {e.filename or e}")
                    continue
                rows.append(dict(dataset="MEArec" if rec.startswith("mearec") else "extra-motion", rec=rec,
                                 key=kname, method=m, **score(pred, pairs, n1, n2)))
    D = pd.DataFrame(rows)
    D["recall"] = (D.found / D.true_pairs).round(4)
    D["accuracy"] = (D.found / (D.found + D.wrong + D.no_partner_matched)).round(4)
    (TR / "results").mkdir(exist_ok=True)
    D.to_csv(TR / "results" / "per_rec.csv", index=False)
    S = D.groupby(["dataset", "key", "method"], sort=False)[["true_pairs", "found", "wrong", "no_partner_units",
                                                             "no_partner_matched", "matches_made"]].sum()
    S["recs"] = D.groupby(["dataset", "key", "method"], sort=False).size()
    S["recall"] = (S.found / S.true_pairs).round(3)
    S["accuracy"] = (S.found / (S.found + S.wrong + S.no_partner_matched)).round(3)
    S.to_csv(TR / "results" / "summary.csv")
    pd.set_option("display.width", 220)
    print(S.to_string())


if __name__ == "__main__":
    main()
