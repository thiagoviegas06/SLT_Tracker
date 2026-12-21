"""Score the trackers on the relabelled test of the extra datasets (as HalfSession_GT/code/rl_score5.py).

Every unit has a partner: the same whole-recording unit in part 2. Units = relabel/trackers/units/<rec>.csv, the same
for every method. Per part-1 unit: correct = matched to its own part-2 copy; wrong = each other part-2 unit it is
matched to. recall = correct / units, accuracy = correct / (correct + wrong) (= matches made).
MEArec is reported twice: 'all' units, and 'truth-clean' units only (whole-recording unit = one simulated neuron,
purity >= 0.8, completeness >= 0.5 in both parts; xd_relabel.py units), so Kilosort's split units do not count.
Methods: UnitMatch [+ SLT = um_add] (top-1, symmetrised MatchProb > 0.5), pyDANT [+ SLT = dant_slt] (shared IdxCluster),
         ours (accepted mutual best; ours_slt* = SLT network atom histogram as the codebook clue).
usage: python xd_score_relabel.py  -> relabel/trackers/results/per_rec.csv, summary.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import xd_config as C  # noqa: E402
import xd_relabel as XR  # noqa: E402

TR = XR.TRR
METHODS = ["UnitMatch", "pyDANT", "Ours (SLT codebook)", "Ours, no margin rule", "Ours, no range rule (margin kept)",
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


def ours(rec, sub="ours"):
    R = pd.read_csv(TR / "runs" / sub / f"{rec}.csv"); R = R[R.accepted]
    return set(zip(R.h1_unit.tolist(), R.best_h2.tolist()))


GET = dict(zip(METHODS, (um, dant, ours, lambda r: ours(r, "ours_nomargin"),
                         lambda r: ours(r, "ours_norange"), lambda r: ours(r, "ours_cb"),
                         lambda r: ours(r, "ours_norange_cb"), lambda r: ours(r, "ours_km"),
                         lambda r: ours(r, "ours_norange_km"), lambda r: um(r, "add"),
                         lambda r: dant(r, "slt"), lambda r: ours(r, "ours_slt"),
                         lambda r: ours(r, "ours_norange_slt"), lambda r: ours(r, "ours_dredge_rigid"),
                         lambda r: ours(r, "ours_norange_dredge_rigid"), lambda r: ours(r, "ours_slt_dredge_rigid"),
                         lambda r: ours(r, "ours_norange_slt_dredge_rigid"),
                         lambda r: um(r, "dum_none"), lambda r: um(r, "dum_add"), lambda r: um(r, "dum6_none"), lambda r: um(r, "dum6_add"),
                         lambda r: ours(r, "ours_frag_dredge_rigid"), lambda r: ours(r, "ours_frag_slt_dredge_rigid"))))


def main():
    rows = []
    for rec in XR.recs():
        U = pd.read_csv(XR.RL / "units" / f"{rec}.csv")
        subsets = {"all": set(U.cluster_id)}
        if "truth_clean" in U:
            subsets["truth-clean"] = set(U.cluster_id[U.truth_clean])
        for m in METHODS:
            try:
                pred = GET[m](rec)
            except FileNotFoundError as e:
                print(f"[score] {m} {rec}: missing {e.filename}"); continue
            for sname, units in subsets.items():
                p = [(a, b) for a, b in pred if a in units]
                c = sum(a == b for a, b in p); w = len(p) - c
                rows.append(dict(dataset="MEArec" if rec.startswith("mearec") else "extra-motion", rec=rec, units=sname,
                                 method=m, true_pairs=len(units), matches=len(p), correct=c, wrong=w))
    D = pd.DataFrame(rows)
    D["recall"] = (D.correct / D.true_pairs).round(4); D["accuracy"] = (D.correct / D.matches).round(4)
    (TR / "results").mkdir(parents=True, exist_ok=True)
    D.to_csv(TR / "results" / "per_rec.csv", index=False)
    S = D.groupby(["dataset", "units", "method"], sort=False)[["true_pairs", "matches", "correct", "wrong"]].sum()
    S["recs"] = D.groupby(["dataset", "units", "method"], sort=False).size()
    S["recall"] = (S.correct / S.true_pairs).round(3); S["accuracy"] = (S.correct / S.matches).round(3)
    S.to_csv(TR / "results" / "summary.csv")
    pd.set_option("display.width", 200)
    print(S.to_string())


if __name__ == "__main__":
    main()
