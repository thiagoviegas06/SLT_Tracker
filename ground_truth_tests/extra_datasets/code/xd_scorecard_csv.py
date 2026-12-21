"""Build the scorecard's "New datasets" CSV (dashboard dataset `extra`) from both scorers' per_rec.csv.

Columns: dataset, test, rec, method, true_pairs, correct, wrong, no_partner_matched, note. Each recording appears under
its family ("MEArec, all" / "Extra-motion, all") and under its own dataset (MEArec no drift / 50 um drift,
extra-motion 1-3). Re-sort key: MEArec = true spikes, extra-motion = whole-recording sort.
usage: python xd_scorecard_csv.py <out.csv>
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NAME = {"UnitMatch": "UnitMatch", "pyDANT": "pyDANT", "Kilosort whole-recording": "Kilosort whole-recording",
        "Ours (SLT codebook)": "Ours, original rules", "Ours, no margin rule": "Ours, no margin rule",
        "Ours, no range rule (margin kept)": "Ours, no range rule",
        "Ours, retrained codebook, no range rule": "Ours, no range rule, retrained autoencoder",
        "Ours, k-means codebook, no range rule": "Ours, no range rule, retrained k-means",
        "UnitMatch + SLT": "UnitMatch + SLT", "pyDANT + SLT": "pyDANT + SLT",
        "Ours, SLT network histogram": "Ours, original rules + SLT network",
        "Ours, SLT network histogram, no range rule": "Ours, no range rule + SLT network",
        "Ours, no range rule, DREDge": "Ours, no range rule, DREDge",
        "Ours, SLT network histogram, no range rule, DREDge": "Ours, no range rule, DREDge + SLT network"}
MEA = {"mearec_dur600s": ("no drift", "no drift", "no collisions"),
       "mearec_dur600s_collisions": ("no drift, collisions", "no drift", "with collisions"),
       "mearec_drift50um_dur600s_drift": ("drift 50 µm", "50 µm drift", "no collisions"),
       "mearec_drift50um_dur600s_drift_collisions": ("drift 50 µm, collisions", "50 µm drift", "with collisions")}
NOTE = {"dataset1_p2": "full sort misses rest period"}


def places(rec):
    if rec in MEA:
        a, ds, b = MEA[rec]
        return [("MEArec, all", a), (f"MEArec, {ds}", b)]
    d, p = rec[len("dataset")], rec[-1]
    return [("Extra-motion, all", rec), (f"Extra-motion {d}", f"probe {p}")]


def main(out):
    rows = []
    R = pd.read_csv(ROOT / "trackers/results/per_rec.csv")
    R = R[(R.key == "truth") | (R.dataset == "extra-motion")]
    for r in R.itertuples():
        if r.method not in NAME:
            continue
        for ds, lab in places(r.rec):
            rows.append(dict(dataset=ds, test="Re-sort", rec=lab, method=NAME[r.method], true_pairs=r.true_pairs,
                             correct=r.found, wrong=r.wrong, no_partner_matched=r.no_partner_matched, note=""))
    L = pd.read_csv(ROOT / "relabel/trackers/results/per_rec.csv")
    for r in L.itertuples():
        if r.method not in NAME:
            continue
        test = "Relabelled, all units" if r.units == "all" else "Relabelled, truth-clean units"
        for i, (ds, lab) in enumerate(places(r.rec)):
            rows.append(dict(dataset=ds, test=test, rec=lab, method=NAME[r.method], true_pairs=r.true_pairs,
                             correct=r.correct, wrong=r.wrong, no_partner_matched=0, note=NOTE.get(r.rec, "")))
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"{len(rows)} rows -> {out}")


if __name__ == "__main__":
    main(sys.argv[1])
