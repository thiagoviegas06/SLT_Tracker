"""Build the scorecard's AL032 CSVs (dashboard datasets `resort`, `relabel`) from the scorers' per-day files.

resort  <- trackers/results/per_day.csv (hs_score.py, UnitMatch top-1), 11 days
relabel <- relabel/results/five_methods_per_day.csv (rl_score5.py), 12 days
Session notes are copied from the current scorecard CSVs (--notes-from).
usage: python al_scorecard_csv.py <old_resort.csv> <old_relabel.csv> <out_resort.csv> <out_relabel.csv>
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NAME = {"ours": "Ours (SLT codebook)", "Ours": "Ours (SLT codebook)"}


def main(old_rs, old_rl, out_rs, out_rl):
    note_rs = pd.read_csv(old_rs).fillna("").groupby("session").note.first()
    note_rl = pd.read_csv(old_rl).fillna("").groupby("session").note.first()
    D = pd.read_csv(ROOT / "trackers/results/per_day.csv")
    rs = pd.DataFrame(dict(session=D.day, note=D.day.map(note_rs).fillna(""), method=D.method.replace(NAME),
                           true_pairs=D.certain_pairs, matches_scored=D.found + D.wrong + D.no_partner_matched,
                           correct=D.found, wrong=D.wrong, no_partner_units=D.no_partner_units,
                           no_partner_matched=D.no_partner_matched))
    rs["recall"] = (rs.correct / rs.true_pairs).round(4)
    rs["accuracy"] = (rs.correct / rs.matches_scored).round(4)
    rs.to_csv(out_rs, index=False)
    L = pd.read_csv(ROOT / "relabel/results/five_methods_per_day.csv")
    rl = pd.DataFrame(dict(session=L.day, note=L.day.map(note_rl).fillna(""), method=L.method.replace(NAME),
                           true_pairs=L.units, matches=L.matches, correct=L.correct, wrong=L.wrong,
                           recall=L.recall, accuracy=L.accuracy))
    rl.to_csv(out_rl, index=False)
    print(f"{len(rs)} re-sort rows -> {out_rs}; {len(rl)} relabelled rows -> {out_rl}")


if __name__ == "__main__":
    main(*sys.argv[1:5])
