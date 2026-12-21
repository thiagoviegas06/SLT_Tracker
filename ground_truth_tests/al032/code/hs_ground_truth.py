"""Ground truth between the two half-sorts of each session, via spike coincidence with a reference sort.

For every half-sort unit (cluster with >= MIN_SPK spikes), each spike is assigned to the reference spike
nearest in time within +-TOL samples (0.5 ms); the unit's reference label is the reference unit that holds most
of its coincident spikes.
  purity       = spikes coinciding with that reference unit / all spikes of the half unit
  completeness = those spikes / the reference unit's spikes inside the same half window
A half unit is 'clean' if purity >= PUR and completeness >= COMP. A reference unit is one-to-one in a half if
exactly one clean half unit carries it (two or more = 'split' -> ambiguous, not scored).
Ground-truth positives: (h1 unit, h2 unit) carrying the same reference unit, both clean, one-to-one in both
halves. Confirmed negatives: both clean and one-to-one, different reference units. Everything else unscored.
'no_clean_partner': clean one-to-one in one half, but no clean unit carries its reference unit in the other half
(the neuron was not found there, or only inside a mixed unit). Used for the no-partner (false match) test.

Reference: 'ibl'  = iblsorter full-session sort (runs/<s>/full/sorter_output), same sorter as the halves
           'orig' = the original AL032 Kilosort sort
usage: python hs_ground_truth.py [--ref ibl|orig] [--pur 0.8] [--comp 0.5]
Outputs runs/ground_truth_<ref>/<session>_units.csv, <session>_pairs.csv and summary.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import hs_config as C  # noqa: E402

TOL = 15        # samples = 0.5 ms
MIN_SPK = 50


def load_sort(so: Path, offset: int = 0):
    st = np.load(so / "spike_times.npy").ravel().astype(np.int64) + offset
    sc = np.load(so / "spike_clusters.npy").ravel().astype(np.int64)
    o = np.argsort(st, kind="stable")
    return st[o], sc[o]


def label_half(hst, hsc, rst, rsc, win):
    """Per half unit: (ref unit, purity, completeness, n_spikes)."""
    # every (half spike, reference unit) pair with a reference spike of that unit within +-TOL, counted once
    lo = np.searchsorted(rst, hst - TOL, "left")
    hi = np.searchsorted(rst, hst + TOL, "right")
    width = int((hi - lo).max()) if len(hst) else 0
    nref = int(rsc.max()) + 1
    keys = []
    for d in range(width):
        idx = lo + d
        m = idx < hi
        keys.append(np.nonzero(m)[0].astype(np.int64) * nref + rsc[idx[m]])
    keys = np.unique(np.concatenate(keys)) if keys else np.zeros(0, np.int64)
    sp, ru = keys // nref, keys % nref
    pair = hsc[sp].astype(np.int64) * nref + ru            # (half unit, ref unit)
    pk, pc = np.unique(pair, return_counts=True)
    a, b = win
    in_win = (rst >= a) & (rst < b)
    ref_n = dict(zip(*np.unique(rsc[in_win], return_counts=True)))
    best = {}
    for k, c in zip(pk, pc):
        u, r = int(k // nref), int(k % nref)
        if c > best.get(u, (None, 0))[1]:
            best[u] = (r, int(c))
    out = {}
    for u, n in zip(*np.unique(hsc, return_counts=True)):
        if n < MIN_SPK:
            continue
        if int(u) not in best:
            out[int(u)] = (-1, 0.0, 0.0, int(n))
            continue
        r, c = best[int(u)]
        out[int(u)] = (r, c / n, min(1.0, c / max(ref_n.get(r, 1), 1)), int(n))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", choices=["ibl", "orig"], default="ibl")
    ap.add_argument("--pur", type=float, default=0.8)
    ap.add_argument("--comp", type=float, default=0.5)
    a = ap.parse_args()
    out_dir = C.RUNS / f"ground_truth_{a.ref}"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"ref": a.ref, "purity_min": a.pur, "completeness_min": a.comp, "tol_samples": TOL, "sessions": {}}
    for day in C.AL032_DAYS:
        s = f"AL032_{day}"
        try:
            if a.ref == "ibl":
                rst, rsc = load_sort(C.run_dir(s, "full") / "sorter_output")
            else:
                rst, rsc = load_sort(C.raw_paths(s)["orig_ks"])
            halves = {}
            for h in ("h1", "h2"):
                win = C.window(s, h)
                hst, hsc = load_sort(C.run_dir(s, h) / "sorter_output", offset=win[0])
                halves[h] = label_half(hst, hsc, rst, rsc, win)
        except FileNotFoundError as e:
            print(f"[gt] {s}: missing input ({e.filename}); skipped")
            continue
        clean = {h: {u: v for u, v in halves[h].items() if v[0] >= 0 and v[1] >= a.pur and v[2] >= a.comp}
                 for h in halves}
        carriers = {h: {} for h in halves}
        for h in halves:
            for u, v in clean[h].items():
                carriers[h].setdefault(v[0], []).append(u)
        one = {h: {r: us[0] for r, us in carriers[h].items() if len(us) == 1} for h in halves}
        with open(out_dir / f"{s}_units.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["half", "cluster_id", "n_spikes", "ref_unit", "purity", "completeness", "status"])
            for h in halves:
                for u, (r, p, c, n) in sorted(halves[h].items()):
                    if u not in clean[h]:
                        st = "mixed_or_fragment"
                    elif len(carriers[h][r]) > 1:
                        st = "split"
                    else:
                        other = "h2" if h == "h1" else "h1"
                        st = "paired" if r in one[other] else ("no_clean_partner" if r not in carriers[other] else "partner_split")
                    w.writerow([h, u, n, r, f"{p:.3f}", f"{c:.3f}", st])
        pos = sorted((one["h1"][r], one["h2"][r], r) for r in set(one["h1"]) & set(one["h2"]))
        with open(out_dir / f"{s}_pairs.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["h1_cluster", "h2_cluster", "ref_unit"])
            w.writerows(pos)
        n1, n2 = len(halves["h1"]), len(halves["h2"])
        summary["sessions"][s] = {
            "h1_units": n1, "h2_units": n2,
            "h1_clean_one_to_one": len(one["h1"]), "h2_clean_one_to_one": len(one["h2"]),
            "gt_pairs": len(pos),
            "h1_no_clean_partner": len(set(one["h1"]) - set(carriers["h2"])),
            "h2_no_clean_partner": len(set(one["h2"]) - set(carriers["h1"])),
            "h1_split_ref_units": sum(len(v) > 1 for v in carriers["h1"].values()),
            "h2_split_ref_units": sum(len(v) > 1 for v in carriers["h2"].values()),
        }
        print(f"[gt] {s}: {summary['sessions'][s]}")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"-> {out_dir}")


if __name__ == "__main__":
    main()
