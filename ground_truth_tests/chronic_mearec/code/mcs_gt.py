"""Answer key for the cross-day tracker test on the chronic MEArec sets (2026-11-18).

Each day is sorted on its own (mcs_sort). Per day, every sorted unit is labelled against the simulator's true spike
trains by spike coincidence (+-15 samples, HalfSession_GT/code/hs_ground_truth.label_half, after removing the day's
constant Kilosort-vs-simulator lag), the same rule as ExtraDatasets_GT/code/xd_gt.py:
  clean      = purity >= 0.8 and completeness >= 0.5
  one-to-one = clean, and the only clean unit of its true neuron that day
The true neurons are the same on every day of a set (neuron_id), so for every day pair (a, b):
  pair       = the one-to-one units of the same neuron on day a and day b
  no-partner = a one-to-one unit (on a or b) whose neuron has no clean unit on the other day
Unit filter (from the sort only, fixed before scoring; xd_gt.qc, NP1 2.34375 uV / count): n >= 300 spikes,
rate >= 0.1 Hz, amplitude >= 50 uV, Hill RP contamination <= 0.1. Pairs / no-partner rows carry qc flags; the
headline counts use units passing qc on both days.
Only days whose sort and waveforms are finished are used (re-run as more days finish).

Outputs (gt/):
  <set>_units.csv      every sorted unit (>= 50 spikes): day, cluster_id, neuron, purity, completeness, n_spikes, clean,
                       one_to_one, qc_pass, amp_uv, true peak_uv / depth of its neuron
  <set>_pairs.csv      day_a, day_b, cluster_a, cluster_b, neuron, qc_a, qc_b
  <set>_nopartner.csv  day_a, day_b, day, cluster_id, neuron, qc
  <set>_neurons.csv    per day and true neuron: found (has a one-to-one unit), its unit, true peak_uv (sort recall)
  summary_days.csv     per set and day: lag, units, qc pass, clean, one-to-one, neurons found (all / >= 50 / >= 100 uV)
  summary_pairs.csv    per set and day pair: pairs, no-partner (all and qc)
runs/<set>/<day>/qc.csv (per unit filter values).

Error census (2026-11-18): what Kilosort did with every true neuron on every day, from the full unit x neuron
coincidence table (overlap c(u, r) = spikes of unit u within +-15 samples of a spike of neuron r):
  a unit "carries" neuron r if it holds >= 10% of r's spikes (CARRY); share(u, r) = c(u, r) / spikes of u.
  per neuron and day, first that applies:
    clean    a one-to-one clean unit (as above)
    missed   no unit carries it
    merged   a unit carrying it also has another neuron at >= 20% of its spikes (MERGE_SHARE); merged_with = that
             neuron (the unit's largest other neuron)
    split    >= 2 units carry it, each mostly this neuron (share >= 0.5); together they hold split_comp of its spikes
    partial  one unit carries it, mostly this neuron, but holds < 50% of its spikes
    impure   anything else (its unit is < 80% this neuron, with no single other neuron at >= 20%: noise)
  sortable = >= 50 true spikes that day and true peak >= 50 uV (n_true kept, so the unit filter's 300 can be applied).
  per unit (units.csv, column kind): clean / split_piece / merged / partial / impure / noise (no neuron >= 50% of it)
  across days, per sortable neuron: recoverable = clean on >= 1 day and not clean on >= 1 other day where sortable.
  Outputs: <set>_census.csv (neuron x day), <set>_census_neurons.csv (one row per neuron: label string over days,
  recoverable), summary_census.csv (per set and day: counts per label among sortable neurons; per set: recoverable).
usage: python mcs_gt.py [set ...]      (default: every set with at least one finished day)
"""
from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, "/scratch/tjv235/lab_research/fall_2026/ICLR_push/SLT_Tracker/ExtraDatasets_GT/code")
sys.path.insert(0, "/scratch/tjv235/lab_research/fall_2026/ICLR_push/SLT_Tracker/HalfSession_GT/code")
import mcs_config as C  # noqa: E402
import hs_ground_truth as G  # noqa: E402
import xd_gt  # noqa: E402

xd_gt.C = C
OUT = C.ROOT / "gt"
PUR, COMP = xd_gt.PUR, xd_gt.COMP
CARRY, MERGE_SHARE, MAIN_SHARE = 0.1, 0.2, 0.5
SORT_SPIKES, SORT_UV = 50, 50.0           # 50 = hs_ground_truth.MIN_SPK; Poisson sets: ~1,200 of 1,388 neurons, vs ~310 at 300
LABELS = ["clean", "split", "merged", "partial", "impure", "missed"]


def finished(t) -> bool:
    rd = C.run_dir(t)
    return (rd / "sorter_output" / "_SORT_SUCCESS").exists() and (rd / "_WAVEFORMS_SUCCESS").exists()


def truth(t):
    g = np.load(t["gt"])
    o = np.argsort(g["spike_samples"], kind="stable")
    return g["spike_samples"][o].astype(np.int64), g["spike_neuron"][o].astype(np.int64), g


def overlaps(hst, hsc, rst, rsc):
    """every (unit, neuron, count): sort spikes with a spike of that neuron within +-TOL, each spike counted once per
    neuron (same construction as hs_ground_truth.label_half, keeping all neurons instead of the best)."""
    lo = np.searchsorted(rst, hst - G.TOL, "left"); hi = np.searchsorted(rst, hst + G.TOL, "right")
    nref = int(rsc.max()) + 1
    keys = [np.nonzero(lo + d < hi)[0].astype(np.int64) * nref + rsc[(lo + d)[lo + d < hi]]
            for d in range(int((hi - lo).max()) if len(hst) else 0)]
    keys = np.unique(np.concatenate(keys)) if keys else np.zeros(0, np.int64)
    pair = hsc[keys // nref].astype(np.int64) * nref + keys % nref
    pk, pc = np.unique(pair, return_counts=True)
    return pd.DataFrame(dict(unit=pk // nref, neuron=pk % nref, count=pc))


def census_day(t, hst, hsc, rst, rsc, g, U):
    """per true neuron (label, see module doc) and per unit (kind), for one day."""
    O = overlaps(hst, hsc, rst, rsc)
    nu = pd.Series(dict(zip(*np.unique(hsc, return_counts=True))))
    nr = np.bincount(rsc, minlength=len(g["neuron_id"]))
    O = O[O.unit.isin(U.cluster_id)]                                   # units with >= 50 spikes, as units.csv
    O["share"] = O["count"] / O.unit.map(nu)
    O["comp"] = O["count"] / np.maximum(nr[O.neuron], 1)
    srt = O.sort_values(["unit", "count"], ascending=[True, False])
    first = srt.groupby("unit").head(1).set_index("unit")
    second = srt.groupby("unit").nth(1).set_index("unit")
    main_share = first.share.reindex(U.cluster_id).fillna(0).values
    sec_share = second.share.reindex(U.cluster_id).fillna(0).values
    sec_neuron = second.neuron.reindex(U.cluster_id).fillna(-1).astype(int).values
    car = O[O.comp >= CARRY].copy()
    top_is_r = car.unit.map(first.neuron).values == car.neuron.values    # the largest other neuron in the carrying unit
    car["other_share"] = np.where(top_is_r, car.unit.map(second.share).fillna(0).values, car.unit.map(first.share).values)
    car["other_neuron"] = np.where(top_is_r, car.unit.map(second.neuron).fillna(-1).values,
                                   car.unit.map(first.neuron).values).astype(int)
    ncar = car.groupby("neuron").size()
    U["main_share"], U["second_neuron"], U["second_share"] = main_share.round(3), sec_neuron, sec_share.round(3)
    kind = np.where(U.one_to_one, "clean",
           np.where(main_share < MAIN_SHARE, np.where(sec_share >= MERGE_SHARE, "merged", "noise"),
           np.where(sec_share >= MERGE_SHARE, "merged",
           np.where(U.neuron.map(ncar).fillna(0).values >= 2, "split_piece",
           np.where(U.completeness < COMP, "partial", "impure")))))
    U["kind"] = kind
    one = set(U.neuron[U.one_to_one])
    byr = {int(r): c for r, c in car.groupby("neuron")}
    rows = []
    for r in g["neuron_id"]:
        c = byr.get(int(r), car.iloc[:0])
        d = dict(day=t["part"], neuron=int(r), n_true=int(nr[r]), peak_uv=round(float(g["peak_uv"][r]), 1),
                 sortable=bool(nr[r] >= SORT_SPIKES and g["peak_uv"][r] >= SORT_UV), n_units=len(c),
                 best_comp=round(float(c.comp.max()), 3) if len(c) else 0.0, merged_with=-1, split_comp=np.nan)
        if r in one:
            d["label"] = "clean"
        elif not len(c):
            d["label"] = "missed"
        else:
            mg = c[c.other_share >= MERGE_SHARE]
            mains = c[c.share >= MAIN_SHARE]
            if len(mg):
                d["label"], d["merged_with"] = "merged", int(mg.sort_values("other_share").other_neuron.iloc[-1])
            elif len(mains) >= 2:
                d["label"], d["split_comp"] = "split", round(float(mains.comp.sum()), 3)
            elif len(mains) == 1 and float(mains.comp.iloc[0]) < COMP:
                d["label"] = "partial"
            else:
                d["label"] = "impure"
        rows.append(d)
    return pd.DataFrame(rows)


def label_day(t):
    hst, hsc = G.load_sort(C.run_dir(t) / "sorter_output")
    rst, rsc, g = truth(t)
    lg, frac = xd_gt.lag(hst, rst)
    lab = G.label_half(hst, hsc, rst + lg, rsc, (t["start"], t["stop"]))
    q = xd_gt.qc(t).set_index("cluster_id")
    rows = []
    for u, (r, pur, comp, n) in sorted(lab.items()):
        rows.append(dict(day=t["part"], cluster_id=u, neuron=r, purity=round(pur, 3), completeness=round(comp, 3),
                         n_spikes=n, clean=bool(r >= 0 and pur >= PUR and comp >= COMP),
                         qc_pass=bool(q["pass"].get(u, False)), amp_uv=round(float(q["amp_uv"].get(u, np.nan)), 1)))
    U = pd.DataFrame(rows)
    nclean = U[U.clean].groupby("neuron").size()
    U["one_to_one"] = U.clean & U.neuron.map(nclean).eq(1)
    U["true_peak_uv"] = np.where(U.neuron >= 0, g["peak_uv"][U.neuron.clip(0)], np.nan).round(1)
    U["true_z_um"] = np.where(U.neuron >= 0, g["location"][U.neuron.clip(0), 2], np.nan).round(1)
    Cn = census_day(t, hst, hsc, rst + lg, rsc, g, U)
    one = U[U.one_to_one].set_index("neuron")["cluster_id"]
    Nn = pd.DataFrame(dict(day=t["part"], neuron=g["neuron_id"], peak_uv=g["peak_uv"].round(1),
                           found=np.isin(g["neuron_id"], one.index), cluster_id=one.reindex(g["neuron_id"]).values))
    pk = Nn.peak_uv.values
    day = dict(set=t["rec"], day=t["part"], lag_samples=lg, lag_frac=round(frac, 3), units=len(U),
               qc_pass=int(U.qc_pass.sum()), clean=int(U.clean.sum()), one_to_one=int(U.one_to_one.sum()),
               no_neuron=int((U.neuron < 0).sum()), neurons=len(Nn), found=int(Nn.found.sum()),
               found_ge50uv=f"{int(Nn.found[pk >= 50].sum())}/{int((pk >= 50).sum())}",
               found_ge100uv=f"{int(Nn.found[pk >= 100].sum())}/{int((pk >= 100).sum())}")
    cs = Cn[Cn.sortable].label.value_counts()
    day.update(sortable=int(Cn.sortable.sum()), **{f"n_{k}": int(cs.get(k, 0)) for k in LABELS})
    return U, Nn, day, Cn


def day_pairs(U, a, b):
    ua, ub = U[U.day == a], U[U.day == b]
    oa, ob = ua[ua.one_to_one].set_index("neuron"), ub[ub.one_to_one].set_index("neuron")
    common = sorted(set(oa.index) & set(ob.index))
    P = pd.DataFrame(dict(day_a=a, day_b=b, cluster_a=oa.loc[common, "cluster_id"].values,
                          cluster_b=ob.loc[common, "cluster_id"].values, neuron=common,
                          qc_a=oa.loc[common, "qc_pass"].values, qc_b=ob.loc[common, "qc_pass"].values))
    rows = []
    for d, o, other in ((a, oa, ub), (b, ob, ua)):
        clean_other = set(other.neuron[other.clean])
        for r, x in o.iterrows():
            if r not in clean_other:
                rows.append(dict(day_a=a, day_b=b, day=d, cluster_id=int(x.cluster_id), neuron=int(r), qc=bool(x.qc_pass)))
    N = pd.DataFrame(rows, columns=["day_a", "day_b", "day", "cluster_id", "neuron", "qc"])
    return P, N


def run_set(s):
    T = [t for t in C.tasks() if t["rec"] == s and finished(t)]
    if not T:
        return [], [], []
    res = [label_day(t) for t in T]
    U = pd.concat([r[0] for r in res], ignore_index=True)
    Nn = pd.concat([r[1] for r in res], ignore_index=True)
    days = [r[2] for r in res]
    Cn = pd.concat([r[3] for r in res], ignore_index=True)
    Cn.to_csv(OUT / f"{s}_census.csv", index=False)
    srt = Cn[Cn.sortable]
    per = srt.groupby("neuron").agg(days_sortable=("day", "size"), days_clean=("label", lambda x: int((x == "clean").sum())),
                                    labels=("label", lambda x: " ".join(x)), peak_uv=("peak_uv", "max"))
    per["recoverable"] = (per.days_clean >= 1) & (per.days_clean < per.days_sortable)
    per["never_clean"] = per.days_clean == 0
    per.to_csv(OUT / f"{s}_census_neurons.csv")
    broken = srt[srt.neuron.isin(per.index[per.recoverable]) & (srt.label != "clean")].label.value_counts()
    cen = dict(set=s, days=len(T), neurons_sortable_any=len(per), always_clean=int((per.days_clean == per.days_sortable).sum()),
               recoverable=int(per.recoverable.sum()), never_clean=int(per.never_clean.sum()),
               recoverable_neuron_days=int(broken.sum()), **{f"rec_{k}": int(broken.get(k, 0)) for k in LABELS[1:]})
    print("[census]", cen, flush=True)
    for d in days:
        print(d, flush=True)
    Ps, Ns, summ = [], [], []
    for a, b in combinations([t["part"] for t in T], 2):
        P, N = day_pairs(U, a, b)
        Ps.append(P); Ns.append(N)
        summ.append(dict(set=s, day_a=a, day_b=b, pairs=len(P), pairs_qc=int((P.qc_a & P.qc_b).sum()),
                         nopartner=len(N), nopartner_qc=int(N.qc.sum())))
    U.to_csv(OUT / f"{s}_units.csv", index=False); Nn.to_csv(OUT / f"{s}_neurons.csv", index=False)
    if Ps:
        pd.concat(Ps, ignore_index=True).to_csv(OUT / f"{s}_pairs.csv", index=False)
        pd.concat(Ns, ignore_index=True).to_csv(OUT / f"{s}_nopartner.csv", index=False)
    return days, summ, [cen]


def merge(path, new, keys):
    if not new:
        return
    N = pd.DataFrame(new)
    if path.exists():
        old = pd.read_csv(path)
        old = old[~old.set.isin(N.set.unique())]
        N = pd.concat([old, N], ignore_index=True)
    N.sort_values(keys).to_csv(path, index=False)


def main(sets):
    OUT.mkdir(exist_ok=True)
    D, S, K = [], [], []
    for s in sets:
        d, p, k = run_set(s)
        D += d; S += p; K += k
    merge(OUT / "summary_census.csv", K, ["set"])
    merge(OUT / "summary_days.csv", D, ["set", "day"]); merge(OUT / "summary_pairs.csv", S, ["set", "day_a", "day_b"])
    pd.set_option("display.width", 220)
    if D:
        print(pd.DataFrame(D).to_string(index=False))
    if S:
        print(pd.DataFrame(S).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:] or C.ORDER)
