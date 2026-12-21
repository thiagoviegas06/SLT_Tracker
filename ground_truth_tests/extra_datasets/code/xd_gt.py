"""Answer key, unit filter and the whole-recording Kilosort baseline for the extra datasets (2026-11-06).

Per recording, the two independently sorted parts (MEArec h1 / h2, extra-motion rest / move) are labelled by spike
coincidence (+-15 samples, HalfSession_GT/code/hs_ground_truth.label_half) against a reference:
  MEArec  'truth' : the simulator's spike trains (the answer key). The constant lag between the simulator's spike
                    times and Kilosort's is measured per recording and removed first.
          'ks'    : ap7151's whole-recording iblsorter sort (0064). Scored as a METHOD (the baseline below) and also
                    used as a second key, to see how a Kilosort-based key compares with the truth.
  extra   'ks'    : the whole-recording iblsorter sort ks_p1 / ks_p2 (no true spikes exist), as for AL032.
Clean = purity >= 0.8 and completeness >= 0.5; one-to-one in its part. Pairs = same reference unit clean and
one-to-one in both parts. No-partner = clean one-to-one unit whose reference unit has no clean unit in the other part.
Unit filter (from the sort only, fixed before scoring, same rule as AL032 except the gain): n >= 300 spikes,
rate >= 0.1 Hz, amplitude >= 50 uV (NP1 gain 500: 2.34375 uV / count), Hill RP contamination <= 0.1.
Kilosort baseline (MEArec): every part unit gets the whole-recording unit holding most of its spikes (purity >= 0.5);
per whole-recording unit, the part unit with the most coincident spikes in each part is linked.
Outputs: runs/<rec>/<part>/qc.csv, gt/<rec>_<key>_pairs.csv, _nopartner.csv, _units.csv, gt/summary.csv,
         gt/<rec>_ks_baseline.csv
usage: python xd_gt.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, "/scratch/tjv235/lab_research/fall_2026/ICLR_push/SLT_Tracker/HalfSession_GT/code")
import xd_config as C  # noqa: E402
import hs_ground_truth as G  # noqa: E402
import hs_unit_qc as Q  # noqa: E402

OUT = C.ROOT / "gt"
UV = 0.6 / 512 / 500 * 1e6          # NP1, gain 500 -> 2.34375 uV / count
PUR, COMP, BASE_PUR = 0.8, 0.5, 0.5


def pairs_of(t):
    T = C.tasks()
    return [x for x in T if x["rec"] == t][:2]


def load_part(t):
    st, sc = G.load_sort(C.run_dir(t) / "sorter_output", offset=t["start"])
    return st, sc


def truth(t):
    import h5py
    with h5py.File(t["source"], "r") as f:
        st = f["spiketrains"]
        keys = sorted(st.keys(), key=int)
        tt = [np.round(np.asarray(st[k]["times"]) * t["fs"]).astype(np.int64) for k in keys]
    rst = np.concatenate(tt); rsc = np.concatenate([np.full(len(x), int(k)) for k, x in zip(keys, tt)])
    o = np.argsort(rst, kind="stable")
    return rst[o], rsc[o]


def lag(hst, rst, w=64):
    """mode of (Kilosort time - nearest true spike time) over all part spikes."""
    j = np.clip(np.searchsorted(rst, hst), 1, len(rst) - 1)
    d = np.where(np.abs(hst - rst[j - 1]) < np.abs(hst - rst[j]), hst - rst[j - 1], hst - rst[j])
    d = d[np.abs(d) <= w]
    v, c = np.unique(d, return_counts=True)
    return int(v[c.argmax()]), float(c.max() / max(len(hst), 1))


def qc(t):
    rd = C.run_dir(t); so = rd / "sorter_output"
    st = np.load(so / "spike_times.npy").ravel() / t["fs"]; sc = np.load(so / "spike_clusters.npy").ravel()
    T = (t["stop"] - t["start"]) / t["fs"]
    units = pd.read_csv(rd / "units.csv")
    o = np.argsort(sc, kind="stable"); st, sc = st[o], sc[o]
    rows = []
    for cid, pk, lab in units[["cluster_id", "peak_channel", "ks_label"]].values:
        a, b = np.searchsorted(sc, cid, "left"), np.searchsorted(sc, cid, "right")
        wf = np.load(rd / "RawWaveforms" / f"Unit{cid}_RawSpikes.npy", mmap_mode="r")
        m = np.asarray(wf[:, int(pk), :]).mean(axis=1)
        rows.append(dict(cluster_id=int(cid), n_spikes=int(b - a), rate=(b - a) / T, amp_uv=float(np.ptp(m) * UV),
                         rp_contam=Q.hill(np.sort(st[a:b]), T), ks_label=lab, peak_channel=int(pk)))
    q = pd.DataFrame(rows)
    q["pass"] = ((q.n_spikes >= Q.MIN_SPIKES) & (q.rate >= Q.MIN_RATE) & (q.amp_uv >= Q.MIN_AMP)
                 & (q.rp_contam <= Q.MAX_RP))
    q.to_csv(rd / "qc.csv", index=False)
    return q


def key(parts, lab, name, rec):
    a, b = parts
    clean = {p: {u: v for u, v in lab[p].items() if v[0] >= 0 and v[1] >= PUR and v[2] >= COMP} for p in lab}
    car = {p: {} for p in lab}
    for p in lab:
        for u, v in clean[p].items():
            car[p].setdefault(v[0], []).append(u)
    one = {p: {r: us[0] for r, us in car[p].items() if len(us) == 1} for p in lab}
    pr = sorted((one[a][r], one[b][r], r) for r in set(one[a]) & set(one[b]))
    P = pd.DataFrame(pr, columns=["h1_cluster", "h2_cluster", "ref_unit"])
    nop = [(p, u) for p, o in ((a, b), (b, a)) for r, u in one[p].items() if r not in car[o]]
    N = pd.DataFrame(nop, columns=["part", "cluster_id"])
    U = pd.DataFrame([dict(part=p, cluster_id=u, ref_unit=v[0], purity=round(v[1], 3), completeness=round(v[2], 3),
                           n_spikes=v[3]) for p in lab for u, v in sorted(lab[p].items())])
    P.to_csv(OUT / f"{rec}_{name}_pairs.csv", index=False); N.to_csv(OUT / f"{rec}_{name}_nopartner.csv", index=False)
    U.to_csv(OUT / f"{rec}_{name}_units.csv", index=False)
    return P, N


def baseline(parts, lab, rec, keep):
    """whole-recording sort as a tracker: link the part units that carry the same whole-recording unit."""
    best = {}
    for p in parts:
        for u, (r, pur, comp, n) in lab[p].items():
            if r < 0 or pur < BASE_PUR or u not in keep[p]:
                continue
            c = pur * n
            if c > best.get((p, r), (None, -1))[1]:
                best[(p, r)] = (u, c)
    a, b = parts
    rows = [dict(h1_unit=best[(a, r)][0], h2_unit=best[(b, r)][0], ks_unit=r)
            for (p, r) in best if p == a and (b, r) in best]
    B = pd.DataFrame(rows, columns=["h1_unit", "h2_unit", "ks_unit"])
    B.to_csv(OUT / f"{rec}_ks_baseline.csv", index=False)
    return B


def main():
    OUT.mkdir(exist_ok=True)
    summ = []
    for rec in dict.fromkeys(t["rec"] for t in C.tasks()):
        T = pairs_of(rec); parts = [t["part"] for t in T]
        q = {t["part"]: qc(t) for t in T}
        keep = {p: set(q[p].cluster_id[q[p]["pass"]]) for p in parts}
        sp = {t["part"]: load_part(t) for t in T}
        n = T[1]["stop"]
        refs = {}
        if T[0]["kind"] == "mearec":
            rst, rsc = truth(T[0])
            lg, frac = lag(np.concatenate([sp[p][0] for p in parts]), rst)
            refs["truth"] = (rst + lg, rsc)
            full = C.MEAREC_SORTS / T[0]["stem"] / "iblsorter"
            refs["ks"] = G.load_sort(full)
        else:
            lg, frac = 0, np.nan
            refs["ks"] = G.load_sort(Path(T[0]["full_sort"]))
        for name, (rst, rsc) in refs.items():
            lab = {t["part"]: G.label_half(*sp[t["part"]], rst, rsc, (t["start"], t["stop"])) for t in T}
            P, N = key(parts, lab, name, rec)
            Pk = P[P.h1_cluster.isin(keep[parts[0]]) & P.h2_cluster.isin(keep[parts[1]])]
            Nk = N[[c in keep[p] for p, c in zip(N.part, N.cluster_id)]]
            row = dict(rec=rec, key=name, lag_samples=lg, lag_frac=round(frac, 3),
                       n_part1=len(q[parts[0]]), pass_part1=len(keep[parts[0]]),
                       n_part2=len(q[parts[1]]), pass_part2=len(keep[parts[1]]),
                       pairs_all=len(P), pairs_qc=len(Pk), nopartner_qc=len(Nk), ref_units=int(len(np.unique(rsc))))
            if name == "ks" and T[0]["kind"] == "mearec":
                row["baseline_links"] = len(baseline(parts, lab, rec, keep))
            summ.append(row)
            print(row, flush=True)
    S = pd.DataFrame(summ); S.to_csv(OUT / "summary.csv", index=False)
    pd.set_option("display.width", 220); print(S.to_string(index=False))


if __name__ == "__main__":
    main()
