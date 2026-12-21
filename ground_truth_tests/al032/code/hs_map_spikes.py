"""Map the frozen (original-sort) staged spikes of one day onto the half-sort units, by spike coincidence.
(one-to-one, |dt| <= 15 samples, peak channels within 60 um)

Our tracker's features and the SLT atoms were computed per staged spike of the original sort. A half-sort unit
inherits the staged spikes that coincide with its own spikes (|dt| <= 15 samples, nearest half-sort spike), so
none of that needs recomputing. Only QC-pass half units are mapped (the population the trackers get).

Writes runs/spike_map/<s>.npz:
  event_rows       (n,) staged event row of every staged ok spike of the day (all original clusters)
  sample           (n,) its raw sample index
  unit_h1, unit_h2 (n,) half-sort cluster id it coincides with (QC-pass units only), -1 otherwise
  pooled_row       (n,) row in the SLT ksjoin pooled axis (original GOOD units only), -1 otherwise
and runs/spike_map/<s>_coverage.csv: per half unit, n_spikes, n mapped staged spikes, n mapped SLT spikes.
usage: python hs_map_spikes.py [days...]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import hs_config as C  # noqa: E402

ROOT = "/scratch/tjv235/lab_research/fall_2026/ICLR_push"
sys.path.insert(0, f"{ROOT}/kilosort/ks_localization/code")
import ksfrozen_pooled_data as KP  # noqa: E402

JOIN = (f"{ROOT}/kilosort/ks_localization/runs_multipole_fit/ksfrozen_al032_12sess_bandpass_cmr_good_shankall/"
        "ksjoin_uo_exp_M16_R4_s10_P2c35.npz")
TOL = 15
MAXD = 60.0   # um, staged peak channel vs half unit peak channel
OUT = C.RUNS / "spike_map"


def coincide(staged, staged_ch, st, cl, unit_ch, chpos):
    """One-to-one pairing of staged spikes with half-sort spikes: |dt| <= TOL and the staged spike's peak channel
    within MAXD um of the half unit's peak channel; conflicts resolved by smallest |dt| (each staged spike and each
    half spike used at most once). Returns the half cluster per staged spike, -1 if unpaired."""
    lo = np.searchsorted(staged, st - TOL, side="left"); hi = np.searchsorted(staged, st + TOL, side="right")
    cnt = hi - lo
    hs = np.repeat(np.arange(len(st)), cnt)
    sr = np.concatenate([np.arange(a, b) for a, b in zip(lo[cnt > 0], hi[cnt > 0])]) if cnt.any() else np.zeros(0, int)
    d = np.linalg.norm(chpos[staged_ch[sr]] - chpos[unit_ch[cl[hs]]], axis=1)
    k = d <= MAXD; hs, sr = hs[k], sr[k]
    dt = np.abs(staged[sr] - st[hs])
    o = np.lexsort((d[k], dt)); hs, sr = hs[o], sr[o]
    _, first = np.unique(sr, return_index=True); hs, sr = hs[first], sr[first]          # each staged once
    o = np.lexsort((np.abs(staged[sr] - st[hs]),)); hs, sr = hs[o], sr[o]
    _, first = np.unique(hs, return_index=True); hs, sr = hs[first], sr[first]          # each half spike once
    out = np.full(len(staged), -1, np.int64); out[sr] = cl[hs]
    return out


def main(days):
    OUT.mkdir(exist_ok=True)
    J = np.load(JOIN, allow_pickle=True)
    jsess = [str(s) for s in J["sessions"]]
    for day in days:
        s = f"AL032_{day}"
        rec = KP.load_ksfrozen_pooled(sessions=[s], mode="bandpass_cmr", good_units_only=False, animal="AL032")
        staged = np.asarray(rec.spike_times, np.int64)            # single session -> no offset
        ev = np.asarray(rec.event_rows, np.int64)
        staged_ch = np.asarray(rec.spike_channels, np.int64)
        chpos = np.asarray(rec.channel_locations, float)
        assert np.all(np.diff(staged) >= 0)
        res = dict(event_rows=ev, sample=staged)
        cov = []
        for h in ("h1", "h2"):
            so = C.run_dir(s, h) / "sorter_output"
            start = C.window(s, h)[0]
            st = np.load(so / "spike_times.npy").ravel().astype(np.int64) + start
            cl = np.load(so / "spike_clusters.npy").ravel().astype(np.int64)
            q = pd.read_csv(C.run_dir(s, h) / "qc.csv")
            keep = np.isin(cl, q.cluster_id[q["pass"]].values)
            uc = pd.read_csv(C.run_dir(s, h) / "units.csv").set_index("cluster_id")["peak_channel"]
            unit_ch = np.zeros(int(cl.max()) + 1, np.int64); unit_ch[uc.index.values] = uc.values
            u = coincide(staged, staged_ch, st[keep], cl[keep], unit_ch, chpos)
            res[f"unit_{h}"] = u
            n = pd.Series(cl[keep]).value_counts()
            m = pd.Series(u[u >= 0]).value_counts()
            cov.append(pd.DataFrame({"half": h, "cluster_id": n.index, "n_spikes": n.values,
                                     "n_staged": m.reindex(n.index).fillna(0).astype(int).values}))
        # SLT pooled rows of this session: ksjoin rows (session, event_row) -> pooled row index
        si = jsess.index(s)
        a, b = int(J["boundaries"][si]), int(J["boundaries"][si + 1])
        assert np.all(J["session_idx"][a:b] == si)
        jev = J["event_rows"][a:b].astype(np.int64)
        o = np.argsort(jev)
        pos = np.clip(np.searchsorted(jev[o], ev), 0, len(jev) - 1)
        hit = jev[o][pos] == ev
        res["pooled_row"] = np.where(hit, a + o[pos], -1).astype(np.int64)
        np.savez(OUT / f"{s}.npz", **res)
        cov = pd.concat(cov)
        for h in ("h1", "h2"):
            u = res[f"unit_{h}"]; good = res["pooled_row"] >= 0
            m = pd.Series(u[(u >= 0) & good]).value_counts()
            sel = cov.half == h
            cov.loc[sel, "n_slt"] = m.reindex(cov.cluster_id[sel]).fillna(0).astype(int).values
        cov["n_slt"] = cov.n_slt.astype(int)
        cov.to_csv(OUT / f"{s}_coverage.csv", index=False)
        f = lambda c: (cov[c] / cov.n_spikes)
        print(f"[map] {s}: staged {len(staged):,}, SLT rows {int(hit.sum()):,}/{b - a:,} | per-unit share of spikes "
              f"with staged partner median {f('n_staged').median():.2f}, with SLT median {f('n_slt').median():.2f}; "
              f"units with >=240 staged {int((cov.n_staged >= 240).sum())}/{len(cov)}, "
              f">=100 SLT {int((cov.n_slt >= 100).sum())}/{len(cov)}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or [d for d in C.AL032_DAYS if d != "2020-03-19"])
