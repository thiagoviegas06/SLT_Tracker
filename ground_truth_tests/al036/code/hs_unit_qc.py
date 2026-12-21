"""Quality filter for the half-session (and full-session) iblsorter units. Uses ONLY the sort outputs, never the
ground truth, so the trackers can be given the passing units without leaking the answer.

Per unit:
- n_spikes, firing rate over the window;
- amp_uv: peak-to-peak of the extracted mean waveform (RawWaveforms, both CV halves averaged) on the peak channel,
  in uV (NP2 gain 0.762939 uV/count);
- rp_contam: refractory-period contamination estimate (Hill et al. 2011), tauR = 1.5 ms, tauC = 0;
- ks_contam: Kilosort's ContamPct.

Pass rule (fixed before looking at the ground truth): n_spikes >= 300 and rate >= 0.1 Hz, amp_uv >= 50,
rp_contam <= 0.1.
Writes runs/<s>/<part>/qc.csv.
usage: python hs_unit_qc.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import hs_config as C  # noqa: E402

UV = 0.762939
TAU_R = 0.0015
MIN_SPIKES, MIN_RATE, MIN_AMP, MAX_RP = 300, 0.1, 50.0, 0.1


def hill(st_s: np.ndarray, T: float) -> float:
    n = len(st_s)
    if n < 2:
        return 1.0
    v = int(np.sum(np.diff(st_s) < TAU_R))
    rate = v * T / (2 * TAU_R * n * n)          # = c(1-c) for contamination c
    return 1.0 if rate >= 0.25 else float((1 - np.sqrt(1 - 4 * rate)) / 2)


def qc_part(session: str, part: str) -> pd.DataFrame:
    rd = C.run_dir(session, part)
    so = rd / "sorter_output"
    st = np.load(so / "spike_times.npy").ravel() / C.FS
    sc = np.load(so / "spike_clusters.npy").ravel()
    T = float(np.load(so / "spike_times.npy").max()) / C.FS
    w = __import__("json").loads((rd / "window.json").read_text())
    T = max(T, w["seconds"])
    units = pd.read_csv(rd / "units.csv")
    kc = pd.read_csv(so / "cluster_ContamPct.tsv", sep="\t").set_index("cluster_id")["ContamPct"]
    order = np.argsort(sc, kind="stable")
    st, sc = st[order], sc[order]
    bounds = np.searchsorted(sc, units.cluster_id.values, side="left"), np.searchsorted(sc, units.cluster_id.values, side="right")
    rows = []
    for (cid, pk), a, b in zip(units[["cluster_id", "peak_channel"]].values, *bounds):
        t = np.sort(st[a:b])
        wf = np.load(rd / "RawWaveforms" / f"Unit{cid}_RawSpikes.npy", mmap_mode="r")
        m = np.asarray(wf[:, int(pk), :]).mean(axis=1)
        rows.append(dict(cluster_id=int(cid), n_spikes=int(b - a), rate=(b - a) / T,
                         amp_uv=float(np.ptp(m) * UV), rp_contam=hill(t, T),
                         ks_contam=float(kc.get(cid, np.nan)), ks_label=units.set_index("cluster_id").ks_label[cid]))
    q = pd.DataFrame(rows)
    q["pass"] = ((q.n_spikes >= MIN_SPIKES) & (q.rate >= MIN_RATE) & (q.amp_uv >= MIN_AMP)
                 & (q.rp_contam <= MAX_RP))
    q.to_csv(rd / "qc.csv", index=False)
    return q


if __name__ == "__main__":
    for s in (sys.argv[1:] or C.DAYS):          # AL036: days can be given (sorts finish at different times)
        sess = f"{C.ANIMAL}_{s}" if not str(s).startswith(C.ANIMAL) else s
        for p in ("h1", "h2", "full"):
            if not (C.run_dir(sess, p) / "_WAVEFORMS_SUCCESS").exists():
                print(f"{sess} {p}: not sorted yet, skipped", flush=True); continue
            q = qc_part(sess, p)
            print(f"{sess} {p}: {len(q)} units, {int(q['pass'].sum())} pass", flush=True)
