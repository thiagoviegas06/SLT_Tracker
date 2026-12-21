"""All seven trackers on every day pair of a 12-day chronic MEArec set (2026-11-23; default al032_trains, Kilosort sort).

The scorecard's two-session protocol, applied to each of the 66 day pairs (dayA < dayB), so results come per pair and
by days apart. Every tracker gets the same units: the sort-only qc filter of each day (runs/<set>/<day>/qc.csv).
  SLT_Tracker v1          mcs_track.py's code path (rigid DREDge on the two days + fragment-aware rules, SLT histogram
                          clue, score fitted on day A), here with the per-day stage below
  UnitMatch [+ SLT]       ExtraDatasets_GT/code/xd_um.py (via xd_run_trackers.sh), modes none / add
  pyDANT [+ SLT]          xd_run_trackers.sh (rl_dant_stage.py, plain.json / + SLT feature), seed 1234
  DeepUnitMatch [+ SLT]   DeepUnitMatch_GT/code/dum_run.py, held-out model m6_2 (as the scorecard's MEArec rows)
SLT: AL032 NN4 checkpoint unchanged (xd_sltnn.py), per-day snippets (<= 1000 per unit, xd_stage.py).

Layout (T = track12/<set>/):
  days/<day>/stage/            snippets.npz, slt_nnv4.npz            (step 'stage', one Slurm task per day)
  days/<day>/um/ks/            channel_positions, cluster_group.tsv (qc units 'good'), RawWaveforms/ symlinks
  days/<day>/units.csv, slt_hist.npz, dant_wave.npy                (per-day caches the pair inputs are cut from)
  um_input/<A>_<B>h1|h2 -> ../days/<A|B>/um ; slt/<A>_<B>.npz ; dant_input/<A>_<B>/ ; dant_settings/slt_<A>_<B>.json
  runs/{um_none,um_add,dant_plain,dant_slt,dum6_none,dum6_add}/<A>_<B>/ ; v1/<A>_<B>/ (result.csv, score.json)
  results/ per_pair.csv, summary.csv, by_gap.csv                    (step 'score', local)
usage:
  python mcs_track12.py stage <day>                  per-day snippets + SLT + caches
  python mcs_track12.py pairs <k> [--every 22]       pairs k, k+22, k+44 ... (all trackers; skips finished work)
  python mcs_track12.py pair <dayA> <dayB> [--trackers v1,um,dant,dum]
  python mcs_track12.py joint [inputs] [--trackers dant_plain|dant_slt]   pyDANT on all 12 days in one run (11-24)
  python mcs_track12.py score
"""
from __future__ import annotations

import argparse
import copy
import csv
import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
ST = Path("/scratch/tjv235/lab_research/fall_2026/ICLR_push/SLT_Tracker")
XDC = ST / "ExtraDatasets_GT" / "code"
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(XDC))
import mcs_config as MC  # noqa: E402

PY = "/scratch/tjv235/conda_backup/.conda/envs/my_writable_env/bin/python"
SET = os.environ.get("MCS_SET", "al032_trains")
T12 = MC.ROOT / "track12" / SET
UV = 0.6 / 512 / 500 * 1e6          # sort bin / RawWaveforms: NP1 gain 500 -> 2.34375 uV per count (xd_gt.UV)
M = 16
REC = "chronic"
PLAIN = ST / "HalfSession_GT" / "trackers" / "dant_settings" / "plain.json"
METHODS = {  # scorecard name -> run folder (v1 = T/v1; "<arm>@<rec>" = one pyDANT run over all days, scored per pair)
    "SLT_Tracker (v1)": "v1", "UnitMatch + SLT": "um_add", "pyDANT + SLT": "dant_slt",
    "DeepUnitMatch + SLT": "dum6_add", "UnitMatch": "um_none", "pyDANT": "dant_plain", "DeepUnitMatch": "dum6_none",
    "pyDANT + SLT (12 days at once)": "dant_slt@all12", "pyDANT (12 days at once)": "dant_plain@all12"}
JOINT = "all12"   # rec name of the all-days pyDANT run: dant_input/all12, runs/dant_<arm>/all12, logs/dant_<arm>_all12.log


def days():
    return sorted(t["part"] for t in MC.tasks() if t["rec"] == SET)


def task_of(day):
    return next(t for t in MC.tasks() if t["rec"] == SET and t["part"] == day)


def all_pairs():
    return list(itertools.combinations(days(), 2))


def qc_units(day):
    rd = MC.RUNS / SET / day
    q = pd.read_csv(rd / "qc.csv"); q = q[q["pass"]]
    u = pd.read_csv(rd / "units.csv").set_index("cluster_id")
    ids = np.sort(q.cluster_id.values.astype(int))
    return pd.DataFrame(dict(cluster_id=ids, n_spikes=u.n_spikes.loc[ids].values.astype(int),
                             peak_channel=u.peak_channel.loc[ids].values.astype(int)))


# ---------------------------------------------------------------- per day
def day_shim(day):
    """mcs_track-style shim with ONE part ('h1') = this day, rooted at days/<day>/ (stage lives there)."""
    t0 = task_of(day); root = T12 / "days" / day
    w = json.loads((MC.RUNS / SET / day / "window.json").read_text())
    t = dict(kind="mearec", rec=REC, part="h1", day=day, set=SET, source=t0["source"], gt=t0["gt"], fs=t0["fs"],
             n_saved=t0["n_saved"], gain_uv=t0["gain_uv"], perm=w["perm"], start=0, stop=t0["stop"] - t0["start"],
             real_run=str(MC.RUNS / SET / day))
    rd = root / "runs" / REC / "h1"; rd.mkdir(parents=True, exist_ok=True)
    for f in ("sorter_output", "units.csv", "RawWaveforms", "qc.csv"):
        if not os.path.lexists(rd / f):
            os.symlink(MC.RUNS / SET / day / f, rd / f)
    shim = SimpleNamespace(ROOT=root, RUNS=root / "runs", WORK=root / "work", tasks=lambda: [t], task=lambda i: t,
                           run_dir=lambda x: root / "runs" / x["rec"] / x["part"],
                           work_dir=lambda x: root / "work" / x["rec"] / x["part"])
    return shim, t


def stage_dir(day):
    return T12 / "days" / day / "runs" / REC / "h1" / "stage"


def step_stage(day, threads=4):
    import mcs_track as MT
    shim, t = day_shim(day)
    M_ = MT.patch(shim)
    U = qc_units(day)
    out = shim.run_dir(t) / "stage"
    if (out / "snippets.npz").exists():
        print(f"[stage] exists: {out}", flush=True)
    else:
        so = MC.RUNS / SET / day / "sorter_output"
        st = np.load(so / "spike_times.npy").ravel().astype(np.int64)
        sc = np.load(so / "spike_clusters.npy").ravel().astype(np.int64)
        M_.XS.stage(t, U, st, sc, out, src=MT.ChronicSource(t))
    import torch
    torch.set_num_threads(threads)
    M_.XN.run(out / "snippets.npz", t, "cuda" if torch.cuda.is_available() else "cpu")
    day_caches(day)


def day_caches(day):
    """per-day pieces every pair is cut from: UnitMatch ks dir, SLT histograms (whole day + CV halves in time), and
    pyDANT mean waveforms (uV, n x 384 x 82), all in sorted cluster_id order."""
    root = T12 / "days" / day
    U = qc_units(day); U.to_csv(root / "units.csv", index=False)
    rd = MC.RUNS / SET / day; so = rd / "sorter_output"
    kd = root / "um" / "ks"; (kd / "RawWaveforms").mkdir(parents=True, exist_ok=True)
    np.save(kd / "channel_positions.npy", np.load(so / "channel_positions.npy").astype(np.float64))
    with open(kd / "cluster_group.tsv", "w") as f:
        f.write("cluster_id\tgroup\n")
        for u in U.cluster_id:
            f.write(f"{u}\tgood\n")
    for u in U.cluster_id:
        dst = kd / "RawWaveforms" / f"Unit{u}_RawSpikes.npy"
        if not dst.exists():
            os.symlink(rd / "RawWaveforms" / f"Unit{u}_RawSpikes.npy", dst)
    if not (root / "slt_hist.npz").exists():
        z = np.load(stage_dir(day) / "snippets.npz"); s = np.load(stage_dir(day) / "slt_nnv4.npz")
        cl, atom, w = z["cluster_id"], s["source_temporal_atom"].astype(np.int64), s["source_weight"].astype(np.float64)
        H, Hcv = np.zeros((len(U), M)), np.zeros((len(U), 2, M))
        for i, u in enumerate(U.cluster_id):          # xd_slt_inputs.hists
            r = np.flatnonzero(cl == u)
            cv = np.zeros(len(r), int); cv[(len(r) + 1) // 2:] = 1
            a, ww = atom[r], w[r]; act = a >= 0
            cvr = np.broadcast_to(cv[:, None], a.shape)
            H[i] = np.bincount(a[act], weights=ww[act], minlength=M)
            Hcv[i] = np.bincount(cvr[act] * M + a[act], weights=ww[act], minlength=2 * M).reshape(2, M)
        assert (H.sum(1) > 0).all() and (Hcv.sum(2) > 0).all(), f"{day}: unit without SLT mass"
        np.savez(root / "slt_hist.npz", H=H, Hcv=Hcv, cluster_id=U.cluster_id.values)
    if not (root / "dant_wave.npy").exists():
        W = np.stack([np.load(rd / "RawWaveforms" / f"Unit{u}_RawSpikes.npy").mean(-1).T * UV for u in U.cluster_id])
        np.save(root / "dant_wave.npy", W.astype(np.float32))
    print(f"[caches] {day}: {len(U)} units -> {root}", flush=True)


# ---------------------------------------------------------------- per pair
def pair_inputs(a, b):
    """UnitMatch / DeepUnitMatch / pyDANT inputs for the pair, in the layout xd_um.py, dum_run.py and
    xd_run_trackers.sh read (<root>/um_input/<rec>h1|h2/ks, slt/<rec>.npz, dant_input/<rec>, dant_settings)."""
    import sys as _s
    _s.path.insert(0, "/scratch/tjv235/lab_research/fall_2026/ICLR_push/al032_NN/code")
    from export_dominant_matrices import fisher_matrix
    p = f"{a}_{b}"
    for sub in ("um_input", "slt", "dant_input", "dant_settings", "units", "logs"):
        (T12 / sub).mkdir(parents=True, exist_ok=True)
    for h, d in (("h1", a), ("h2", b)):
        ln = T12 / "um_input" / f"{p}{h}"
        if not os.path.lexists(ln):
            os.symlink(Path("..") / "days" / d / "um", ln)
    Us = [pd.read_csv(T12 / "days" / d / "units.csv") for d in (a, b)]
    Zs = [np.load(T12 / "days" / d / "slt_hist.npz") for d in (a, b)]
    for U, Z in zip(Us, Zs):
        assert np.array_equal(U.cluster_id.values, Z["cluster_id"])
    H = np.concatenate([Z["H"] for Z in Zs]); Hcv = np.concatenate([Z["Hcv"] for Z in Zs])
    sid = np.r_[np.zeros(len(Us[0]), np.int64), np.ones(len(Us[1]), np.int64)]
    oid = np.r_[Us[0].cluster_id.values, Us[1].cluster_id.values].astype(np.int64)
    if not (T12 / "slt" / f"{p}.npz").exists():
        pr = Hcv / Hcv.sum(2, keepdims=True); e = np.sqrt(pr); e /= np.linalg.norm(e, axis=2, keepdims=True)
        np.savez(T12 / "slt" / f"{p}.npz", weighted_sqrt_cosine_embedding_cv=e.astype(np.float32),
                 weighted_valid_cv=np.ones((len(H), 2), bool), session_id=sid, original_ids=oid)
    dd = T12 / "dant_input" / p
    if not (dd / "SLT_similarity_matrix_wgtsqrt_fisherz.npy").exists():
        (dd / "spike_times").mkdir(parents=True, exist_ok=True)
        rows, k = [], 0
        for hi, (h, d, U) in enumerate(zip(("h1", "h2"), (a, b), Us)):
            so = MC.RUNS / SET / d / "sorter_output"; fs = task_of(d)["fs"]
            st = np.load(so / "spike_times.npy").ravel().astype(np.int64)
            sc = np.load(so / "spike_clusters.npy").ravel().astype(np.int64)
            o = np.argsort(sc, kind="stable"); st, sc = st[o], sc[o]
            lo = np.searchsorted(sc, U.cluster_id.values); hi_ = np.searchsorted(sc, U.cluster_id.values, "right")
            for u, i0, i1 in zip(U.cluster_id.values, lo, hi_):
                np.save(dd / "spike_times" / f"Unit{k}.npy", np.sort(st[i0:i1]).astype(np.float64) / fs * 1000)
                rows.append(dict(dant_index=k, half=h, cluster_id=int(u))); k += 1
        np.save(dd / "waveform_all.npy", np.concatenate([np.load(T12 / "days" / d / "dant_wave.npy") for d in (a, b)]).astype(np.float64))
        np.save(dd / "session_index.npy", sid + 1)
        chpos = np.load(T12 / "days" / a / "um" / "ks" / "channel_positions.npy")
        np.save(dd / "channel_locations.npy", chpos)
        np.save(dd / "channel_shanks.npy", np.zeros(len(chpos), np.int64))
        with open(dd / "units.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        np.save(dd / "SLT_similarity_matrix_wgtsqrt_fisherz.npy", fisher_matrix(H).astype(np.float32))
    stf = T12 / "dant_settings" / f"slt_{p}.json"
    if not stf.exists():
        st_ = copy.deepcopy(json.loads(PLAIN.read_text()))
        st_["clustering"]["features"] = ["Waveform", "AutoCorr", "SLT"]
        st_["clustering"]["slt_similarity_path"] = str(dd / "SLT_similarity_matrix_wgtsqrt_fisherz.npy")
        stf.write_text(json.dumps(st_, indent=1))
    tmp = T12 / "units" / f".{p}.{os.getpid()}.csv"   # atomic: the pairs and dant arrays may both get here
    pd.concat([U.assign(half=h, part=d) for U, h, d in zip(Us, ("h1", "h2"), (a, b))])[
        ["half", "part", "cluster_id", "n_spikes", "peak_channel"]].to_csv(tmp, index=False)
    os.replace(tmp, T12 / "units" / f"{p}.csv")
    return p


def joint_inputs():
    """pyDANT inputs for ONE run over all days at once (2026-11-24, the fair pyDANT test: pyDANT fits motion across
    all sessions jointly, while the pairwise runs fail above ~21 um offset). Same files and per-day units as
    pair_inputs' dant_input/<pair>; session_index 1..n_days in day order; units.csv 'half' = day name.
    waveform_all is written day by day into a memmap (~2.6 GB float64), so this fits on a small node."""
    import sys as _s
    _s.path.insert(0, "/scratch/tjv235/lab_research/fall_2026/ICLR_push/al032_NN/code")
    from export_dominant_matrices import fisher_matrix
    dd = T12 / "dant_input" / JOINT
    if (dd / ".complete").exists():
        print(f"[joint] inputs exist: {dd}", flush=True); return
    t0 = time.time()
    (dd / "spike_times").mkdir(parents=True, exist_ok=True)
    D = days()
    Us = [pd.read_csv(T12 / "days" / d / "units.csv") for d in D]
    Zs = [np.load(T12 / "days" / d / "slt_hist.npz") for d in D]
    for U, Z in zip(Us, Zs):
        assert np.array_equal(U.cluster_id.values, Z["cluster_id"])
    chpos = np.load(T12 / "days" / D[0] / "um" / "ks" / "channel_positions.npy")
    for d in D[1:]:
        assert np.array_equal(chpos, np.load(T12 / "days" / d / "um" / "ks" / "channel_positions.npy")), d
    n = sum(len(U) for U in Us)
    shp = np.load(T12 / "days" / D[0] / "dant_wave.npy", mmap_mode="r").shape[1:]
    W = np.lib.format.open_memmap(dd / "waveform_all.npy", mode="w+", dtype=np.float64, shape=(n,) + shp)
    rows, sess, k = [], [], 0
    for s, (d, U) in enumerate(zip(D, Us), start=1):
        so = MC.RUNS / SET / d / "sorter_output"; fs = task_of(d)["fs"]
        st = np.load(so / "spike_times.npy").ravel().astype(np.int64)
        sc = np.load(so / "spike_clusters.npy").ravel().astype(np.int64)
        o = np.argsort(sc, kind="stable"); st, sc = st[o], sc[o]
        lo = np.searchsorted(sc, U.cluster_id.values); hi_ = np.searchsorted(sc, U.cluster_id.values, "right")
        w = np.load(T12 / "days" / d / "dant_wave.npy"); assert len(w) == len(U), d
        W[k:k + len(U)] = w
        for u, i0, i1 in zip(U.cluster_id.values, lo, hi_):
            np.save(dd / "spike_times" / f"Unit{k}.npy", np.sort(st[i0:i1]).astype(np.float64) / fs * 1000)
            rows.append(dict(dant_index=k, half=d, cluster_id=int(u))); sess.append(s); k += 1
        print(f"[joint] {d}: {len(U)} units ({time.time() - t0:.0f}s)", flush=True)
    W.flush(); del W
    np.save(dd / "session_index.npy", np.array(sess, np.int64))
    np.save(dd / "channel_locations.npy", chpos)
    np.save(dd / "channel_shanks.npy", np.zeros(len(chpos), np.int64))
    with open(dd / "units.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    np.save(dd / "SLT_similarity_matrix_wgtsqrt_fisherz.npy",
            fisher_matrix(np.concatenate([Z["H"] for Z in Zs])).astype(np.float32))
    st_ = copy.deepcopy(json.loads(PLAIN.read_text()))
    st_["clustering"]["features"] = ["Waveform", "AutoCorr", "SLT"]
    st_["clustering"]["slt_similarity_path"] = str(dd / "SLT_similarity_matrix_wgtsqrt_fisherz.npy")
    (T12 / "dant_settings").mkdir(exist_ok=True)
    (T12 / "dant_settings" / f"slt_{JOINT}.json").write_text(json.dumps(st_, indent=1))
    (dd / ".complete").write_text(json.dumps(dict(n_units=n, days=D, built=time.strftime("%F %T"))))
    print(f"[joint] {n} units, {len(D)} sessions -> {dd} ({time.time() - t0:.0f}s)", flush=True)


def run_v1(a, b):
    """mcs_track.py motion + match + score for the pair, with the per-day stage dirs symlinked in."""
    import mcs_track as MT
    root = T12 / "v1" / f"{a}_{b}"
    if (root / "score.json").exists():
        print(f"[v1] {a}_{b}: exists", flush=True); return
    T = []
    for k, (part, d) in enumerate(zip(MT.PARTS, (a, b))):
        shim_d, td = day_shim(d)
        n = td["stop"]
        T.append(dict(td, part=part, start=k * n, stop=(k + 1) * n))
        rd = root / "runs" / REC / part; rd.mkdir(parents=True, exist_ok=True)
        for f in ("sorter_output", "units.csv", "RawWaveforms", "qc.csv"):
            if not os.path.lexists(rd / f):
                os.symlink(MC.RUNS / SET / d / f, rd / f)
        if not os.path.lexists(rd / "stage"):
            os.symlink(stage_dir(d), rd / "stage")
    shim = SimpleNamespace(ROOT=root, RUNS=root / "runs", WORK=root / "work", tasks=lambda: list(T),
                           task=lambda i: T[i], run_dir=lambda t: root / "runs" / t["rec"] / t["part"],
                           work_dir=lambda t: root / "work" / t["rec"] / t["part"])
    M_ = MT.patch(shim)
    MT.units_table(shim, T)
    t0 = time.time()
    M_.XM.estimate([REC])
    MT.step_match(M_, shim, T)
    MT.step_score(shim, T, "ks")
    print(f"[v1] {a}_{b} done ({time.time() - t0:.0f}s)", flush=True)


def run_um_dant(p, nj, trackers):
    """trackers: 'um' = UnitMatch none+add; 'dant' = pyDANT plain+slt, or one arm via 'dant_plain' / 'dant_slt'.
    A single space (not '') switches a list off: xd_run_trackers.sh uses ${VAR:-default}, which fills in ''.
    BLAS threads = 1 here (2026-11-24): pyDANT's joblib workers inherit OMP_NUM_THREADS, and with it = n_jobs
    the 11-23 run had 8 workers x 8 threads on 8 cores (waveform features 1.6 units/s vs 3.3 in ExtraDatasets_GT)."""
    arms = [x for x in ("plain", "slt") if "dant" in trackers or f"dant_{x}" in trackers]
    env = dict(os.environ, TR=str(T12), UM_MODES="none add" if "um" in trackers else " ",
               DANT_ARMS=" ".join(arms) or " ", NJ=str(nj),
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    subprocess.run(["bash", str(XDC / "xd_run_trackers.sh"), p], env=env, check=False)


def run_dum(p):
    if all((T12 / "runs" / f"dum6_{arm}" / p / "MatchProb.npy").exists() for arm in ("none", "add")):
        print(f"[dum] {p}: exists", flush=True); return
    code = (f"import sys; sys.path.insert(0, {str(ST / 'DeepUnitMatch_GT' / 'code')!r}); import dum_run as D; "
            f"D.TESTS['mcs12'] = ({str(T12)!r}, 'um_input/{{day}}{{h}}/ks', 1); "
            f"import torch, os; torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '2'))); "
            f"D.run('mcs12', {p!r}, ['none', 'add'], 'm6_2')")
    with open(T12 / "logs" / f"dum6_{p}.log", "w") as f:
        subprocess.run([PY, "-c", code], stdout=f, stderr=subprocess.STDOUT, check=False)


def run_pair(a, b, trackers, nj):
    t0 = time.time()
    p = pair_inputs(a, b)
    print(f"[pair] {p}: inputs ready ({time.time() - t0:.0f}s)", flush=True)
    if "v1" in trackers and not (T12 / "v1" / p / "score.json").exists():
        with open(T12 / "logs" / f"v1_{p}.log", "w") as f:   # own process: memory back after each pair
            r = subprocess.run([PY, "-u", __file__, "v1", a, b], stdout=f, stderr=subprocess.STDOUT)
        if r.returncode:
            print(f"[v1] FAILED {p} (logs/v1_{p}.log)", flush=True)
    if any(t == "um" or t.startswith("dant") for t in trackers):
        run_um_dant(p, nj, trackers)
    if "dum" in trackers:
        run_dum(p)
    print(f"[pair] {p} done ({time.time() - t0:.0f}s)", flush=True)


# ---------------------------------------------------------------- scoring
def preds(p, folder):
    if folder == "v1":
        R = pd.read_csv(T12 / "v1" / p / "result.csv"); R = R[R.accepted]
        return set(zip(R.unit_a.astype(int), R.unit_b.astype(int)))
    if "@" in folder:   # one pyDANT run over all days: the pair's two days, linked if they share a cluster
        arm, rec = folder.split("@"); a, b = p.split("_")
        U = pd.read_csv(T12 / "dant_input" / rec / "units.csv")
        U["cl"] = np.load(T12 / "runs" / arm / rec / "IdxCluster.npy").ravel().astype(int)[U.dant_index]
        U = U[U.cl != -1]
        m = U[U.half == a].merge(U[U.half == b], on="cl")
        return set(zip(m.cluster_id_x.astype(int), m.cluster_id_y.astype(int)))
    d = T12 / "runs" / folder / p
    if folder.startswith("dant"):
        U = pd.read_csv(T12 / "dant_input" / p / "units.csv")
        U["cl"] = np.load(d / "IdxCluster.npy").ravel().astype(int)[U.dant_index]
        U = U[U.cl != -1]
        m = U[U.half == "h1"].merge(U[U.half == "h2"], on="cl")
        return set(zip(m.cluster_id_x.astype(int), m.cluster_id_y.astype(int)))
    P = np.load(d / "MatchProb.npy"); P = (P + P.T) / 2          # xd_score.um: top-1 per day-A unit, P > 0.5
    z = np.load(d / "UniqueIDs.npz"); sid, oid = z["session_id"].ravel(), z["original_ids"].ravel()
    ia, ib = np.flatnonzero(sid == 0), np.flatnonzero(sid == 1)
    Q = P[np.ix_(ia, ib)]; j = Q.argmax(1); keep = Q[np.arange(len(ia)), j] > 0.5
    return set(zip(oid[ia[keep]].astype(int).tolist(), oid[ib[j[keep]]].astype(int).tolist()))


def step_score():
    import mcs_gt as G
    from xd_score import score
    Ug = pd.read_csv(MC.ROOT / "gt" / f"{SET}_units.csv")
    rows, missing = [], []
    for a, b in all_pairs():
        p = f"{a}_{b}"
        if not (T12 / "units" / f"{p}.csv").exists():
            missing.append((p, "inputs")); continue
        U = pd.read_csv(T12 / "units" / f"{p}.csv")
        in1, in2 = set(U.cluster_id[U.half == "h1"]), set(U.cluster_id[U.half == "h2"])
        P, N = G.day_pairs(Ug, a, b)
        pairs = {(x, y) for x, y in zip(P.cluster_a, P.cluster_b) if x in in1 and y in in2}
        nop1 = {c for d, c in zip(N.day, N.cluster_id) if d == a and c in in1}
        nop2 = {c for d, c in zip(N.day, N.cluster_id) if d == b and c in in2}
        for m, folder in METHODS.items():
            try:
                pr = preds(p, folder)
            except FileNotFoundError:
                missing.append((p, m)); continue
            rows.append(dict(pair=p, day_a=a, day_b=b, gap=int(b[3:]) - int(a[3:]), method=m,
                             units_a=len(in1), units_b=len(in2), **score(pr, pairs, nop1, nop2)))
    D = pd.DataFrame(rows)
    # probe offset between the two days (sets/<set>/<day>/meta.json). 11-24: recall follows the offset modulo the
    # NP1 checkerboard (rows 20 um apart, x-pattern repeats every 40 um), not the day gap: phase 0 = a shift that
    # lands on the same pattern, 20 = the worst case. pyDANT instead stops matching above ~|offset| 21 um.
    off = {d: json.loads((MC.SETS / SET / d / "meta.json").read_text())["offset_um"] for d in days()}
    D["offset_diff_um"] = (D.day_a.map(off) - D.day_b.map(off)).abs().round(2)
    D["offset_phase_um"] = np.minimum(D.offset_diff_um % 40, 40 - D.offset_diff_um % 40).round(2)
    out = T12 / "results"; out.mkdir(exist_ok=True)
    cols = ["true_pairs", "found", "wrong", "no_partner_units", "no_partner_matched", "matches_made"]

    def rates(S):
        S["recall"] = (S.found / S.true_pairs).round(4)
        S["accuracy"] = (S.found / (S.found + S.wrong + S.no_partner_matched)).round(4)
        return S
    rates(D).to_csv(out / "per_pair.csv", index=False)
    order = list(METHODS)
    S = D.groupby("method")[cols].sum(); S["pairs"] = D.groupby("method").size(); S = rates(S).loc[[m for m in order if m in S.index]]
    S.to_csv(out / "summary.csv")
    G_ = rates(D.groupby(["method", "gap"])[cols].sum()).reset_index()
    G_.to_csv(out / "by_gap.csv", index=False)
    pd.set_option("display.width", 220)
    print(S.to_string())
    print("\nrecall by days apart (gap = day index difference)")
    print(G_.pivot(index="gap", columns="method", values="recall")[[m for m in order if m in S.index]].to_string())
    print("\naccuracy by days apart")
    print(G_.pivot(index="gap", columns="method", values="accuracy")[[m for m in order if m in S.index]].to_string())
    D["phase_bin"] = pd.cut(D.offset_phase_um, [-0.1, 7, 14, 20.1], labels=["0-7", "7-14", "14-20"]).astype(str)
    Ph = rates(D.groupby(["method", "phase_bin"])[cols].sum()); Ph["pairs"] = D.groupby(["method", "phase_bin"]).size()
    Ph = Ph.reset_index(); Ph.to_csv(out / "by_offset_phase.csv", index=False)
    for v in ("recall", "accuracy", "pairs"):
        print(f"\n{v} by probe-offset phase (|offset A - offset B| mod 40 um, folded to 0-20)")
        print(Ph.pivot(index="phase_bin", columns="method", values=v).loc[["0-7", "7-14", "14-20"],
              [m for m in order if m in S.index]].to_string())
    for m in order:
        x = D[D.method == m]
        if len(x) > 2:
            print(f"  {m:21s} corr(recall, phase) {x.recall.corr(x.offset_phase_um):+.2f}  "
                  f"corr(recall, |offset|) {x.recall.corr(x.offset_diff_um):+.2f}  corr(recall, gap) "
                  f"{x.recall.corr(x.gap):+.2f}  n={len(x)}")
    if missing:
        print(f"\nmissing: {len(missing)} (pair, method), e.g. {missing[:6]}")
        pd.DataFrame(missing, columns=["pair", "what"]).to_csv(out / "missing.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["stage", "pairs", "pair", "v1", "score", "caches", "joint"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--every", type=int, default=22)
    ap.add_argument("--trackers", default="v1,um,dant,dum")
    ap.add_argument("--nj", type=int, default=int(os.environ.get("NJ", "4")))
    a = ap.parse_args()
    T12.mkdir(parents=True, exist_ok=True)
    if a.cmd == "stage":
        step_stage(a.args[0], threads=a.nj)
    elif a.cmd == "caches":
        for d in a.args or days():
            day_caches(d)
    elif a.cmd == "v1":
        run_v1(a.args[0], a.args[1])
    elif a.cmd == "pair":
        run_pair(a.args[0], a.args[1], a.trackers.split(","), a.nj)
    elif a.cmd == "pairs":
        P = all_pairs()[int(a.args[0])::a.every]
        print(f"[pairs] task {a.args[0]}: {[f'{x}_{y}' for x, y in P]}", flush=True)
        for x, y in P:
            run_pair(x, y, a.trackers.split(","), a.nj)
    elif a.cmd == "score":
        step_score()
    elif a.cmd == "joint":   # joint [inputs] [--trackers dant_plain|dant_slt|dant]: pyDANT on all days at once
        joint_inputs()
        if a.args[:1] != ["inputs"]:
            tr = [t for t in a.trackers.split(",") if t.startswith("dant")] or ["dant"]
            print(f"[joint] pyDANT {tr} on {JOINT}", flush=True)
            run_um_dant(JOINT, a.nj, tr)


if __name__ == "__main__":
    main()
