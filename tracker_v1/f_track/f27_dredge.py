"""F2.7: DREDge motion (spike rasters, no matching) as the cross-day correction of the proxy matcher.

F2.6: the matching-based scan and pyDANT's motion (fitted to pyDANT's own matched units) disagree by ~25 um across
11-22 -> 12-13. DREDge is independent of both: it registers depth x log-amplitude spike rasters between time bins.
Stage dredge (per shank, own 96 contacts only): every Kilosort spike (all clusters, no labels) of sessions 0-4 (incl.
session 2 = 12-03, inside the gap), per-spike KS depth and amplitude (uV), sessions concatenated in time;
spikeinterface dredge_ap, rigid and nonrigid, BIN_S bins, every pair of bins compared (time_horizon_s=None).
Stage score: per session and shank the median displacement over the session's bins (rigid: a number; nonrigid: a
function of depth). Edge a -> b offset of B's depth = disp_b - disp_a (nonrigid: at each B unit's depth). For EVERY
variant the other scalar offsets (x, log amp, width, log rate) are re-estimated with the depth fixed, from mutual-best
pairs at log-odds > 0 (N_ITER rounds), so variants differ only in depth. Variants: dredge_rigid, dredge_nonrigid,
scan_joint (F2.6), pydant_ref (evaluation reference only). Scored with f25_triangles.main (sessions 0/1/3/4).
Usage: python code/f27_dredge.py --stage dredge | score -> runs/f27_dredge/, reports/figures/f27/
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, "code")
from f21_proxy import FEATS, SCAL, TEST, half, raw_dist  # noqa: E402
from f26_motion import apply, mutual_pos  # noqa: E402

OUT, FIG = "runs/f27_dredge", "reports/figures/f27"
DATA = "/scratch/am15577/UnitMatch/Data/AL032_raw_neuropixels_with_ks"
NAMES = {0: "AL032_2019-11-21", 1: "AL032_2019-11-22", 2: "AL032_2019-12-03", 3: "AL032_2019-12-13", 4: "AL032_2020-01-07"}
SHANKS = TEST                                                          # test shanks only (2 CPUs)
BIN_S, MAX_DISP, WIN_STEP, WIN_SCALE = 10.0, 100.0, 150.0, 150.0
N_ITER = 3


def load_spikes():
    """per session: (t_s, depth_um, amp_uV, shank) of every Kilosort spike with a finite depth."""
    out = {}
    for s, nm in NAMES.items():
        d = f"{DATA}/{nm}/ks/ibl_format/"
        t = np.load(d + "spikes.times.npy").ravel(); y = np.load(d + "spikes.depths.npy").ravel()
        a = np.abs(np.load(d + "spikes.amps.npy").ravel()) * 1e6
        cl = np.load(d + "spikes.clusters.npy").ravel(); cc = np.load(d + "clusters.channels.npy").ravel()
        lc = np.load(d + "channels.localCoordinates.npy")
        sh = (lc[cc[cl], 0] // 200).astype(int)
        ok = np.isfinite(y) & np.isfinite(a)
        out[s] = (t[ok], y[ok], a[ok], sh[ok], lc, float(t.max()) + 1.0, float(1 - ok.mean()))
    return out


def stage_dredge():
    from spikeinterface.core import generate
    from spikeinterface.sortingcomponents.motion.dredge import dredge_ap
    import probeinterface
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    SP = load_spikes()
    sess = sorted(SP)
    starts = np.cumsum([0.0] + [SP[s][5] for s in sess[:-1]])
    print("spikes per session: " + ", ".join(f"{s}: {len(SP[s][0]):,} (NaN depth dropped {SP[s][6]:.1%})" for s in sess),
          flush=True)
    lc = SP[sess[0]][4]
    for k in SHANKS:
        chs = np.flatnonzero(lc[:, 0] // 200 == k)
        T = np.concatenate([SP[s][0][SP[s][3] == k] + st for s, st in zip(sess, starts)])
        Y = np.concatenate([SP[s][1][SP[s][3] == k] for s in sess])
        A = np.concatenate([SP[s][2][SP[s][3] == k] for s in sess])
        o = np.argsort(T, kind="stable"); T, Y, A = T[o], Y[o], A[o]
        fs = 30000.0
        rec = generate.generate_recording(num_channels=len(chs), sampling_frequency=fs, durations=[float(T.max()) + 1.0])
        probe = probeinterface.Probe(ndim=2)
        probe.set_contacts(positions=lc[chs], shapes="square", shape_params={"width": 12})
        probe.set_device_channel_indices(np.arange(len(chs)))
        rec = rec.set_probe(probe)
        peaks = np.zeros(len(T), dtype=[("sample_index", "int64"), ("channel_index", "int64"), ("amplitude", "float64"),
                                        ("segment_index", "int64")])
        peaks["sample_index"] = np.round(T * fs).astype(np.int64)
        peaks["amplitude"] = -A
        locs = np.zeros(len(T), dtype=[("x", "float64"), ("y", "float64")]); locs["y"] = Y
        for rigid in (True, False):
            t1 = time.time()
            kw = dict(rigid=rigid, bin_s=BIN_S, bin_um=1.0, max_disp_um=MAX_DISP, time_horizon_s=None,
                      progress_bar=False, extra_outputs=False)
            if not rigid:
                kw.update(win_step_um=WIN_STEP, win_scale_um=WIN_SCALE)
            motion = dredge_ap(rec, peaks, locs, **kw)
            disp = motion.displacement[0] if isinstance(motion.displacement, (list, tuple)) else motion.displacement
            tb = motion.temporal_bins_s[0] if isinstance(motion.temporal_bins_s, (list, tuple)) else motion.temporal_bins_s
            tag = "rigid" if rigid else "nonrigid"
            np.savez(f"{OUT}/motion_shank{k}_{tag}.npz", displacement=np.asarray(disp, float), t=np.asarray(tb, float),
                     spatial_bins_um=np.asarray(motion.spatial_bins_um, float), starts=starts, sessions=np.array(sess),
                     durations=np.array([SP[s][5] for s in sess]))
            print(f"shank {k} {tag}: {len(T):,} spikes, disp {np.asarray(disp).shape} ({time.time() - t1:.0f}s)", flush=True)
    json.dump(dict(sessions=NAMES, bin_s=BIN_S, max_disp_um=MAX_DISP, win_step_um=WIN_STEP, win_scale_um=WIN_SCALE,
                   time_horizon_s=None, seconds=time.time() - t0), open(f"{OUT}/config_dredge.json", "w"), indent=1)


def session_disp(k, tag):
    """{session: f(depth) -> median displacement over that session's bins}."""
    z = np.load(f"{OUT}/motion_shank{k}_{tag}.npz")
    D, t, yb = z["displacement"], z["t"], z["spatial_bins_um"]
    D = D.reshape(len(t), -1)
    out = {}
    for s, st, du in zip(z["sessions"], z["starts"], z["durations"]):
        m = (t >= st) & (t < st + du)
        med = np.median(D[m], 0)
        out[int(s)] = (lambda y, med=med: np.full(np.shape(y), float(med[0]))) if D.shape[1] == 1 else \
            (lambda y, med=med: np.interp(y, yb, med))
    return out


def refine(PA, PB, mA, mB, score, dB):
    """other scalar offsets re-estimated with B's depth offsets fixed at dB (per B unit)."""
    PAk = {f: PA[f][mA] for f in FEATS}
    off = {f: 0.0 for f in SCAL}; off["depth"] = dB
    for _ in range(N_ITER):
        i, j = mutual_pos(score(raw_dist(PAk, apply(PA, PB, mA, mB, off))))
        if len(i) >= 3:
            off.update({f: float(np.median(PB[f][mB][j] - PA[f][mA][i])) for f in SCAL if f != "depth"})
    return off, len(i)


def stage_score():
    import f25_triangles as F25
    t0 = time.time()
    TB, score = F25.load_tables()
    SESS = F25.SESS
    E2 = pd.read_csv("runs/e2_crossday/pairs.csv")
    SJ = pd.read_csv("runs/f26_motion/depth_offsets.csv")
    SD = {k: {tag: session_disp(k, tag) for tag in ("rigid", "nonrigid")} for k in TEST}

    # session trajectories (median over the shank's windows / rigid), relative to session 0
    traj = []
    for k in TEST:
        for tag in ("rigid", "nonrigid"):
            z = np.load(f"{OUT}/motion_shank{k}_{tag}.npz"); yb = z["spatial_bins_um"]
            for s in sorted(SD[k][tag]):
                traj.append(dict(shank=k, mode=tag, session=s, date=NAMES[s][6:],
                                 **{f"y{int(y)}": float(SD[k][tag][s](y) - SD[k][tag][0](y)) for y in
                                    (yb if tag == "nonrigid" else [np.median(yb)])}))
    TJ = pd.DataFrame(traj); TJ.to_csv(f"{OUT}/trajectory.csv", index=False)

    DEPTH = {v: {} for v in ("dredge_rigid", "dredge_nonrigid", "scan_joint", "pydant_ref")}
    OFF = {v: {} for v in DEPTH}
    for ia, ib in itertools.combinations(range(len(SESS)), 2):
        sa, sb = SESS[ia], SESS[ib]
        PA, PB = half(TB[ia], 1), half(TB[ib], 0)
        for k in TEST:
            mA, mB = np.flatnonzero(TB[ia]["shank"] == k), np.flatnonzero(TB[ib]["shank"] == k)
            yB = PB["depth"][mB]
            e = E2[(E2.sess_a == sa) & (E2.sess_b == sb) & (E2.shank == k)]
            sj = SJ[(SJ.pair == f"{sa}->{sb}") & (SJ.shank == k)].depth_scan_joint.iloc[0]
            dB = {"dredge_rigid": SD[k]["rigid"][sb](yB) - SD[k]["rigid"][sa](yB),
                  "dredge_nonrigid": SD[k]["nonrigid"][sb](yB) - SD[k]["nonrigid"][sa](yB),
                  "scan_joint": np.full(len(mB), sj), "pydant_ref": np.full(len(mB), float(e.motion_um.median()))}
            for v, d in dB.items():
                OFF[v][(sa, sb, k)] = refine(PA, PB, mA, mB, score, d)[0]
                DEPTH[v][(sa, sb, k)] = float(np.median(d))
    DO = pd.DataFrame([dict(pair=f"{a}->{b}", shank=k, **{v: DEPTH[v][(a, b, k)] for v in DEPTH})
                       for (a, b, k) in DEPTH["scan_joint"]])
    DO.to_csv(f"{OUT}/depth_offsets.csv", index=False)

    PRs, TRs = [], []
    for v, off in OFF.items():
        corr = lambda sa, sb, k, PA, PB, mA, mB, off=off: (apply(PA, PB, mA, mB, off[(sa, sb, k)]),  # noqa: E731
                                                          {f: float(np.median(o)) for f, o in off[(sa, sb, k)].items()}, -1)
        PR, TR, _ = F25.main(corr, out=f"{OUT}/{v}", fig=f"{FIG}/{v}")
        PRs.append(PR.assign(variant=v)); TRs.append(TR.assign(variant=v))
    PR = pd.concat(PRs); TR = pd.concat(TRs); TR["closed_decided"] = TR.closed / (TR.closed + TR.conflict)
    PR.to_csv(f"{OUT}/pairs_all.csv", index=False); TR.to_csv(f"{OUT}/triangles_all.csv", index=False)

    # figure: DREDge trajectories per shank vs the pairwise estimates
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
    for ax, k in zip(axs, TEST):
        for tag, c in (("rigid", "#2a78d6"), ("nonrigid", "#9a6fd0")):
            z = np.load(f"{OUT}/motion_shank{k}_{tag}.npz")
            D = z["displacement"].reshape(len(z["t"]), -1)
            ref = np.median(D[z["t"] < z["durations"][0]], 0)
            for j in range(D.shape[1]):
                ax.plot(z["t"] / 3600, D[:, j] - ref[j], color=c, lw=0.6 if tag == "nonrigid" else 1.2,
                        alpha=0.5 if tag == "nonrigid" else 1, label=tag if j == 0 else None)
            for st in z["starts"][1:]:
                ax.axvline(st / 3600, color="#ccc", lw=0.6)
        z = np.load(f"{OUT}/motion_shank{k}_rigid.npz")
        mid = {int(s): (st + du / 2) / 3600 for s, st, du in zip(z["sessions"], z["starts"], z["durations"])}
        for v, mk, c in (("scan_joint", "o", "#2a9d5c"), ("pydant_ref", "s", "#333")):
            for s in (1, 3, 4):
                ax.scatter(mid[s], DEPTH[v][(0, s, k)], marker=mk, color=c, s=28, zorder=4,
                           label=f"{v} (0→s)" if s == 1 else None)
        ax.set_xticks([mid[s] for s in sorted(mid)]); ax.set_xticklabels([NAMES[s][6:] for s in sorted(mid)])
        ax.set_ylabel("displacement vs 11-21 (µm)"); ax.set_title(f"shank {k}", fontsize=9)
    axs[0].legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(f"{FIG}/f27_trajectory.png", dpi=150); plt.close(fig)

    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
    print("\nDREDge session trajectory (relative to 11-21):\n" + TJ.round(1).to_string(index=False))
    print("\ndepth offsets (median over B units, um):\n" + DO.round(1).to_string(index=False))
    r = PR[PR.rule == "mutual + m1"]
    for col in ("top1", "recall", "good_good_either", "a_matched"):
        print(f"\n{col} (mutual + m1):\n" + r.pivot(index="pair", columns="variant", values=col).round(3).to_string())
    t = TR[TR.rule == "mutual + m1"]
    for col in ("closed", "conflict", "closed_decided"):
        print(f"\ntriangles {col} (mutual + m1):\n" + t.pivot_table(index=["triple", "units"], columns="variant",
                                                                   values=col).round(3).to_string())
    print(f"done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["dredge", "score"], required=True)
    a = ap.parse_args()
    {"dredge": stage_dredge, "score": stage_score}[a.stage]()
