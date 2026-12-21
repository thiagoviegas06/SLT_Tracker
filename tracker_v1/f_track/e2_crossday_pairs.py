"""E2 step 0: cross-day pairs for the z-consistency test (EVALUATION LABELS ONLY).

Pairs = same-neuron links that BOTH vanilla pyDANT (12-session run) and UnitMatch shankfix
(intermediate UIDs) make between two of the chosen sessions; one-to-one pairs only.
Probe motion per shank = difference of vanilla pyDANT's per-session motion constants.
Neither enters any fit; they are used only to score the fits.
"""
import argparse
import os

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
MAPPING = os.path.join(ROOT, "DANT/dant_al032/data/al032_all12/unit_mapping.csv")
DANT_V = os.path.join(ROOT, "DANT/dant_al032/runs/al032_all12_multishank_staged")
UM = os.path.join(ROOT, "DANT/unitmatch_shankfix/runs/al032_all12_shankfix/UniqueIDs.npz")


def pairs(g, s, a, b):
    out = set()
    for lab in np.unique(g[g >= 0]):
        m = np.flatnonzero(g == lab)
        out.update((int(i), int(j)) for i in m[s[m] == a] for j in m[s[m] == b])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", type=int, nargs="+", default=[0, 1, 3, 4], help="session_id0 values")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    um = pd.read_csv(MAPPING)
    assert (um.dant_index == np.arange(len(um))).all() and (um.dant_index == um.unitmatch_index).all()
    s = um.session_id0.to_numpy()
    g_d = np.load(os.path.join(DANT_V, "IdxCluster.npy")).ravel().astype(int)
    g_u = np.asarray(np.load(UM)["intermediate"]).astype(int)
    mc = np.array([np.load(os.path.join(DANT_V, f"Shank{k}/motion_constant.npy")).ravel() for k in range(4)])

    rows = []
    S = sorted(a.sessions)
    for ia, sa in enumerate(S):
        for sb in S[ia + 1:]:
            ag = pairs(g_d, s, sa, sb) & pairs(g_u, s, sa, sb)
            ii = pd.Series([p[0] for p in ag]).value_counts()
            jj = pd.Series([p[1] for p in ag]).value_counts()
            for i, j in sorted(ag):
                if ii[i] > 1 or jj[j] > 1:
                    continue
                ra, rb = um.iloc[i], um.iloc[j]
                assert ra.shank == rb.shank
                k = int(ra.shank)
                rows.append(dict(sess_a=sa, sess_b=sb, date_a=ra.session_date, date_b=rb.session_date,
                                 unit_a=int(ra.kilosort_cluster_id), unit_b=int(rb.kilosort_cluster_id),
                                 dant_a=i, dant_b=j, shank=k,
                                 motion_um=float(mc[k, sb] - mc[k, sa])))
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    df.to_csv(a.out, index=False)
    print(df.groupby(["sess_a", "sess_b"]).agg(n=("shank", "size"),
                                                 motion=("motion_um", lambda x: f"{x.min():+.0f}..{x.max():+.0f}")))
    for sd, g in pd.concat([df[["sess_a", "date_a", "unit_a"]].set_axis(["s", "d", "u"], axis=1),
                            df[["sess_b", "date_b", "unit_b"]].set_axis(["s", "d", "u"], axis=1)]).groupby(["s", "d"]):
        print(f"session {sd[0]} ({sd[1]}): {g.u.nunique()} units in pairs")


if __name__ == "__main__":
    main()
