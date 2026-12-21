"""Leak check for our tracker: same as hs_ours.py, but each unit's channel is the half-sort's OWN peak channel
(runs/<s>/<half>/units.csv), not the modal channel of the original whole-session sort's staged spikes.

The staged spikes carry their original cluster's peak channel, so in hs_ours.py both halves of a true pair read the
same channel 1366 / 1367 times, against 1302 / 1367 when each half-sort picks its own. Here the extraction channel
comes from each half's own sort; spikes whose stored 10-channel block lacks that channel are dropped (as before).
usage: python hs_ours_ownch.py <day> [...]  -> trackers/runs/ours_ownch/<day>.csv
"""
from __future__ import annotations

import inspect
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import hs_ours as H  # noqa: E402  (chdirs into new_localization and sets up its imports)
import hs_config as C  # noqa: E402
import f12_crossday as F12  # noqa: E402
import f21_proxy as F21  # noqa: E402

OWN = {}
src = inspect.getsource(F12.session_units)
OLD = "        ch = int(np.bincount(rec.spike_channels[r]).argmax())\n"
assert src.count(OLD) == 1
src = src.replace(OLD, "        ch = OWN[int(c)]\n")
ns = dict(F12.__dict__); ns["OWN"] = OWN
exec(compile(src, F12.__file__, "exec"), ns)
F21.session_units = ns["session_units"]

_run_day = H.run_day


def run_day(day, rng):
    s = f"{C.ANIMAL}_{day}"
    OWN.clear()
    for h, off in (("h1", 0), ("h2", H.RELABEL)):
        u = pd.read_csv(C.run_dir(s, h) / "units.csv")
        OWN.update({int(c) + off: int(p) for c, p in zip(u.cluster_id, u.peak_channel)})
    return _run_day(day, rng)


H.run_day = run_day
H.OUT = C.ROOT / "trackers" / "runs" / "ours_ownch"

if __name__ == "__main__":
    H.main(sys.argv[1:])
