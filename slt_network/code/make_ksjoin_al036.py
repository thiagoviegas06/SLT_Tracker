"""AL036 pooled-row table (ksjoin), as al031_NN's ksjoin_al031_13sess_good.npz: row i of the pooled good-unit
recording (the row the SLT network parts call spike_index) -> (session_idx, event_row, cluster_id). 2026-11-13.
usage: python make_ksjoin_al036.py   (after staging; run from anywhere)"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/scratch/tjv235/lab_research/fall_2026/ICLR_push/kilosort/ks_localization/code")
import ksfrozen_pooled_data as KP  # noqa: E402
import run_ksfrozen_multipole as RM  # noqa: E402

rec = KP.load_ksfrozen_pooled(mode="bandpass_cmr", good_units_only=True, animal="AL036")
out = Path(__file__).resolve().parents[1] / "runs" / RM.rec_label(rec) / "ksjoin_al036_15sess_good.npz"
out.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(out, session_idx=rec.session_idx, event_rows=rec.event_rows, cluster_id=rec.cluster_id,
                    sessions=np.asarray(rec.sessions), boundaries=np.asarray(rec.boundaries, np.int64))
print(f"{out}: {rec.n_spikes:,} rows, {len(rec.sessions)} sessions")
