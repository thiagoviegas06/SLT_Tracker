"""Final ground truth used for scoring (11 days, Mar 19 dropped):
- certain pairs: GT pair under BOTH references (ibl full sort and original sort), both units pass hs_unit_qc;
- no-partner units: QC-pass units whose status is no_clean_partner under BOTH references (false-match test).
Writes runs/ground_truth_final/<s>_pairs.csv, <s>_nopartner.csv, summary.csv."""
import sys; from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent)); import hs_config as C
DAYS = sys.argv[1:] or [d for d in C.DAYS if d not in C.EXCLUDE_RESORT]  # AL036: days can be given
out = C.RUNS / "ground_truth_final"; out.mkdir(exist_ok=True); summ = []
for d in DAYS:
    s = f"{C.ANIMAL}_{d}"
    a = pd.read_csv(C.RUNS / f"ground_truth_ibl/{s}_pairs.csv"); b = pd.read_csv(C.RUNS / f"ground_truth_orig/{s}_pairs.csv")
    q = {h: pd.read_csv(C.RUNS / s / h / "qc.csv").set_index("cluster_id")["pass"] for h in ("h1", "h2")}
    m = a.merge(b, on=["h1_cluster", "h2_cluster"], suffixes=("_ibl", "_orig"))
    m = m[m.h1_cluster.map(q["h1"]).fillna(False).astype(bool) & m.h2_cluster.map(q["h2"]).fillna(False).astype(bool)]
    m.to_csv(out / f"{s}_pairs.csv", index=False)
    ui = pd.read_csv(C.RUNS / f"ground_truth_ibl/{s}_units.csv"); uo = pd.read_csv(C.RUNS / f"ground_truth_orig/{s}_units.csv")
    u = ui.merge(uo, on=["half", "cluster_id"], suffixes=("_ibl", "_orig"))
    u = u[(u.status_ibl == "no_clean_partner") & (u.status_orig == "no_clean_partner")]
    u = u[[bool(q[h].get(c, False)) for h, c in zip(u.half, u.cluster_id)]]
    u[["half", "cluster_id"]].to_csv(out / f"{s}_nopartner.csv", index=False)
    summ.append(dict(session=s, h1_pass=int(q["h1"].sum()), h2_pass=int(q["h2"].sum()), certain_pairs=len(m),
                     nopartner_h1=int((u.half == "h1").sum()), nopartner_h2=int((u.half == "h2").sum())))
S = pd.DataFrame(summ); S.to_csv(out / "summary.csv", index=False); print(S.to_string(index=False)); print(S.sum(numeric_only=True).to_dict())
