"""Rebuild every report figure and table from the saved results in `results/`.

Needs only numpy, pandas and matplotlib; runs in a few seconds on a laptop:

    python scripts/make_figures.py            # writes figures/*.png|pdf and tables/*.md|csv

Every number in the report is computed here from files under `results/` (no number is typed in).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, FIG, TAB = ROOT / "results", ROOT / "figures", ROOT / "tables"

# palette (validated default instance of the dataviz skill, light surface)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GREY, GREY_D, INK, INK2 = "#c4c4c4", "#8c8c8c", "#191919", "#666666"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.titlecolor": INK, "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})

# method labels as written by the scorers -> (tracker, with_slt)
RESORT_ARMS = {
    "SLT_Tracker v1 (ours)": ("Ours, fragment-aware rules, DREDge", "Ours, fragment-aware rules + SLT network, DREDge"),
    "DeepUnitMatch (held-out)": ("DeepUnitMatch, held-out model", "DeepUnitMatch, held-out model + SLT"),
    "UnitMatch": ("UnitMatch", "UnitMatch + SLT"),
    "pyDANT": ("pyDANT", "pyDANT + SLT"),
}


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)


def resort_summary(animal: str) -> pd.DataFrame:
    df = pd.read_csv(RES / f"{animal}_resort" / "summary.csv")
    return df.set_index("method")


# --------------------------------------------------------------------------- fig 1
def fig_slt_gain_resort():
    """Recall without vs with the SLT fingerprint, re-sort test, AL032 and AL036."""
    rows = []
    for animal in ("al032", "al036"):
        s = resort_summary(animal)
        for tracker, (m0, m1) in RESORT_ARMS.items():
            tp = int(s.loc[m1, "certain_pairs"])
            rows.append(dict(animal=animal.upper(), tracker=tracker, true_pairs=tp,
                             found_without=int(s.loc[m0, "found"]), found_with=int(s.loc[m1, "found"]),
                             wrong_with=int(s.loc[m1, "wrong"]), wrong_without=int(s.loc[m0, "wrong"]),
                             nopartner_units=int(s.loc[m1, "no_partner_units"]),
                             nopartner_matched_with=int(s.loc[m1, "no_partner_matched"]),
                             nopartner_matched_without=int(s.loc[m0, "no_partner_matched"])))
    d = pd.DataFrame(rows)
    d["recall_without"] = 100 * d.found_without / d.true_pairs
    d["recall_with"] = 100 * d.found_with / d.true_pairs
    d["gain_pts"] = d.recall_with - d.recall_without
    d["missed_recovered_pct"] = 100 * (d.found_with - d.found_without) / (d.true_pairs - d.found_without)
    made = d.found_with + d.wrong_with + d.nopartner_matched_with
    d["accuracy_with"] = 100 * d.found_with / made

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    order = list(RESORT_ARMS)[::-1]
    for ax, animal in zip(axes, ("AL032", "AL036")):
        sub = d[d.animal == animal].set_index("tracker").loc[order]
        y = np.arange(len(order))
        ax.hlines(y, sub.recall_without, sub.recall_with, color=GREY, lw=3, zorder=1)
        ax.scatter(sub.recall_without, y, s=40, color=GREY_D, zorder=2, label="without SLT")
        ax.scatter(sub.recall_with, y, s=40, color=BLUE, zorder=3, label="with SLT")
        for yi, (_, r) in zip(y, sub.iterrows()):
            txt = "no change" if abs(r.gain_pts) < 0.05 else f"+{r.gain_pts:.1f}"
            ax.text(r.recall_without - 1.0, yi, txt, ha="right", va="center", fontsize=8,
                    color=INK if abs(r.gain_pts) >= 0.05 else INK2, fontweight="bold" if abs(r.gain_pts) >= 0.05 else None)
        ax.set_xlim(62, 101)
        ax.set_title(f"{animal}  ({int(sub.true_pairs.iloc[0]):,} known pairs)", loc="left")
        ax.set_xlabel("known same-neuron pairs found (%)")
        ax.grid(axis="x", color="#ececec", lw=0.8)
        ax.set_axisbelow(True)
    axes[0].set_yticks(np.arange(len(order)), order)
    axes[1].legend(loc="upper left", fontsize=8)
    fig.suptitle("SLT fingerprint raises recall of every published tracker; ours is at ceiling either way",
                 x=0.01, y=1.06, ha="left", fontsize=10, fontweight="bold")
    save(fig, "fig1_slt_gain_resort")
    TAB.mkdir(exist_ok=True)
    d.round(2).to_csv(TAB / "resort_al032_al036.csv", index=False)
    return d


# --------------------------------------------------------------------------- fig 2
def fig_slt_gain_ten_tests():
    """SLT gain for the three published trackers on all ten ground-truth tests (scorecard v11)."""
    tests = json.load(open(RES / "scorecard" / "v1_summary.json"))
    trackers = [("UnitMatch", BLUE), ("pyDANT", ORANGE), ("DeepUnitMatch", AQUA)]
    rows = []
    for t in tests:
        for name, _ in trackers:
            r0, r1 = 100 * t[name]["found"] / t["tp"], 100 * t[f"{name} + SLT"]["found"] / t["tp"]
            rows.append(dict(test=f"{t['test']} {t['group'].lower()}", tracker=name, recall_without=r0,
                             recall_with=r1, gain=r1 - r0, v1=100 * t["SLT_Tracker (v1)"]["found"] / t["tp"]))
    d = pd.DataFrame(rows)
    labels = list(dict.fromkeys(d.test))
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    x = np.arange(len(labels))
    w = 0.26
    for i, (name, c) in enumerate(trackers):
        sub = d[d.tracker == name].set_index("test").loc[labels]
        ax.bar(x + (i - 1) * w, sub.gain, width=w - 0.03, color=c, label=name)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(x, labels, fontsize=7.5, rotation=30, ha="right", rotation_mode="anchor")
    ax.set_ylabel("recall gain with SLT (points)")
    ax.legend(ncol=3, fontsize=8, loc="upper right")
    ax.grid(axis="y", color="#ececec", lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title("Adding SLT raises recall in all 30 tracker-test pairs", loc="left")
    save(fig, "fig2_slt_gain_ten_tests")
    d.round(2).to_csv(TAB / "ten_tests_slt_gain.csv", index=False)
    return d


# --------------------------------------------------------------------------- fig 3
SCALING_ORDER = ["s1time_search_s1", "scale_s1to3_search_s1", "scale_s1to9_search_s1", "scale_s1to12_search_s1",
                 "scale_s1to6_search_s1", "scale_s1to12_502030_search_s1"]


def fig_pretraining():
    """(a) validation VE per training cycle for the six networks; (b) data scaling vs VE and tracking pairs."""
    tab = pd.read_csv(RES / "pretraining_scaling" / "scaling_table.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 2.7), gridspec_kw=dict(wspace=0.38))
    shades = np.linspace(0.35, 1.0, len(SCALING_ORDER))
    for arm, alpha in zip(SCALING_ORDER, shades):
        h = json.load(open(RES / "pretraining_scaling" / arm / "history.json"))
        cyc = [r["cycle"] for r in h]
        ve = [r["ve_val"] for r in h]
        spikes = float(tab.set_index("arm").loc[arm, "fit_spikes_M"])
        a.plot(cyc, ve, color=BLUE, alpha=alpha, lw=1.6, marker="o", ms=2.5, label=f"{spikes:.1f} M")
    a.set_xlabel("training cycle (4,000 steps each)")
    a.set_ylabel("validation variance explained")
    a.set_title("(a) Pretraining curves", loc="left")
    a.legend(title="training spikes", fontsize=7, title_fontsize=7, ncol=3, loc="lower right")
    a.set_ylim(0.762, 0.806)
    a.set_xticks(range(1, 13, 2))
    a.grid(color="#ececec", lw=0.8)

    t = tab[tab.arm != "no_slt"].sort_values("fit_spikes_M")
    base = tab[tab.arm == "no_slt"].iloc[0]
    b.plot(t.fit_spikes_M, t.unitmatch_pairs, "o-", color=BLUE, lw=1.6, label="UnitMatch + SLT")
    b.plot(t.fit_spikes_M, t.pydant_pairs, "o-", color=ORANGE, lw=1.6, label="pyDANT + SLT")
    b.axhline(base.unitmatch_pairs, color=BLUE, ls="--", lw=1)
    b.axhline(base.pydant_pairs, color=ORANGE, ls="--", lw=1)
    b.text(25, base.unitmatch_pairs + 40, "UnitMatch, no SLT", color=INK2, fontsize=7, ha="right", va="bottom")
    b.text(25, base.pydant_pairs - 40, "pyDANT, no SLT", color=INK2, fontsize=7, ha="right", va="top")
    b.set_xlabel("training spikes (millions)")
    b.set_ylabel("cross-day pairs, 12 AL032 sessions")
    b.set_title("(b) Tracking pairs vs pretraining data", loc="left")
    b.legend(fontsize=7, loc="center right")
    b.grid(color="#ececec", lw=0.8)
    save(fig, "fig3_pretraining_and_scaling")


# --------------------------------------------------------------------------- fig 4
VE_RE = re.compile(r"VE ([0-9.]+)")


def transfer_table() -> pd.DataFrame:
    """Variance explained by the deployed network on every spike, per chunk/recording, from the run logs."""
    rows = []
    for f in sorted((RES / "transfer_al036_logs").glob("nnloc_al036_*.out")):
        ves = [float(m) for line in open(f) if "nMSE(chunk)" in line for m in VE_RE.findall(line)]
        if ves:
            rows.append(dict(dataset="AL036 (new animal)", probe="NP2.0", part=f.stem.split("_")[-1], ve=ves[-1]))
    for f in sorted((RES / "transfer_extra_logs").glob("sltnn_*.log")):
        for line in open(f):
            m = re.match(r"\[slt\] (\S+) (\S+): ([0-9,]+) spikes, VE ([0-9.]+)", line)
            if m and "/relabel/" not in line:
                rec = m.group(1)
                ds = "MEArec (simulated)" if rec.startswith("mearec") else "Extra-motion (real)"
                probe = "NP1.0" if (rec.startswith("mearec") or rec.endswith("p1")) else "NP2.0 1-shank"
                rows.append(dict(dataset=ds, probe=probe, part=f"{rec}/{m.group(2)}", ve=float(m.group(4))))
    for f in sorted((RES / "transfer_al032_logs").glob("nnloc_s1s2_*.out")):
        ves = [float(m) for line in open(f) if "nMSE(chunk)" in line for m in VE_RE.findall(line)]
        if ves:
            rows.append(dict(dataset="AL032 (training animal)", probe="NP2.0", part=f.stem.split("_")[-1], ve=ves[-1]))
    return pd.DataFrame(rows)


def fig_transfer():
    d = transfer_table()
    d.round(4).to_csv(TAB / "transfer_ve.csv", index=False)
    order = ["AL032 (training animal)", "AL036 (new animal)", "MEArec (simulated)", "Extra-motion (real)"]
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    rng = np.random.default_rng(0)
    for i, ds in enumerate(order):
        v = d[d.dataset == ds].ve.values
        ax.scatter(v, i + rng.uniform(-0.12, 0.12, len(v)), s=18, color=BLUE if i == 0 else GREY_D, zorder=2)
        ax.text(1.0, i, f"n={len(v)}", va="center", ha="right", fontsize=7, color=INK2)
    ax.set_yticks(range(len(order)), order)
    ax.invert_yaxis()
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("variance explained by the frozen network")
    ax.grid(axis="x", color="#ececec", lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title("Frozen network: new animal yes, new probes cost more", loc="left", fontsize=9)
    save(fig, "fig4_transfer")
    return d


# --------------------------------------------------------------------------- fig 5
def fig_failure_offset():
    """Cross-day failure case: recall vs day offset modulo the 40 um row-pair repeat (chronic MEArec, 66 day pairs)."""
    d = pd.read_csv(RES / "chronic_mearec_al032_trains" / "by_offset_phase.csv")
    bins = ["0-7", "7-14", "14-20"]
    series = [("SLT_Tracker (v1)", BLUE, "-", 0), ("UnitMatch + SLT", ORANGE, "-", 2.5),
              ("DeepUnitMatch + SLT", AQUA, "-", 0), ("UnitMatch", GREY_D, "--", -2.5)]
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for name, c, ls, dy in series:
        sub = d[d.method == name].set_index("phase_bin").loc[bins]
        ax.plot(range(3), 100 * sub.recall, ls, color=c, marker="o", lw=1.8, ms=4)
        ax.text(2.08, 100 * sub.recall.iloc[-1] + dy, name, va="center", fontsize=7, color=INK)
    ax.set_xticks(range(3), [f"{b} µm" for b in bins])
    ax.set_xlim(-0.2, 2.9)
    ax.set_ylim(0, 100)
    ax.set_xlabel("day offset, distance from a multiple of 40 µm")
    ax.set_ylabel("recall across days (%)")
    ax.grid(axis="y", color="#ececec", lw=0.8)
    ax.set_title("Half-row probe offsets break footprint matching", loc="left", fontsize=9)
    save(fig, "fig5_failure_offset_phase")
    sm = pd.read_csv(RES / "chronic_mearec_al032_trains" / "summary.csv")
    sm.to_csv(TAB / "chronic_mearec_summary.csv", index=False)
    return d


# --------------------------------------------------------------------------- tables
def write_markdown_tables(resort: pd.DataFrame):
    lines = ["| Animal | Tracker | Recall without SLT (%) | Recall with SLT (%) | Gain (pts) | Missed pairs recovered (%) "
             "| Wrong partner (with SLT) | No-partner matched (with SLT) | Accuracy with SLT (%) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for _, r in resort.iterrows():
        rec = "n/a" if r.found_without == r.true_pairs else f"{r.missed_recovered_pct:.0f}"
        lines.append(f"| {r.animal} | {r.tracker} | {r.recall_without:.1f} | {r.recall_with:.1f} | {r.gain_pts:+.1f} | {rec} "
                     f"| {r.wrong_with} | {r.nopartner_matched_with} / {r.nopartner_units} | {r.accuracy_with:.1f} |")
    (TAB / "resort_al032_al036.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    r = fig_slt_gain_resort()
    fig_slt_gain_ten_tests()
    fig_pretraining()
    fig_transfer()
    fig_failure_offset()
    write_markdown_tables(r)
    print(open(TAB / "resort_al032_al036.md").read())
    print("figures:", sorted(p.name for p in FIG.glob("*.png")))
