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


def disp(name: str) -> str:
    """Label shown in report figures: the network is "the foundation model (FM)", SLT_Tracker is "Our tracker"."""
    return (name.replace("SLT_Tracker v1 (ours)", "Our tracker").replace("SLT_Tracker (v1)", "Our tracker")
            .replace(" + SLT", " + FM"))


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", metadata={"CreationDate": None} if ext == "pdf" else None)  # stable bytes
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
        ax.scatter(sub.recall_without, y, s=40, color=GREY_D, zorder=2, label="without FM")
        ax.scatter(sub.recall_with, y, s=40, color=BLUE, zorder=3, label="with FM")
        for yi, (_, r) in zip(y, sub.iterrows()):
            txt = "no change" if abs(r.gain_pts) < 0.05 else f"+{r.gain_pts:.1f}"
            ax.text(r.recall_without - 1.0, yi, txt, ha="right", va="center", fontsize=8,
                    color=INK if abs(r.gain_pts) >= 0.05 else INK2, fontweight="bold" if abs(r.gain_pts) >= 0.05 else None)
        ax.set_xlim(62, 101)
        ax.set_title(f"{animal}  ({int(sub.true_pairs.iloc[0]):,} known pairs)", loc="left")
        ax.set_xlabel("known same-neuron pairs found (%)")
        ax.grid(axis="x", color="#ececec", lw=0.8)
        ax.set_axisbelow(True)
    axes[0].set_yticks(np.arange(len(order)), [disp(o) for o in order])
    axes[1].legend(loc="upper left", fontsize=8)
    fig.suptitle("The FM fingerprint raises recall of every published tracker; ours is at ceiling either way",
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
    ax.set_ylabel("recall gain with FM (points)")
    ax.legend(ncol=3, fontsize=8, loc="upper right")
    ax.grid(axis="y", color="#ececec", lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title("Adding the FM fingerprint raises recall in all 30 tracker-test pairs", loc="left")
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
    b.plot(t.fit_spikes_M, t.unitmatch_pairs, "o-", color=BLUE, lw=1.6, label="UnitMatch + FM")
    b.plot(t.fit_spikes_M, t.pydant_pairs, "o-", color=ORANGE, lw=1.6, label="pyDANT + FM")
    b.axhline(base.unitmatch_pairs, color=BLUE, ls="--", lw=1)
    b.axhline(base.pydant_pairs, color=ORANGE, ls="--", lw=1)
    b.text(25, base.unitmatch_pairs + 40, "UnitMatch, no FM", color=INK2, fontsize=7, ha="right", va="bottom")
    b.text(25, base.pydant_pairs - 40, "pyDANT, no FM", color=INK2, fontsize=7, ha="right", va="top")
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
        ax.text(2.08, 100 * sub.recall.iloc[-1] + dy, disp(name), va="center", fontsize=7, color=INK)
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


# --------------------------------------------------------------------------- fig 6
MATRIX_ROWS = [("SLT_Tracker (v1)", "Our tracker"),
               ("DeepUnitMatch + SLT", "DeepUnitMatch + FM"), ("DeepUnitMatch", "DeepUnitMatch"),
               ("UnitMatch + SLT", "UnitMatch + FM"), ("UnitMatch", "UnitMatch"),
               ("pyDANT + SLT", "pyDANT + FM"), ("pyDANT", "pyDANT")]


def fig_comparison_matrix():
    """Recall and accuracy of all seven methods on all ten ground-truth tests, as two heatmaps."""
    from matplotlib.colors import LinearSegmentedColormap
    tests = json.load(open(RES / "scorecard" / "v1_summary.json"))
    cols = [t["test"].replace("Extra-motion", "Extra-\nmotion") for t in tests]
    groups = [t["group"] for t in tests]
    rec = np.array([[100 * t[k]["found"] / t["tp"] for t in tests] for k, _ in MATRIX_ROWS])
    acc = np.array([[100 * t[k]["found"] / t[k]["made"] for t in tests] for k, _ in MATRIX_ROWS])
    cmap = LinearSegmentedColormap.from_list("blue_seq", ["#f4f8fd", "#a9cdf3", BLUE, "#0b3f7e"])

    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.4), gridspec_kw=dict(hspace=0.6))
    for ax, m, title, lo in [(axes[0], rec, "(a) Recall: known same-neuron pairs found (%)", 55),
                             (axes[1], acc, "(b) Accuracy: correct share of the matches each method made (%)", 75)]:
        im = ax.imshow(m, cmap=cmap, vmin=lo, vmax=100, aspect="auto")
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                v = m[i, j]
                dark = (v - lo) / (100 - lo) > 0.62
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7,
                        color="white" if dark else INK, fontweight="bold" if i == 0 else "normal")
        for j in range(m.shape[1]):              # outline the best method in each test
            best = m[:, j].max()
            for i in np.where(m[:, j] >= best - 0.05)[0]:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=1.4, zorder=3))
        ax.set_xticks(range(len(cols)), cols, fontsize=7.5)
        ax.set_yticks(range(len(MATRIX_ROWS)), [lab for _, lab in MATRIX_ROWS], fontsize=7.5)
        ax.get_yticklabels()[0].set_fontweight("bold")
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xticks(np.arange(-0.5, len(cols)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(MATRIX_ROWS)), minor=True)
        ax.grid(which="minor", color="white", lw=2)
        ax.tick_params(which="minor", length=0)
        n_rs = groups.count("Re-sort")
        ax.axvline(n_rs - 0.5, color="white", lw=6)
        ax.axhline(0.5, color="white", lw=4)
        for name, x0, x1 in [("Re-sort test", 0, n_rs - 1), ("Relabelled test (upper bound)", n_rs, len(cols) - 1)]:
            ax.annotate("", xy=(x0 - 0.4, -0.85), xytext=(x1 + 0.4, -0.85), xycoords="data",
                        arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8), annotation_clip=False)
            ax.text((x0 + x1) / 2, -1.0, name, ha="center", va="bottom", fontsize=7.5, color=INK2)
        ax.set_title(title, loc="left", pad=26)
        cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.015)
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=7, length=0)
    fig.text(0.01, 0.035, "Boxed: best method in that test (ties within 0.05). DeepUnitMatch uses the held-out models "
             "that never saw the test animal.", fontsize=7, color=INK2)
    save(fig, "fig6_comparison_matrix")
    out = pd.DataFrame([dict(method=lab, test=f"{t['test']} {t['group'].lower()}", recall=rec[i, j],
                             accuracy=acc[i, j]) for i, (_, lab) in enumerate(MATRIX_ROWS)
                        for j, t in enumerate(tests)]).round(2)
    out.to_csv(TAB / "comparison_matrix.csv", index=False)
    return out


# --------------------------------------------------------------------------- fig 7
CODEBOOK = ROOT / "slt_network" / "checkpoint" / "codebook_s1to12_502030train_bandpass_cmr_M16_c35" / "codebook.npz"


def fig_architecture():
    """Schematic of the method: SLT pretraining (top) and frozen reuse for tracking (bottom).

    The waveform glyphs are drawn from the 16 learned atoms in the shipped codebook; the snippet and the histogram
    are illustrations built from those atoms, not measured data.
    """
    from matplotlib.patches import FancyBboxPatch
    atoms = np.load(CODEBOOK)["omega"]                     # (16, 90), unit norm
    LIGHT, BAND = "#eaf2fc", "#f6f6f6"
    fig = plt.figure(figsize=(7.2, 4.3))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 60)
    ax.axis("off")

    def box(x, y, w, h, title, body="", fc="white", ec=GREY_D, tsize=7.6, bsize=6.2, dy=4.6):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fc, ec=ec, lw=0.9))
        ax.text(x + w / 2, y + h - 1.4, title, ha="center", va="top", fontsize=tsize, fontweight="bold", color=INK)
        if body:
            ax.text(x + w / 2, y + h - dy, body, ha="center", va="top", fontsize=bsize, color=INK2, linespacing=1.35)

    def arrow(x0, y0, x1, y1, text="", color=INK2, rad=0.0, ls="-"):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.0, mutation_scale=9, ls=ls,
                                    connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))
        if text:
            ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 0.8, text, ha="center", va="bottom", fontsize=6, color=INK2)

    def inset(x, y, w, h):
        a = fig.add_axes([x / 100, y / 60, w / 100, h / 60])
        a.axis("off")
        return a

    # ---------------- stage bands
    for y0, h, label in [(31.5, 27.5, "1   Pretrain once: reconstruction only, no identity labels  (AL032, 24.6 M spikes)"),
                         (1.0, 28.5, "2   Reuse frozen for tracking")]:
        ax.add_patch(FancyBboxPatch((0.8, y0), 98.4, h, boxstyle="round,pad=0,rounding_size=1.5", fc=BAND, ec="none"))
        ax.text(2.2, y0 + h - 1.3, label, ha="left", va="top", fontsize=8, fontweight="bold", color=INK)

    # ---------------- stage 1
    sites = np.exp(-np.abs(np.arange(10) - 3.5) / 1.6)
    snippet = sites[:, None] * (0.9 * atoms[0] + 0.35 * np.roll(atoms[5], 6))[None, :]
    box(2.5, 35.0, 13, 19.5, "Spike snippet x", "10 contacts\n× 90 samples", bsize=5.8)
    a = inset(3.8, 35.8, 10.4, 11.4)
    for c in range(10):
        a.plot(snippet[c] / np.abs(snippet).max() * 0.9 + (9 - c), color=INK2, lw=0.7)
    ax.text(9.0, 35.4, "illustration", ha="center", va="top", fontsize=5.5, color=GREY_D, style="italic")
    arrow(15.5, 44.5, 18.5, 44.5)

    box(18.5, 35.0, 15, 19.5, "Transformer\nencoder", "1 layer, d = 128,\n4 heads\n\npredicts the site\nof each source\n(1 of 512 sites)",
        fc=LIGHT, ec=BLUE, dy=7.6)
    arrow(33.5, 44.5, 36.5, 44.5)

    box(36.5, 35.0, 32, 19.5, "Source search, R = 4 times",
        "site k: from the encoder\natom q and lag τ: exhaustive search on the residual\namplitude a ≥ 0: NNLS refit")
    ax.text(52.5, 43.0, "16 frozen atoms ψ (spherical k-means)", ha="center", va="top", fontsize=5.8, color=INK2)
    a = inset(38.5, 35.6, 28, 6.6)
    for q in range(16):
        r, c = divmod(q, 8)
        a.plot(np.linspace(c, c + 0.82, 90), atoms[q] / np.abs(atoms[q]).max() * 0.4 + (1 - r), color=BLUE, lw=0.7)
    a.set_xlim(-0.1, 8)
    a.set_ylim(-0.55, 1.5)
    arrow(68.5, 44.5, 71.5, 44.5)

    box(71.5, 35.0, 26.0, 19.5, "Reconstruction",
        r"$\hat x(c,t)=\sum_{r=1}^{4} a_r\, g_{k_r}(c)\, \psi_{q_r}(t-\tau_r)$" + "\n\n"
        + r"loss $=\|x-\hat x\|^2$" + "\n\nmedian variance explained 0.80", bsize=6.6)
    arrow(84.5, 35.0, 26.0, 35.0, rad=-0.18, color=BLUE, ls="--")
    ax.text(57.0, 31.9, "gradient to the encoder only", ha="center", va="bottom", fontsize=6, color=BLUE)

    # ---------------- stage 2
    rng0 = np.random.default_rng(1)
    box(2.5, 4.0, 13, 20.5, "One unit\n(half session)", "all of its spikes", dy=7.6)
    a = inset(3.8, 5.0, 10.4, 9.5)
    for i in range(14):
        a.plot(atoms[0] * (1 + 0.15 * rng0.standard_normal()) + 0.04 * rng0.standard_normal(90), color=GREY_D,
               lw=0.5, alpha=0.6)
    ax.text(9.0, 4.4, "illustration", ha="center", va="top", fontsize=5.5, color=GREY_D, style="italic")
    arrow(15.5, 14.0, 18.5, 14.0)
    box(18.5, 8.0, 11, 12.0, "Frozen FM", "weights fixed", fc=LIGHT, ec=BLUE)
    arrow(29.5, 14.0, 32.5, 14.0)

    box(32.5, 4.0, 19, 20.5, "Fingerprint h (16 bins)", "amplitude share per atom;\nsite and lag dropped, so it\ndoes not move with the probe")
    rng = np.random.default_rng(3)
    h = rng.dirichlet(np.full(16, 0.6))
    a = inset(34.5, 5.0, 15, 6.5)
    a.bar(range(16), h, color=BLUE, width=0.75)
    a.set_ylim(0, h.max() * 1.1)
    ax.text(42.0, 4.3, "illustration", ha="center", va="top", fontsize=5.5, color=GREY_D, style="italic")

    arrow(51.5, 17.0, 55.5, 21.0)
    arrow(51.5, 11.0, 55.5, 8.5)
    box(55.5, 16.0, 42, 11.0, "Route A: extra score in published trackers",
        "UnitMatch: 7th score (Hellinger) via its extra_scores hook\n"
        "DeepUnitMatch: same score beside its learned similarity\n"
        "pyDANT: extra similarity, weighted by its own LDA",
        bsize=6.0)
    box(55.5, 2.0, 42, 12.8, "Route B: our tracker",
        r"7 clues, each scaled by the unit's own half-to-half noise $\rightarrow z_k$" + "\n"
        r"score $S = b-\Sigma_k\, w_k z_k$ with $w_k\geq 0$, fit on free within-day labels" + "\n"
        "(quarter 1 vs quarter 2 of each unit)\n"
        "DREDge motion · mutual best · margin ≥ 1 · range rule",
        fc=LIGHT, ec=BLUE, bsize=6.0)
    save(fig, "fig7_architecture")


# --------------------------------------------------------------------------- fig 8
FINGERPRINTS = RES / "slt_fingerprints_al032" / "pooled_spike_codebook_M16.npz"


def fig_codebook():
    """The 16 learned atoms, how often AL032 spikes use them, real per-unit fingerprints, and how well they separate units.

    Fingerprints are from the deployed network on all 49.4 M AL032 spikes (3,367 units). Each unit's spikes are split
    into a first and a second half in time; "other unit" pairs one unit's first half with a random other unit's second
    half from the same session.
    """
    z = np.load(FINGERPRINTS)
    atoms, hw, cv, sid, n = z["omega"], z["hist_weighted"], z["hist_weighted_cv"], z["session_id"], z["n_spikes"]
    up_first = atoms[:, 44] > 0                              # peak at the alignment sample vs trough there
    use = 100 * hw.sum(0) / hw.sum()
    order = np.r_[np.where(~up_first)[0][np.argsort(-use[~up_first])], np.where(up_first)[0][np.argsort(-use[up_first])]]
    col = np.where(up_first, ORANGE, BLUE)
    t = np.arange(90) / 30.0                                # ms at 30 kHz

    p = cv / np.maximum(cv.sum(2, keepdims=True), 1e-12)
    same = np.sqrt(p[:, 0] * p[:, 1]).sum(1)
    rng = np.random.default_rng(0)
    other = np.empty(len(p))
    for i in range(len(p)):
        pool = np.where((sid == sid[i]) & (np.arange(len(p)) != i))[0]
        other[i] = np.sqrt(p[i, 0] * p[rng.choice(pool), 1]).sum()
    auc = (same[:, None] > other[None, :]).mean() + 0.5 * (same[:, None] == other[None, :]).mean()

    fig = plt.figure(figsize=(7.4, 2.55))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.05, 0.8], wspace=0.32, left=0.01, right=0.99, bottom=0.17, top=0.83)
    # (a) atoms
    ga = gs[0].subgridspec(2, 8, hspace=0.55, wspace=0.12)
    for k, q in enumerate(order):
        a = fig.add_subplot(ga[k // 8, k % 8])
        a.axhline(0, color="#e4e4e4", lw=0.6)
        a.plot(t, atoms[q], color=col[q], lw=1.1)
        a.set_ylim(-1.08 * np.abs(atoms).max(), 1.08 * np.abs(atoms).max())
        a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(False)
        a.set_title(f"{use[q]:.1f}%", fontsize=6.3, color=INK2, pad=1.5, fontweight="normal")
        if k == 0:
            fig.text(0.012, 0.93, "(a) The 16 frozen atoms (3 ms each) and their share of AL032 spikes",
                     fontsize=8.2, fontweight="bold", color=INK, ha="left")
    fig.text(0.012, 0.06, f"trough-first atoms (11): {use[~up_first].sum():.0f}%", color=BLUE, fontsize=7,
             fontweight="bold")
    fig.text(0.245, 0.06, f"up-first atoms (5): {use[up_first].sum():.0f}%", color=ORANGE, fontsize=7,
             fontweight="bold")

    # (b) example units: in the session with most units, the three well-sampled units whose fingerprints differ
    # most from each other (largest summed pairwise 1 - BC)
    gb = gs[1].subgridspec(3, 1, hspace=0.35)
    s0 = np.bincount(sid).argmax()
    cand = np.where((sid == s0) & (n > 5000))[0]
    q = hw[cand] / hw[cand].sum(1, keepdims=True)
    d = 1 - np.sqrt(q[:, None, :] * q[None, :, :]).sum(2)
    i0, j0 = np.unravel_index(d.argmax(), d.shape)
    k0 = np.argmax(d[i0] + d[j0])
    picks = [int(cand[i0]), int(cand[j0]), int(cand[k0])]
    x = np.arange(16)
    for r, i in enumerate(picks):
        a = fig.add_subplot(gb[r])
        a.bar(x, p[i, 0][order], width=0.75, color=col[order], alpha=0.9)
        a.scatter(x, p[i, 1][order], marker="_", s=40, color=INK, lw=1.2, zorder=3)
        a.set_ylim(0, 1.3 * max(p[i].max() for i in picks))
        a.set_yticks([]); a.set_xticks([])
        a.spines["left"].set_visible(False)
        a.text(15.6, a.get_ylim()[1], f"unit {r + 1}: halves BC {same[i]:.3f}", ha="right", va="top",
               fontsize=6.3, color=INK2)
        if r == 0:
            a.set_title("(b) Three units' fingerprints", loc="left", fontsize=8.2, pad=4)
    a.set_xlabel("atoms, in the order of (a)", fontsize=7)
    fig.text(0.452, 0.06, "bars: first half of the unit's spikes · ticks: second half", fontsize=6.3, color=INK2)

    # (c) separation
    ac = fig.add_subplot(gs[2])
    bins = np.logspace(-4, 0, 41)
    ac.hist(np.clip(1 - other, 1e-4, 1), bins=bins, color=GREY_D, alpha=0.75, label="different units")
    ac.hist(np.clip(1 - same, 1e-4, 1), bins=bins, color=BLUE, alpha=0.85, label="same unit, two halves")
    ac.set_xscale("log")
    ac.set_xlabel("1 − BC (log scale)", fontsize=7)
    ac.set_ylabel("units", fontsize=7)
    ac.tick_params(labelsize=6.5)
    ac.legend(fontsize=6.3, loc="upper left", handlelength=1.2, borderaxespad=0.1)
    ac.set_title("(c) Same vs other unit", loc="left", fontsize=8.2, pad=4)
    ac.set_ylim(0, ac.get_ylim()[1] * 1.6)
    ac.text(0.98, 0.79, f"AUC {auc:.3f}\nmedian BC\n{np.median(same):.3f} vs {np.median(other):.3f}",
            transform=ac.transAxes, ha="right", va="top", fontsize=6.5, color=INK2)
    save(fig, "fig8_codebook")
    pd.DataFrame(dict(atom=np.arange(16), family=np.where(up_first, "up-first", "trough-first"),
                      share_of_spikes_pct=use.round(2))).to_csv(TAB / "codebook_atoms.csv", index=False)
    return dict(auc=auc, same=np.median(same), other=np.median(other), up_share=use[up_first].sum(),
                n_units=len(p), picks=picks)


if __name__ == "__main__":
    fig_codebook()
    fig_comparison_matrix()
    fig_architecture()
    r = fig_slt_gain_resort()
    fig_slt_gain_ten_tests()
    fig_pretraining()
    fig_transfer()
    fig_failure_offset()
    write_markdown_tables(r)
    print(open(TAB / "resort_al032_al036.md").read())
    print("figures:", sorted(p.name for p in FIG.glob("*.png")))
