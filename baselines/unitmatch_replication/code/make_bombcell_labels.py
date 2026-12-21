# Reconstruct BombCell unit-type labels for the figshare "Tracking neurons across days
# with high-density probes" dataset and write them as cluster_bc_unitType.tsv.
#
# WHY THIS EXISTS: the dataset ships BombCell's *metrics* (templates._bc_qMetrics.parquet)
# and the exact *thresholds* the paper used (_bc_parameters._bc_qMetrics.parquet), but not
# its *labels*. The cluster_group.tsv it does ship is byte-identical to cluster_KSLabel.tsv,
# i.e. raw Kilosort labels. UnitMatchPy.utils.paths_from_KS prefers cluster_bc_unitType.tsv
# and silently falls back to cluster_group.tsv, so a default run selects Kilosort-good units
# while the paper (MATLAB ExtractKilosortData.m:635-638) selected BombCell unitType == 1.
#
# Labels are written to a parallel directory, never into the downloaded dataset.
#
# Classification follows bombcell's bc.qm.getQualityUnitType:
#   0 NOISE  - fails waveform-shape metrics
#   3 NON-SOMATIC
#   2 MUA    - fails spike-train / amplitude metrics
#   1 GOOD   - passes everything
#
# By default non-somatic units are written as "NON-SOMA MUA" so that UnitMatchPy's
# get_good_units (which keeps {"GOOD", "NON-SOMA GOOD"}) selects exactly unitType == 1,
# matching the paper. Pass --include-non-somatic to keep them instead.

import os
import argparse

import numpy as np
import pandas as pd

DEFAULT_BASE = "/scratch/tjv235/lab_research/fall_2026/data"

MOUSE_DAYS = {
    "AL032": ["2019-11-21", "2019-11-22"],
    "AV008": ["2022-03-12", "2022-03-13"],
    "CB016": ["2021-09-28", "2021-09-29"],
    "EB019": ["2022-07-21", "2022-07-22"],
    "JF067": ["2022-02-14", "2022-02-15"],
}


def resolve_probe_dir(base, mouse, date):
    probe0 = os.path.join(base, mouse, date, "Probe0")
    labels = sorted(d for d in os.listdir(probe0) if os.path.isdir(os.path.join(probe0, d)))
    if len(labels) != 1:
        raise RuntimeError(f"Expected exactly one subfolder under {probe0}, found {labels}")
    return os.path.join(probe0, labels[0])


def classify(q, p):
    """bombcell bc.qm.getQualityUnitType, applied to the shipped metrics/thresholds."""
    unit_type = np.full(len(q), np.nan)

    noise = (
        (q.nPeaks > p.maxNPeaks)
        | (q.nTroughs > p.maxNTroughs)
        | (q.spatialDecaySlope > p.minSpatialDecaySlope)
        | (q.waveformBaselineFlatness > p.maxWvBaselineFraction)
        | (q.waveformDuration_peakTrough < p.minWvDuration)
        | (q.waveformDuration_peakTrough > p.maxWvDuration)
    ).values
    unit_type[noise] = 0

    unit_type[(q.isSomatic != p.somatic).values & np.isnan(unit_type)] = 3

    mua = (
        (q.percentageSpikesMissing_gaussian > p.maxPercSpikesMissing)
        | (q.nSpikes < p.minNumSpikes)
        | (q.fractionRPVs_estimatedTauR > p.maxRPVviolations)
        | (q.presenceRatio < p.minPresenceRatio)
    ).values
    unit_type[mua & np.isnan(unit_type)] = 2

    raw = ((q.rawAmplitude < p.minAmplitude) | (q.signalToNoiseRatio < p.minSNR)).values
    unit_type[raw & np.isnan(unit_type)] = 2

    if p.computeDrift == 1:
        unit_type[(q.maxDriftEstimate > p.maxDrift).values & np.isnan(unit_type)] = 2

    unit_type[np.isnan(unit_type)] = 1
    return unit_type.astype(int)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", default=DEFAULT_BASE)
    ap.add_argument("--out", required=True, help="Parallel dir to write labels into.")
    ap.add_argument("--include-non-somatic", action="store_true",
                    help='Write unitType 3 as "NON-SOMA GOOD" so UnitMatchPy keeps it. '
                         "Off by default to match the paper (unitType == 1 only).")
    args = ap.parse_args()

    non_soma = "NON-SOMA GOOD" if args.include_non_somatic else "NON-SOMA MUA"
    names = {0: "NOISE", 1: "GOOD", 2: "MUA", 3: non_soma}

    retention = []
    for mouse, days in MOUSE_DAYS.items():
        for date in days:
            ks_dir = resolve_probe_dir(args.base, mouse, date)
            q = pd.read_parquet(os.path.join(ks_dir, "templates._bc_qMetrics.parquet"))
            p = pd.read_parquet(
                os.path.join(ks_dir, "_bc_parameters._bc_qMetrics.parquet")
            ).iloc[0]

            unit_type = classify(q, p)

            # A unit whose extracted raw waveform contains NaN/Inf crashes
            # param_functions.detrend_waveform. The paper's own code demotes these
            # (MATLAB/Paper_Figures/Convert2Yuanetal.m:35-36), so do the same.
            n_demoted = 0
            for row, cid in enumerate(q.clusterID.values.astype(int) - 1):
                if unit_type[row] in (1, 3):
                    w = np.load(os.path.join(ks_dir, "RawWaveforms", f"Unit{cid}_RawSpikes.npy"))
                    if not np.isfinite(w).all():
                        unit_type[row] = 0
                        n_demoted += 1
            if n_demoted:
                print(f"  {mouse} {date}: demoted {n_demoted} unit(s) to NOISE "
                      f"(non-finite raw waveform)")

            # qMetrics clusterID is 1-based; Phy cluster ids (and Unit<N>_RawSpikes.npy)
            # are 0-based.
            cluster_id = q.clusterID.values.astype(int) - 1
            n_wf = len(os.listdir(os.path.join(ks_dir, "RawWaveforms")))
            if cluster_id.min() != 0 or cluster_id.max() != n_wf - 1:
                raise RuntimeError(
                    f"{mouse} {date}: cluster ids {cluster_id.min()}..{cluster_id.max()} "
                    f"do not line up with {n_wf} RawWaveforms files"
                )

            dest_dir = os.path.join(args.out, mouse, date)
            os.makedirs(dest_dir, exist_ok=True)
            dest = os.path.join(dest_dir, "cluster_bc_unitType.tsv")
            pd.DataFrame(
                {"cluster_id": cluster_id, "bc_unitType": [names[t] for t in unit_type]}
            ).to_csv(dest, sep="\t", index=False)

            n_good = int((unit_type == 1).sum())
            retention.append(100 * n_good / len(unit_type))
            print(f"{mouse} {date}: {len(unit_type):4d} clusters -> "
                  f"{n_good:4d} GOOD ({retention[-1]:.1f}%), "
                  f"{int((unit_type == 3).sum()):3d} non-somatic, "
                  f"{int((unit_type == 2).sum()):4d} MUA, "
                  f"{int((unit_type == 0).sum()):4d} noise  -> {dest}")

    print(f"\nBombCell retention: {np.mean(retention):.1f} +/- {np.std(retention, ddof=1):.1f}% "
          f"(paper reports 25.2 +/- 10.2%, n=1350 sessions)")


if __name__ == "__main__":
    main()
