"""
Resolve the bombcell-GOOD KS-cluster set for one session.

For AL032 sessions in `ClusInfo.pickle["session_names"]`, return
`ClusInfo["good_units"][sess_idx]` — that's the GOOD set UnitMatch was run
on, so it stays consistent with the per-cluster UID lookups.

For sessions NOT in ClusInfo (AL036), apply bombcell's classification rules
directly to `templates._bc_qMetrics.parquet` using the thresholds in
`_bc_parameters._bc_qMetrics.parquet`. Returns the same kind of GOOD set.

The classifier mirrors bombcell's `bc_getQualityUnitType` from
github.com/Julie-Fabre/bombcell — checking the same metric thresholds
in the same precedence order:
  1. NOISE if waveform shape / baseline / duration / spatial decay fail
  2. NON_SOMATIC if isSomatic != 1 (only when param `somatic == 1`)
  3. MUA if quality metrics fail (presence ratio, RPV, missing spikes,
     drift, SNR, total spike count)
  4. GOOD otherwise.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd


def classify_bombcell_units(qm: pd.DataFrame, params: pd.DataFrame) -> np.ndarray:
    """
    Apply bombcell GOOD/MUA/NOISE/NON_SOMATIC labels to per-template metrics.

    Parameters
    ----------
    qm : DataFrame from `templates._bc_qMetrics.parquet`
    params : DataFrame from `_bc_parameters._bc_qMetrics.parquet` (single row)

    Returns
    -------
    labels : (n_templates,) object array of strings
    """
    p = params.iloc[0]
    n = len(qm)
    labels = np.full(n, "GOOD", dtype=object)

    is_noise = (
        (qm["nPeaks"].fillna(np.inf).to_numpy()                       > float(p["maxNPeaks"])) |
        (qm["nTroughs"].fillna(np.inf).to_numpy()                     > float(p["maxNTroughs"])) |
        (qm["waveformBaselineFlatness"].fillna(np.inf).to_numpy()     > float(p["maxWvBaselineFraction"])) |
        (qm["spatialDecaySlope"].fillna(-np.inf).to_numpy()           > float(p["minSpatialDecaySlope"])) |
        (qm["waveformDuration_peakTrough"].fillna(np.inf).to_numpy()  < float(p["minWvDuration"])) |
        (qm["waveformDuration_peakTrough"].fillna(0.0).to_numpy()     > float(p["maxWvDuration"]))
    )
    labels[is_noise] = "NOISE"

    if float(p.get("somatic", 0.0)) == 1.0:
        is_nonsomatic = (~is_noise) & (qm["isSomatic"].fillna(0).to_numpy() != 1)
        labels[is_nonsomatic] = "NON_SOMATIC"

    remaining = labels == "GOOD"
    is_mua = remaining & (
        (qm["presenceRatio"].fillna(0).to_numpy()                      < float(p["minPresenceRatio"])) |
        (qm["nSpikes"].fillna(0).to_numpy()                            < float(p["minNumSpikes"])) |
        (qm["fractionRPVs_estimatedTauR"].fillna(np.inf).to_numpy()    > float(p["maxRPVviolations"])) |
        (qm["percentageSpikesMissing_gaussian"].fillna(np.inf).to_numpy() > float(p["maxPercSpikesMissing"])) |
        (qm["maxDriftEstimate"].fillna(np.inf).to_numpy()              > float(p["maxDrift"])) |
        (qm["signalToNoiseRatio"].fillna(0).to_numpy()                 < float(p["minSignalToNoiseRatio"]))
    )
    labels[is_mua] = "MUA"

    return labels


def good_clusters_from_bombcell(qmetrics_dir: Path) -> np.ndarray:
    """Compute GOOD KS-cluster IDs from bombcell qMetrics + params."""
    qm     = pd.read_parquet(qmetrics_dir / "templates._bc_qMetrics.parquet")
    params = pd.read_parquet(qmetrics_dir / "_bc_parameters._bc_qMetrics.parquet")
    labels = classify_bombcell_units(qm, params)
    good_mask = labels == "GOOD"
    # qm.clusterID is 1-indexed (1..n_clusters) → KS cluster IDs are 0-indexed
    good_ks_ids = (qm.loc[good_mask, "clusterID"].to_numpy() - 1).astype(np.int64)
    good_ks_ids.sort()
    return good_ks_ids


def good_clusters_from_clusinfo(clusinfo_path: Path, session: str) -> np.ndarray | None:
    """Return GOOD KS-cluster IDs for `session` from ClusInfo, or None if absent."""
    with open(clusinfo_path, "rb") as f:
        ci = pickle.load(f)
    sess_names = [str(np.asarray(s).reshape(-1)[0]) for s in ci["session_names"]]
    if session not in sess_names:
        return None
    sess_idx = sess_names.index(session)
    return np.asarray(ci["good_units"][sess_idx]).reshape(-1).astype(np.int64)


def resolve_good_clusters(session: str, clusinfo_path: Path,
                          qmetrics_dir: Path) -> tuple[np.ndarray, str]:
    """
    Pick the GOOD-cluster set for `session`.

    Returns (good_ks_ids, source) where source is "clusinfo" or "bombcell".
    """
    via_ci = good_clusters_from_clusinfo(clusinfo_path, session)
    if via_ci is not None:
        return via_ci, "clusinfo"
    via_bc = good_clusters_from_bombcell(qmetrics_dir)
    return via_bc, "bombcell"
