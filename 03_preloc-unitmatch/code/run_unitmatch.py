#!/usr/bin/env python3
"""
Run UnitMatchPy on a list of KS-sorted sessions.

Lifted from
`/scratch/ap7151/am15577-paths/UnitMatch/old/match_raw_unitmatch/scripts/run_unitmatch_al032.py`
with the `sys.path.insert(unitmatch_root)` removed (UnitMatchPy is already
installed in the singularity overlay) and the AL032-specific config name
made into a CLI argument.

Outputs (to `output_root` from the config):
    ClusInfo.pickle, MatchTable.csv, MatchProb.npy, Matches.npy,
    UMparam.pickle, UM Scores.npz, WaveformInfo.npz, run_summary.json

Usage
-----
    python run_unitmatch.py --config /path/to/al036_run_config.json [--force]
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--force", action="store_true",
                         help="Re-run even if MatchTable.csv exists.")
    args = parser.parse_args()

    config = json.loads(args.config.read_text())
    save_dir = Path(config["output_root"])
    save_dir.mkdir(parents=True, exist_ok=True)

    # Matplotlib needs a writable cache dir even though we don't plot here.
    os.environ.setdefault(
        "MPLCONFIGDIR",
        str(save_dir / "_mpl_cache"),
    )
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

    match_table_path = save_dir / "MatchTable.csv"
    if match_table_path.exists() and not args.force:
        print(f"UnitMatch output already exists at {save_dir}; skipping. "
              f"Use --force to rerun.")
        return

    import UnitMatchPy.assign_unique_id as aid
    import UnitMatchPy.bayes_functions as bf
    import UnitMatchPy.default_params as default_params
    import UnitMatchPy.overlord as ov
    import UnitMatchPy.save_utils as su
    import UnitMatchPy.utils as util

    param = default_params.get_default_param(config.get("unitmatch_parameters", {}))
    ks_dirs = config["ks_dirs"]
    param["KS_dirs"] = ks_dirs
    param["KSdirs"] = ks_dirs

    wave_paths, unit_label_paths, channel_pos = util.paths_from_KS(
        ks_dirs,
        custom_raw_waveform_paths=config.get("custom_raw_waveform_paths"),
    )
    param = util.get_probe_geometry(channel_pos[0], param)

    waveform, session_id, session_switch, within_session, good_units, param = util.load_good_waveforms(
        wave_paths,
        unit_label_paths,
        param,
        good_units_only=bool(config["unitmatch_parameters"]["good_units_only"]),
    )

    clus_info = {
        "good_units": good_units,
        "session_switch": session_switch,
        "session_id": session_id,
        "original_ids": np.concatenate(good_units),
        "session_names": np.array(config["session_names"], dtype=object),
    }

    print(f"Loaded {param['n_units']} good units across {param['n_sessions']} sessions",
          flush=True)
    extracted_wave_properties = ov.extract_parameters(waveform, channel_pos, clus_info, param)
    total_score, candidate_pairs, scores_to_include, predictors = ov.extract_metric_scores(
        extracted_wave_properties,
        session_switch,
        within_session,
        param,
        niter=int(config["unitmatch_parameters"]["niter"]),
    )

    prior_match = 1 - (param["n_expected_matches"] / param["n_units"] ** 2)
    priors = np.array((prior_match, 1 - prior_match))
    labels = candidate_pairs.astype(int)
    cond = np.unique(labels)
    parameter_kernels = bf.get_parameter_kernels(scores_to_include, labels, cond, param, add_one=1)
    probability = bf.apply_naive_bayes(parameter_kernels, priors, predictors, param, cond)
    output_prob_matrix = probability[:, 1].reshape(param["n_units"], param["n_units"])

    match_threshold = float(config["unitmatch_parameters"]["match_threshold"])
    output_threshold = (output_prob_matrix > match_threshold).astype(np.int8)
    matches = np.argwhere(output_threshold == 1)
    UIDs = aid.assign_unique_id(output_prob_matrix, param, clus_info)

    su.save_to_output(
        str(save_dir),
        scores_to_include,
        matches,
        output_prob_matrix,
        extracted_wave_properties["avg_centroid"],
        extracted_wave_properties["avg_waveform"],
        extracted_wave_properties["avg_waveform_per_tp"],
        extracted_wave_properties["max_site"],
        total_score,
        output_threshold,
        clus_info,
        param,
        UIDs=UIDs,
        matches_curated=None,
        save_match_table=bool(config["unitmatch_parameters"]["save_match_table"]),
    )

    run_summary = {
        "config_path": str(args.config),
        "output_root": str(save_dir),
        "n_units": int(param["n_units"]),
        "n_sessions": int(param["n_sessions"]),
        "match_threshold": match_threshold,
        "n_matches_thresholded": int(matches.shape[0]),
    }
    (save_dir / "run_summary.json").write_text(json.dumps(run_summary, indent=2))
    print(json.dumps(run_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
