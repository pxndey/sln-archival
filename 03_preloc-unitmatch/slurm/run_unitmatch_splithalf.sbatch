#!/bin/bash
# Stage 2: run UnitMatchPy on a built split-half pair.
# Generic — takes SESSION via --export. Writes the per-session config JSON
# inline (since it's templatable), then invokes run_unitmatch.py.

#SBATCH --account=torch_pr_62_tandon_priority
#SBATCH --partition=cpu_short
#SBATCH --job-name=um_splithalf
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/um_splithalf_%x_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/um_splithalf_%x_%j.err

set -euo pipefail
mkdir -p /scratch/ap7151/neurips-week/slurm_logs

if [ -z "${SESSION:-}" ]; then
    echo "ERROR: SESSION env var not set." >&2
    exit 2
fi

ROOT=/scratch/ap7151/neurips-week/03_preloc-unitmatch
SH_ROOT=${ROOT}/${SESSION}_splithalf
CONFIG=${ROOT}/configs/${SESSION}_splithalf_run_config.json
SCRIPT=${ROOT}/code/run_unitmatch.py

# Generate the per-session config JSON if missing. Uses the dataset1_p1
# template's parameter values verbatim — only paths change.
if [ ! -f "${CONFIG}" ]; then
    cat > "${CONFIG}" <<EOF
{
  "mouse": "extra_motion",
  "run_name": "${SESSION}_splithalf_unitmatchpy",
  "session_names": ["${SESSION}_half1", "${SESSION}_half2"],
  "session_order": ["${SESSION}_half1", "${SESSION}_half2"],
  "ks_dirs": [
    "${SH_ROOT}/half1",
    "${SH_ROOT}/half2"
  ],
  "custom_raw_waveform_paths": [
    "${SH_ROOT}/half1/qMetrics/RawWaveforms",
    "${SH_ROOT}/half2/qMetrics/RawWaveforms"
  ],
  "unit_label_paths": [
    "${SH_ROOT}/half1/cluster_group.tsv",
    "${SH_ROOT}/half2/cluster_group.tsv"
  ],
  "output_root": "${SH_ROOT}",
  "unitmatch_parameters": {
    "good_units_only": true,
    "match_threshold": 0.5,
    "use_data_driven_prob_thrs": false,
    "channel_radius": 150,
    "max_dist": 100,
    "neighbour_dist": 50,
    "min_new_shank_distance": 100,
    "units_per_shank_thrs": 15,
    "curve_fit_maxfev": 10000,
    "niter": 2,
    "save_match_table": true
  }
}
EOF
    echo "[um_split] wrote config ${CONFIG}"
else
    echo "[um_split] reusing existing config ${CONFIG}"
fi

echo "[um_split] SESSION=${SESSION}  starting at $(date)"

singularity exec \
    --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && \
        PYTHONUNBUFFERED=1 \
        HDF5_USE_FILE_LOCKING=FALSE \
        MPLCONFIGDIR=${SH_ROOT}/_mpl_cache \
        python3 ${SCRIPT} --config ${CONFIG} ${FORCE:+--force}"

echo "[um_split] done at $(date)"
