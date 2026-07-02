#!/bin/bash
#SBATCH --job-name=xy_video
#SBATCH --account=torch_pr_62_tandon_priority
#SBATCH --partition=a100_tandon
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/xy_video_%x_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/xy_video_%x_%j.err
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1

# 3-panel xy localization video (monopole / DREDge / exp03a). GPU is only
# needed if the e2e prediction cache is missing — otherwise this could run
# on cpu_short, but the cache build dominates first-call cost so we default
# to GPU. After cache exists, can rerun with --partition=cpu_short.
#
# Submit:
#   sbatch --export=ALL,H5_PATH=$H5_DIR/dataset1_p1.h5 \
#          comparison/slurm/make_xy_localization_video.sbatch
#   # or pin a specific exp03a variant:
#   sbatch --export=ALL,H5_PATH=...,E2E_RUN=exp03a_head_plus_last_dataset1_p1_50ep \
#          comparison/slurm/make_xy_localization_video.sbatch

set -euo pipefail
mkdir -p /scratch/ap7151/neurips-week/slurm_logs
H5_PATH="${H5_PATH:?H5_PATH required}"
E2E_RUN="${E2E_RUN:-}"
AXES="${AXES:-xy}"
WINDOW_S="${WINDOW_S:-5.0}"
STEP_S="${STEP_S:-1.0}"
FPS="${FPS:-30}"
ALPHA_PCT="${ALPHA_PCT:-70.0}"
MAX_POINTS="${MAX_POINTS:-20000}"

CODE=/scratch/ap7151/neurips-week/05_thiago-e2e
echo "host=$(hostname)  date=$(date)  H5_PATH=$H5_PATH  E2E_RUN=${E2E_RUN:-<auto>}"
nvidia-smi || true

singularity exec --nv \
    --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && \
        PYTHONUNBUFFERED=1 \
        HDF5_USE_FILE_LOCKING=FALSE \
        H5_PATH='${H5_PATH}' \
        cd ${CODE} && \
        python3 comparison/make_xy_localization_video.py \
            --axes '${AXES}' \
            ${E2E_RUN:+--e2e-run ${E2E_RUN}} \
            --window-s '${WINDOW_S}' \
            --step-s '${STEP_S}' \
            --fps '${FPS}' \
            --alpha-pct '${ALPHA_PCT}' \
            --max-points '${MAX_POINTS}'"

echo "done date=$(date)"
