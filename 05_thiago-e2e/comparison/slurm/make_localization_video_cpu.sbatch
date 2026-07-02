#!/bin/bash
#SBATCH --job-name=loc_video_cpu
#SBATCH --account=torch_pr_60_general
#SBATCH --partition=cpu_short
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/loc_video_cpu_%x_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/loc_video_cpu_%x_%j.err
#SBATCH --time=00:45:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G

# CPU variant of the localization video generator. Use AFTER the e2e prediction
# cache is built (cache_predictions.sbatch / save_inf_*) — otherwise the script
# tries to run model inference on CPU which is unusably slow.
#
# Submit:
#   sbatch --export=ALL,H5_PATH=$H5_DIR/dataset1_p1.h5,AXES=xy \
#          comparison/slurm/make_localization_video_cpu.sbatch
#   sbatch --export=ALL,H5_PATH=$H5_DIR/dataset1_p1.h5,AXES=yz \
#          comparison/slurm/make_localization_video_cpu.sbatch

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
echo "host=$(hostname)  date=$(date)  H5_PATH=$H5_PATH  AXES=$AXES  E2E_RUN=${E2E_RUN:-<auto>}"

singularity exec \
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
            --max-points '${MAX_POINTS}' \
            --num-workers 0"

echo "done date=$(date)"
