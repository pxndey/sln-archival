#!/bin/bash
#SBATCH --job-name=plot_best
#SBATCH --account=torch_pr_62_tandon_priority
#SBATCH --partition=a100_tandon
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/plot_best_%x_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/plot_best_%x_%j.err
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1

set -euo pipefail
mkdir -p /scratch/ap7151/neurips-week/slurm_logs

E2E_RUNS="${E2E_RUNS:-e2e_a0_head_plus_last}"
START_FRAME="${START_FRAME:-500}"
ZOOM_Y="${ZOOM_Y:-1500,2500}"
ZOOM_T="${ZOOM_T:-750,1500}"
H5_PATH="${H5_PATH:-/scratch/ap7151/neurips-week/01_localization/h5/dataset1_p1.h5}"

EXTRA="--start-frame ${START_FRAME} --zoom-y ${ZOOM_Y} --zoom-t ${ZOOM_T}"
for r in $E2E_RUNS; do EXTRA="$EXTRA --e2e-run $r"; done

CODE=/scratch/ap7151/neurips-week/05_thiago-e2e
echo "host=$(hostname)  date=$(date)  H5_PATH=$H5_PATH  E2E_RUNS=$E2E_RUNS"
nvidia-smi || true

singularity exec --nv \
    --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && \
        PYTHONUNBUFFERED=1 \
        HDF5_USE_FILE_LOCKING=FALSE \
        H5_PATH='${H5_PATH}' \
        cd ${CODE} && \
        python3 comparison/plot_best_comparison.py ${EXTRA}"

echo "done date=$(date)"
