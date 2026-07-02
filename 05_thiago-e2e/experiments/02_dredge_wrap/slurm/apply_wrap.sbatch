#!/bin/bash
#SBATCH --job-name=exp02_wrap
#SBATCH --account=torch_pr_62_tandon_priority
#SBATCH --partition=a100_tandon
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/exp02_wrap_%x_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/exp02_wrap_%x_%j.err
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1

set -euo pipefail
mkdir -p /scratch/ap7151/neurips-week/slurm_logs
H5_PATH="${H5_PATH:?H5_PATH required}"
E2E_RUN="${E2E_RUN:?E2E_RUN required (e.g. e2e_a0_head_plus_last_dataset1_p1)}"
DREDGE_MODE="${DREDGE_MODE:-nonrigid}"

CODE=/scratch/ap7151/neurips-week/05_thiago-e2e
echo "host=$(hostname)  date=$(date)  H5_PATH=$H5_PATH  E2E_RUN=$E2E_RUN"

singularity exec --nv \
    --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && \
        PYTHONUNBUFFERED=1 \
        HDF5_USE_FILE_LOCKING=FALSE \
        H5_PATH='${H5_PATH}' \
        cd ${CODE} && \
        python3 experiments/02_dredge_wrap/apply_dredge_wrap.py \
            --e2e-run '${E2E_RUN}' \
            --dredge-mode '${DREDGE_MODE}'"

echo "done date=$(date)"
