#!/bin/bash
#SBATCH --job-name=xy_entropy
#SBATCH --account=torch_pr_62_tandon_priority
#SBATCH --partition=a100_tandon
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/xy_entropy_%x_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/xy_entropy_%x_%j.err
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1

set -euo pipefail
mkdir -p /scratch/ap7151/neurips-week/slurm_logs
H5_PATH="${H5_PATH:?H5_PATH required}"
BINS="${BINS:-200}"

CODE=/scratch/ap7151/neurips-week/05_thiago-e2e
echo "host=$(hostname) date=$(date) H5_PATH=$H5_PATH bins=$BINS"

singularity exec --nv \
    --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && \
        PYTHONUNBUFFERED=1 HDF5_USE_FILE_LOCKING=FALSE \
        H5_PATH='${H5_PATH}' \
        cd ${CODE} && \
        python3 comparison/compute_xy_entropy.py --bins '${BINS}'"

echo "done date=$(date)"
