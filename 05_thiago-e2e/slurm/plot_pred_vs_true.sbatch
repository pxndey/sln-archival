#!/bin/bash
#SBATCH --job-name=enc_pvt
#SBATCH --account=torch_pr_62_tandon_priority
#SBATCH --partition=h100_tandon
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/enc_pvt_%x_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/enc_pvt_%x_%j.err
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:h100:1

# Submit:
#   sbatch --export=ALL slurm/plot_pred_vs_true.sbatch                       # default: both pretrain runs, val
#   sbatch --export=ALL,SPLIT=test slurm/plot_pred_vs_true.sbatch
#   sbatch --export=ALL,RUNS="raw2tpca",SPLIT=val slurm/plot_pred_vs_true.sbatch

set -euo pipefail
mkdir -p /scratch/ap7151/neurips-week/slurm_logs

RUNS="${RUNS:-raw2tpca tpca2tpca}"
SPLIT="${SPLIT:-val}"
MAX_POINTS="${MAX_POINTS:-400000}"
H5_PATH="${H5_PATH:-/scratch/ap7151/neurips-week/01_localization/h5/dataset1_p1.h5}"

CODE=/scratch/ap7151/neurips-week/05_thiago-e2e
echo "host=$(hostname)  date=$(date)  RUNS=$RUNS  SPLIT=$SPLIT  H5_PATH=$H5_PATH"
nvidia-smi || true

singularity exec --nv \
    --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && \
        PYTHONUNBUFFERED=1 \
        HDF5_USE_FILE_LOCKING=FALSE \
        H5_PATH='${H5_PATH}' \
        cd ${CODE} && \
        python3 plot_pred_vs_true.py \
            --runs ${RUNS} \
            --split '${SPLIT}' \
            --max-points '${MAX_POINTS}'"

echo "done date=$(date)"
