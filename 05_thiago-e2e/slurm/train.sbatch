#!/bin/bash
#SBATCH --job-name=enc_train
#SBATCH --account=torch_pr_62_tandon_priority
#SBATCH --partition=a100_tandon
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/enc_train_%x_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/enc_train_%x_%j.err
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=ap7151@nyu.edu

# Pretrain transformer from scratch on the H5 in $H5_PATH (defaults to
# dataset1_p1.h5 via config.py). Submit examples:
#   sbatch --export=ALL,INPUT_FIELD=waveforms_tpca,RUN_NAME=tpca2tpca slurm/train.sbatch
#   sbatch --export=ALL,INPUT_FIELD=waveforms,     RUN_NAME=raw2tpca  slurm/train.sbatch
#   sbatch --export=ALL,H5_PATH=/scratch/ap7151/neurips-week/01_localization/h5/dataset2_p1.h5,\
#                       INPUT_FIELD=waveforms,RUN_NAME=raw2tpca_d2p1 slurm/train.sbatch

set -euo pipefail
mkdir -p /scratch/ap7151/neurips-week/slurm_logs

INPUT_FIELD="${INPUT_FIELD:-waveforms_tpca}"
RUN_NAME="${RUN_NAME:-${INPUT_FIELD}_run}"
EPOCHS="${EPOCHS:-50}"
BATCH="${BATCH:-2048}"
H5_PATH="${H5_PATH:-/scratch/ap7151/neurips-week/01_localization/h5/dataset1_p1.h5}"

CODE=/scratch/ap7151/neurips-week/05_thiago-e2e
echo "host=$(hostname)  date=$(date)"
echo "H5_PATH=$H5_PATH  INPUT_FIELD=$INPUT_FIELD  RUN_NAME=$RUN_NAME"
nvidia-smi || true

singularity exec --nv \
    --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && \
        PYTHONUNBUFFERED=1 \
        HDF5_USE_FILE_LOCKING=FALSE \
        H5_PATH='${H5_PATH}' \
        cd ${CODE} && \
        python3 train.py \
            --input-field '${INPUT_FIELD}' \
            --run-name    '${RUN_NAME}' \
            --epochs      '${EPOCHS}' \
            --batch-size  '${BATCH}' && \
        python3 plot_metrics.py --runs '${RUN_NAME}'"

echo "done date=$(date)"
