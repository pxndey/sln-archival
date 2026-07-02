#!/bin/bash
#SBATCH --job-name=exp01_e2e
#SBATCH --account=torch_pr_62_tandon_priority
#SBATCH --partition=a100_tandon
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/exp01_%x_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/exp01_%x_%j.err
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=ap7151@nyu.edu

# Residual head + ICP target (anchor 0 only — anchor 578 dropped).
# 12-job matrix: 6 stems × 2 unfreeze.
#
# Submit per (stem, unfreeze):
#   UNFREEZE=head            STEM=dataset1_p1 \
#     sbatch --export=ALL experiments/01_residual_icp/slurm/train.sbatch

set -euo pipefail
mkdir -p /scratch/ap7151/neurips-week/slurm_logs

PRETRAINED="${PRETRAINED:-raw2tpca_${STEM}}"
UNFREEZE="${UNFREEZE:-head}"
FAMILY="${FAMILY:-rigid}"
EPOCHS="${EPOCHS:-20}"
BATCH="${BATCH:-2048}"
LR="${LR:-3e-4}"
INPUT_FIELD="${INPUT_FIELD:-waveforms}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-4}"
EARLY_STOP_PATIENCE="${EARLY_STOP_PATIENCE:-6}"
SCHED_PATIENCE="${SCHED_PATIENCE:-2}"
H5_PATH="${H5_PATH:?H5_PATH required}"
STEM="${STEM:?STEM required}"

TXD_BASE=/scratch/ap7151/neurips-week/04_matching/results/transforms_icp
ANCHOR_JSON="${TXD_BASE}/${STEM}/pairwise_transform_matrices.json"
RUN_NAME="exp01_a0_${UNFREEZE}_${STEM}"

CODE=/scratch/ap7151/neurips-week/05_thiago-e2e
echo "host=$(hostname)  date=$(date)  RUN_NAME=$RUN_NAME"
echo "STEM=$STEM  H5_PATH=$H5_PATH  ANCHOR_JSON=$ANCHOR_JSON"
nvidia-smi || true

singularity exec --nv \
    --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && \
        PYTHONUNBUFFERED=1 \
        HDF5_USE_FILE_LOCKING=FALSE \
        H5_PATH='${H5_PATH}' \
        cd ${CODE} && \
        python3 train_e2e.py \
            --predict-residual \
            --target-source icp_json \
            --input-field         '${INPUT_FIELD}' \
            --pretrained-run      '${PRETRAINED}' \
            --anchor-json         '${ANCHOR_JSON}' \
            --anchor-family       '${FAMILY}' \
            --unfreeze            '${UNFREEZE}' \
            --run-name            '${RUN_NAME}' \
            --epochs              '${EPOCHS}' \
            --batch-size          '${BATCH}' \
            --lr                  '${LR}' \
            --weight-decay        '${WEIGHT_DECAY}' \
            --early-stop-patience '${EARLY_STOP_PATIENCE}' \
            --sched-patience      '${SCHED_PATIENCE}' && \
        python3 plot_metrics.py --runs '${RUN_NAME}' || true"

echo "done date=$(date)"
