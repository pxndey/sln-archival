#!/bin/bash
#SBATCH --job-name=enc_e2e
#SBATCH --account=torch_pr_62_tandon_priority
#SBATCH --partition=a100_tandon
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/enc_e2e_%x_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/enc_e2e_%x_%j.err
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=ap7151@nyu.edu

# Drives train_e2e.py for one (anchor=0, unfreeze) variant. Anchor JSON is
# 04_matching/transforms_icp/<stem>/pairwise_transform_matrices.json
# (built by 04_matching/transforms_icp.py with --anchor-bin 0).
#
# Anchor 578 was dropped from the pipeline (only anchor 0 going forward).
#
# Submit examples (one job per (stem, unfreeze); launch in parallel):
#   UNFREEZE=head            sbatch --export=ALL slurm/train_e2e.sbatch
#   UNFREEZE=head_plus_last  sbatch --export=ALL slurm/train_e2e.sbatch
#
# To run on a different recording, also pass H5_PATH and TXD_STEM (the
# subdir under 04_matching/results/transforms_icp/ for that recording's
# JSON). Example:
#   UNFREEZE=head TXD_STEM=dataset2_p1 \
#     H5_PATH=/scratch/ap7151/neurips-week/01_localization/h5/dataset2_p1.h5 \
#     sbatch --export=ALL slurm/train_e2e.sbatch

set -euo pipefail
mkdir -p /scratch/ap7151/neurips-week/slurm_logs

PRETRAINED="${PRETRAINED:-raw2tpca}"
UNFREEZE="${UNFREEZE:-head}"
FAMILY="${FAMILY:-affine}"
EPOCHS="${EPOCHS:-20}"
BATCH="${BATCH:-2048}"
LR="${LR:-3e-4}"
INPUT_FIELD="${INPUT_FIELD:-waveforms}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-4}"
EARLY_STOP_PATIENCE="${EARLY_STOP_PATIENCE:-6}"
SCHED_PATIENCE="${SCHED_PATIENCE:-2}"
H5_PATH="${H5_PATH:-/scratch/ap7151/neurips-week/01_localization/h5/dataset1_p1.h5}"
TXD_STEM="${TXD_STEM:-dataset1_p1}"

# 04_matching writes pairwise_transform_matrices.json under
# transforms_icp/<stem>/ (anchor 0).
TXD_BASE="/scratch/ap7151/neurips-week/04_matching/results/transforms_icp"
ANCHOR_JSON="${TXD_BASE}/${TXD_STEM}/pairwise_transform_matrices.json"
RUN_NAME="${RUN_NAME:-e2e_a0_${UNFREEZE}}"

CODE=/scratch/ap7151/neurips-week/05_thiago-e2e
echo "host=$(hostname)  date=$(date)"
echo "UNFREEZE=$UNFREEZE  FAMILY=$FAMILY  RUN_NAME=$RUN_NAME"
echo "H5_PATH=$H5_PATH"
echo "PRETRAINED=$PRETRAINED  ANCHOR_JSON=$ANCHOR_JSON"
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
