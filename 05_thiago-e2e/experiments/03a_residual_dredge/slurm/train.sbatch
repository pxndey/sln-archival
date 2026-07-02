#!/bin/bash
#SBATCH --job-name=exp03a_e2e
#SBATCH --account=torch_pr_62_tandon_priority
#SBATCH --partition=a100_tandon
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/exp03a_%x_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/exp03a_%x_%j.err
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=ap7151@nyu.edu

# Residual head + DREDge target. Reduces the matrix to 12 jobs (no anchor
# axis since DREDge is implicitly anchored at t=0).
#
# Submit per (stem, unfreeze):
#   STEM=dataset1_p1 UNFREEZE=head H5_PATH=$H5_DIR/dataset1_p1.h5 \
#     sbatch --export=ALL experiments/03a_residual_dredge/slurm/train.sbatch

set -euo pipefail
mkdir -p /scratch/ap7151/neurips-week/slurm_logs

PRETRAINED="${PRETRAINED:-raw2tpca_${STEM}}"
UNFREEZE="${UNFREEZE:-head}"
DREDGE_MODE="${DREDGE_MODE:-nonrigid}"
EPOCHS="${EPOCHS:-20}"
BATCH="${BATCH:-2048}"
LR="${LR:-3e-4}"
INPUT_FIELD="${INPUT_FIELD:-waveforms}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-4}"
EARLY_STOP_PATIENCE="${EARLY_STOP_PATIENCE:-6}"
SCHED_PATIENCE="${SCHED_PATIENCE:-2}"
H5_PATH="${H5_PATH:?H5_PATH required}"
STEM="${STEM:?STEM required}"

DREDGE_NPZ=/scratch/ap7151/neurips-week/05_thiago-e2e/comparison/dredge_outputs/${STEM}/${DREDGE_MODE}/motion.npz
RUN_NAME="exp03a_${UNFREEZE}_${STEM}"

CODE=/scratch/ap7151/neurips-week/05_thiago-e2e
echo "host=$(hostname)  date=$(date)  RUN_NAME=$RUN_NAME"
echo "STEM=$STEM  H5_PATH=$H5_PATH  DREDGE_NPZ=$DREDGE_NPZ"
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
            --target-source dredge_npz \
            --dredge-motion       '${DREDGE_NPZ}' \
            --input-field         '${INPUT_FIELD}' \
            --pretrained-run      '${PRETRAINED}' \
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
