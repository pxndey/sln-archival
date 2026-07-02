#!/bin/bash
#SBATCH --job-name=exp03b_sw3d
#SBATCH --account=torch_pr_62_tandon_priority
#SBATCH --partition=a100_tandon
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/exp03b_%x_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/exp03b_%x_%j.err
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=ap7151@nyu.edu

# Self-supervised SW3D loss + variance hinge ablation, three variants:
#   VARIANT=baseline   α=1, λ=0, β=0   (replicates exp03a)
#   VARIANT=sw3d_pure  α=0, λ=1, β=1   (only SW3D + anti-collapse)
#   VARIANT=sw3d_dual  α=1, λ=1, β=0   (DREDge-y + SW3D, no hinge)
#
# Submit per (variant, stem):
#   STEM=dataset1_p1 VARIANT=baseline H5_PATH=$H5_DIR/dataset1_p1.h5 \
#     sbatch --export=ALL experiments/03b_sw3d/slurm/train.sbatch
# Smoke runs use MAX_STEPS=500 + EPOCHS=1; full runs leave them unset.

set -euo pipefail
mkdir -p /scratch/ap7151/neurips-week/slurm_logs

VARIANT="${VARIANT:?VARIANT required: one of baseline | sw3d_pure | sw3d_dual}"
STEM="${STEM:?STEM required}"
H5_PATH="${H5_PATH:?H5_PATH required}"

PRETRAINED="${PRETRAINED:-raw2tpca_${STEM}}"
UNFREEZE="${UNFREEZE:-head_plus_last}"
DREDGE_MODE="${DREDGE_MODE:-nonrigid}"
EPOCHS="${EPOCHS:-20}"
BATCH="${BATCH:-2048}"
LR="${LR:-3e-4}"
INPUT_FIELD="${INPUT_FIELD:-waveforms}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-4}"
EARLY_STOP_PATIENCE="${EARLY_STOP_PATIENCE:-6}"
SCHED_PATIENCE="${SCHED_PATIENCE:-2}"
MAX_STEPS="${MAX_STEPS:--1}"
LOG_EVERY="${LOG_EVERY:-50}"

# SW3D defaults — overridable from env if needed.
N_BINS_T="${N_BINS_T:-30}"
N_SLICES="${N_SLICES:-64}"
SW3D_P="${SW3D_P:-2}"
SW3D_MODE="${SW3D_MODE:-adjacent}"
SW3D_MIN_SPB="${SW3D_MIN_SPB:-16}"

# Variant → default (alpha, lambda, beta). Each is overridable via env vars
# of the same name, so a single sbatch can run a coefficient sweep without
# editing this file (used by submit_full.sh after smoke retuning).
case "${VARIANT}" in
    baseline)   ALPHA="${ALPHA:-1.0}"; LAMBDA="${LAMBDA:-0.0}"; BETA="${BETA:-0.0}" ;;
    sw3d_pure)  ALPHA="${ALPHA:-0.0}"; LAMBDA="${LAMBDA:-1.0}"; BETA="${BETA:-1.0}" ;;
    sw3d_dual)  ALPHA="${ALPHA:-1.0}"; LAMBDA="${LAMBDA:-1.0}"; BETA="${BETA:-0.0}" ;;
    *) echo "[exp03b] unknown VARIANT=${VARIANT}" >&2; exit 2 ;;
esac

DREDGE_NPZ=/scratch/ap7151/neurips-week/05_thiago-e2e/comparison/dredge_outputs/${STEM}/${DREDGE_MODE}/motion.npz
RUN_TAG="${RUN_TAG:-${VARIANT}}"
RUN_NAME="exp03b_${RUN_TAG}_${UNFREEZE}_${STEM}"

CODE=/scratch/ap7151/neurips-week/05_thiago-e2e
echo "host=$(hostname)  date=$(date)  RUN_NAME=${RUN_NAME}"
echo "VARIANT=${VARIANT}  ALPHA=${ALPHA}  LAMBDA=${LAMBDA}  BETA=${BETA}"
echo "STEM=${STEM}  H5_PATH=${H5_PATH}  DREDGE_NPZ=${DREDGE_NPZ}"
echo "MAX_STEPS=${MAX_STEPS}  EPOCHS=${EPOCHS}  BATCH=${BATCH}"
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
            --sched-patience      '${SCHED_PATIENCE}' \
            --log-every           '${LOG_EVERY}' \
            --alpha-y-dredge      '${ALPHA}' \
            --lambda-sw3d         '${LAMBDA}' \
            --beta-var            '${BETA}' \
            --n-bins-t            '${N_BINS_T}' \
            --n-slices            '${N_SLICES}' \
            --sw3d-p              '${SW3D_P}' \
            --sw3d-mode           '${SW3D_MODE}' \
            --sw3d-min-spikes-per-bin '${SW3D_MIN_SPB}' \
            --max-steps           '${MAX_STEPS}'"

echo "done date=$(date)"
