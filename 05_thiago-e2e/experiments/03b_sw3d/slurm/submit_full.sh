#!/bin/bash
# Full-training submitter for exp03b: 50 epochs (early-stop patience 6),
# three variants on dataset1_p1 with the post-smoke coefficient matrix:
#   baseline   α=1, λ=0,    β=0    (= exp03a sanity baseline)
#   sw3d_pure  α=0, λ=0.1,  β=1    (self-supervised + variance hinge)
#   sw3d_dual  α=1, λ=0.1,  β=1    (DREDge-y anchor + SW3D, both with hinge)
#
# Coefficient retuning vs smoke:
#   - λ scaled 1.0 → 0.1 (loss-scale balance: SW3D was in µm², swamping
#     L_dredge in µm).
#   - β added to dual (was 0): smoke showed dual-without-hinge collapses
#     tr(Cov) to ~half of τ by step 350.
#
# Usage:
#   ./experiments/03b_sw3d/slurm/submit_full.sh
#   STEM=dataset1_p2 ./experiments/03b_sw3d/slurm/submit_full.sh
# Override the run tag if you want to keep prior runs:
#   RUN_TAG=full_v2 ./experiments/03b_sw3d/slurm/submit_full.sh

set -euo pipefail
ROOT=/scratch/ap7151/neurips-week/05_thiago-e2e
H5_DIR=/scratch/ap7151/neurips-week/01_localization/h5
STEM="${STEM:-dataset1_p1}"
H5_PATH="${H5_PATH:-${H5_DIR}/${STEM}.h5}"
EPOCHS="${EPOCHS:-50}"
EARLY_STOP_PATIENCE="${EARLY_STOP_PATIENCE:-6}"
LOG_EVERY="${LOG_EVERY:-200}"
RUN_TAG="${RUN_TAG:-full}"

if [ ! -f "${H5_PATH}" ]; then
    echo "[full] H5_PATH not found: ${H5_PATH}" >&2; exit 1
fi

# Coefficient overrides keyed off variant, applied via env-var overrides
# in train.sbatch's case statement.
submit_variant() {
    local variant="$1" alpha="$2" lambda_w="$3" beta="$4"
    local jid
    jid=$(sbatch --parsable \
        --export=ALL,VARIANT=${variant},STEM=${STEM},H5_PATH=${H5_PATH},EPOCHS=${EPOCHS},EARLY_STOP_PATIENCE=${EARLY_STOP_PATIENCE},LOG_EVERY=${LOG_EVERY},RUN_TAG=${RUN_TAG}_${variant},ALPHA=${alpha},LAMBDA=${lambda_w},BETA=${beta} \
        ${ROOT}/experiments/03b_sw3d/slurm/train.sbatch)
    echo "[full] ${variant}  α=${alpha} λ=${lambda_w} β=${beta}  → JID=${jid}  RUN=exp03b_${RUN_TAG}_${variant}_head_plus_last_${STEM}"
}

submit_variant baseline  1.0  0.0  0.0
submit_variant sw3d_pure 0.0  0.1  1.0
submit_variant sw3d_dual 1.0  0.1  1.0
