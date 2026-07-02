#!/bin/bash
# Smoke-test submitter for exp03b: 500 optimizer steps each, three variants on
# dataset1_p1. Tags runs with `_smoke` so they don't collide with full runs.
#
# Usage:
#   ./experiments/03b_sw3d/slurm/submit_smoke.sh
#   STEM=dataset1_p2 ./experiments/03b_sw3d/slurm/submit_smoke.sh

set -euo pipefail
ROOT=/scratch/ap7151/neurips-week/05_thiago-e2e
H5_DIR=/scratch/ap7151/neurips-week/01_localization/h5
STEM="${STEM:-dataset1_p1}"
H5_PATH="${H5_PATH:-${H5_DIR}/${STEM}.h5}"

if [ ! -f "${H5_PATH}" ]; then
    echo "[smoke] H5_PATH not found: ${H5_PATH}" >&2; exit 1
fi

JIDS=()
for VARIANT in baseline sw3d_pure sw3d_dual; do
    JID=$(sbatch --parsable \
        --export=ALL,VARIANT=${VARIANT},STEM=${STEM},H5_PATH=${H5_PATH},MAX_STEPS=500,EPOCHS=1,RUN_TAG=${VARIANT}_smoke,LOG_EVERY=25 \
        ${ROOT}/experiments/03b_sw3d/slurm/train.sbatch)
    echo "[smoke] submitted ${VARIANT} → JID=${JID}  RUN=exp03b_${VARIANT}_smoke_head_plus_last_${STEM}"
    JIDS+=("${JID}")
done

echo "[smoke] all jobs queued: ${JIDS[*]}"
echo "[smoke] when all three are COMPLETED, run:"
echo "  singularity exec --overlay /scratch/ap7151/envs/pytorch.ext3:ro \\"
echo "    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \\"
echo "    /bin/bash -c \"source /ext3/env.sh && cd ${ROOT} && \\"
echo "        python3 experiments/03b_sw3d/plot_smoke.py --stem ${STEM}\""
