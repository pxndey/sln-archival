#!/usr/bin/env bash
# Inline smoke test (no sbatch). Runs trainer with --smoke (K=2, E=1, ~80 bins).
# Used to catch shape/NaN/import errors before submitting the full job.
set -euo pipefail

H5_STEM=${H5_STEM:-dataset1_p1}
RUN_NAME=${RUN_NAME:-smoke_${H5_STEM}}
EXTRA_ARGS=${EXTRA_ARGS:-}
NO_DREDGE=${NO_DREDGE:-0}
[[ "${NO_DREDGE}" == "1" ]] && EXTRA_ARGS="${EXTRA_ARGS} --no-dredge"

cd "$(dirname "$0")/.."

singularity exec --nv \
    --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "
        source /ext3/env.sh
        export H5_STEM=${H5_STEM}
        python3 train_sln_dredge_iterative.py \
            --run-name ${RUN_NAME} --smoke ${EXTRA_ARGS}
    "
