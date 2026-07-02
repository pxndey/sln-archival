#!/bin/bash
# TPCA smoke test on one session via sbatch.
#   SESSION=AL032_2020-06-03 sbatch slurm/smoke_test_tpca.sbatch
# Optional env vars:
#   N_COMPONENTS (default 7), N_TRAIN (default 50000), OVERWRITE (1 to pass --overwrite)

#SBATCH --account=torch_pr_60_general
#SBATCH --job-name=tpca_smoke
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/tpca_smoke_%x_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/tpca_smoke_%x_%j.err
# Mail flags intentionally omitted — emit emails from the afterok notifier
# (loc_h5_done / tpca_done) so we don't get 12+ BEGIN/END emails per run.

set -euo pipefail

mkdir -p /scratch/ap7151/neurips-week/slurm_logs \
         /scratch/ap7151/neurips-week/01_localization/models/tpca \
         /scratch/ap7151/neurips-week/99_figures/localization/tpca_smoke

if [ -z "${SESSION:-}" ]; then
    echo "ERROR: SESSION env var not set." >&2
    exit 2
fi

EXTRA_ARGS=""
if [ "${OVERWRITE:-0}" = "1" ]; then
    EXTRA_ARGS="${EXTRA_ARGS} --overwrite"
fi
if [ -n "${N_COMPONENTS:-}" ]; then
    EXTRA_ARGS="${EXTRA_ARGS} --n-components ${N_COMPONENTS}"
fi
if [ -n "${N_TRAIN:-}" ]; then
    EXTRA_ARGS="${EXTRA_ARGS} --n-train ${N_TRAIN}"
fi

echo "[tpca_smoke.sbatch] SESSION=${SESSION}  JOB=${SLURM_JOB_ID}  $(date)"
echo "[tpca_smoke.sbatch] EXTRA_ARGS=${EXTRA_ARGS}"

singularity exec \
    --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && \
        PYTHONUNBUFFERED=1 \
        HDF5_USE_FILE_LOCKING=FALSE \
        python3 /scratch/ap7151/neurips-week/01_localization/code/smoke_test_tpca.py \
                --session ${SESSION} ${EXTRA_ARGS}"

echo "[tpca_smoke.sbatch] done at $(date)"
