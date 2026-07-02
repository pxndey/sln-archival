#!/bin/bash
#SBATCH --account=torch_pr_62_tandon_priority
#SBATCH --partition=cpu_short
#SBATCH --job-name=bombcell
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/bombcell_%x_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/bombcell_%x_%j.err

# Bombcell curation for one (config × session). Same canonical thresholds
# as 01_localization (snapshot of AL032/AL036 bombcell config) so the
# good/mua/noise call is comparable across configs.

set -euo pipefail
mkdir -p /scratch/ap7151/neurips-week/slurm_logs

if [ -z "${SESSION:-}" ]; then
    echo "ERROR: SESSION env var not set." >&2
    exit 2
fi
if [ -z "${CONFIG_NAME:-}" ]; then
    echo "ERROR: CONFIG_NAME env var not set (e.g. 01_stock)." >&2
    exit 2
fi

echo "[bombcell] SESSION=${SESSION}  CONFIG=${CONFIG_NAME}  JOB=${SLURM_JOB_ID}  $(date)"

singularity exec \
    --overlay /scratch/ap7151/envs/pytorch-ibl.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && \
        PYTHONUNBUFFERED=1 \
        HDF5_USE_FILE_LOCKING=FALSE \
        python3 /scratch/ap7151/neurips-week/ks-benchmarks/code/run_bombcell.py \
                --session ${SESSION} --config-name ${CONFIG_NAME} ${OVERWRITE:+--overwrite}"

echo "[bombcell] done at $(date)"
