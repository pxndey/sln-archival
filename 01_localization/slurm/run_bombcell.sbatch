#!/bin/bash
#SBATCH --account=torch_pr_62_tandon_priority
#SBATCH --partition=cpu_short
#SBATCH --job-name=bombcell
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/bombcell_%x_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/bombcell_%x_%j.err

# Stage K2: run bombcell quality metrics + good/mua/noise labelling on the
# iblsorter output for one session. CPU-only. Uses the canonical AL032/AL036
# threshold dict at code/bombcell_thresholds.json.

set -euo pipefail
mkdir -p /scratch/ap7151/neurips-week/slurm_logs

if [ -z "${SESSION:-}" ]; then
    echo "ERROR: SESSION env var not set." >&2
    exit 2
fi

echo "[bombcell] SESSION=${SESSION}  JOB=${SLURM_JOB_ID}  $(date)"

singularity exec \
    --overlay /scratch/ap7151/envs/pytorch-ibl.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && \
        PYTHONUNBUFFERED=1 \
        HDF5_USE_FILE_LOCKING=FALSE \
        python3 /scratch/ap7151/neurips-week/01_localization/code/run_bombcell.py \
                --session ${SESSION} ${OVERWRITE:+--overwrite}"

echo "[bombcell] done at $(date)"
