#!/bin/bash
# Stage 1 of split-half UnitMatch: build half1/half2 pseudo-session dirs
# from the iblsorter+bombcell sort of one session. Generic — takes SESSION
# via --export.

#SBATCH --account=torch_pr_62_tandon_priority
#SBATCH --partition=cpu_short
#SBATCH --job-name=build_split
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/build_split_%x_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/build_split_%x_%j.err

set -euo pipefail
mkdir -p /scratch/ap7151/neurips-week/slurm_logs

if [ -z "${SESSION:-}" ]; then
    echo "ERROR: SESSION env var not set." >&2
    exit 2
fi

SCRIPT=/scratch/ap7151/neurips-week/03_preloc-unitmatch/code/build_split_half.py
echo "[build_split] SESSION=${SESSION}  starting at $(date)"

singularity exec \
    --overlay /scratch/ap7151/envs/pytorch-ibl.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && \
        PYTHONUNBUFFERED=1 \
        HDF5_USE_FILE_LOCKING=FALSE \
        python3 ${SCRIPT} --session ${SESSION}"

echo "[build_split] done at $(date)"
