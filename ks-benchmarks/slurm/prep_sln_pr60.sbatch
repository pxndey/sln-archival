#!/bin/bash
#SBATCH --account=torch_pr_60_general
#SBATCH --job-name=prep_sln
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/prep_sln_%x_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/prep_sln_%x_%j.err

# Convert SLN inference cache → ks-benchmarks ext_loc_sln.npz +
# ext_drift_sln/ SI Motion folder. Pure file shuffle, CPU only, ~seconds.

set -euo pipefail
mkdir -p /scratch/ap7151/neurips-week/slurm_logs

if [ -z "${SESSION:-}" ]; then
    echo "ERROR: SESSION env var not set." >&2
    exit 2
fi

echo "[prep_sln] SESSION=${SESSION}  JOB=${SLURM_JOB_ID}  $(date)"

singularity exec \
    --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && \
        PYTHONUNBUFFERED=1 \
        python3 /scratch/ap7151/neurips-week/ks-benchmarks/code/prep_sln.py \
                --session ${SESSION} ${OVERWRITE:+--overwrite}"

echo "[prep_sln] done at $(date)"
