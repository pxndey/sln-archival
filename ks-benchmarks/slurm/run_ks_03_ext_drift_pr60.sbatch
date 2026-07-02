#!/bin/bash
#SBATCH --account=torch_pr_60_general
#SBATCH --job-name=ks_03_ext_drift
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=5:00:00
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/ks_03_ext_drift_%x_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/ks_03_ext_drift_%x_%j.err

# Same as run_ks_03_ext_drift.sbatch but on torch_pr_60_general with no
# --partition pinned — let the scheduler land us on whatever GPU is open.

set -euo pipefail
mkdir -p /scratch/ap7151/neurips-week/slurm_logs

if [ -z "${SESSION:-}" ]; then
    echo "ERROR: SESSION env var not set." >&2
    exit 2
fi

echo "[ks_03_ext_drift] SESSION=${SESSION}  JOB=${SLURM_JOB_ID}  $(date)"

singularity exec --nv \
    --overlay /scratch/ap7151/envs/pytorch-ibl.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && \
        PYTHONUNBUFFERED=1 \
        HDF5_USE_FILE_LOCKING=FALSE \
        PYTHONPATH=/scratch/ap7151/neurips-week/ks-benchmarks/code/sitecompat:\${PYTHONPATH:-} \
        python3 /scratch/ap7151/neurips-week/ks-benchmarks/code/run_ks_03_ext_drift.py \
                --session ${SESSION} ${OVERWRITE:+--overwrite}"

echo "[ks_03_ext_drift] done at $(date)"
