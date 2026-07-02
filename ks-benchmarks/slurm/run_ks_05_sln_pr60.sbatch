#!/bin/bash
#SBATCH --account=torch_pr_60_general
#SBATCH --job-name=ks_05_sln
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=5:00:00
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/ks_05_sln_%x_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/ks_05_sln_%x_%j.err

# Config 5 — full SLN: external locs + external drift, both from
# 05_proposed/'s SLN+DREDGE checkpoints (via prep_sln.py).
# torch_pr_60_general / no partition pinned — scheduler picks the GPU.

set -euo pipefail
mkdir -p /scratch/ap7151/neurips-week/slurm_logs

if [ -z "${SESSION:-}" ]; then
    echo "ERROR: SESSION env var not set." >&2
    exit 2
fi

echo "[ks_05_sln] SESSION=${SESSION}  JOB=${SLURM_JOB_ID}  $(date)"
echo "[ks_05_sln] node=$(hostname)  gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo n/a)"

singularity exec --nv \
    --overlay /scratch/ap7151/envs/pytorch-ibl.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && \
        PYTHONUNBUFFERED=1 \
        HDF5_USE_FILE_LOCKING=FALSE \
        PYTHONPATH=/scratch/ap7151/neurips-week/ks-benchmarks/code/sitecompat:\${PYTHONPATH:-} \
        python3 /scratch/ap7151/neurips-week/ks-benchmarks/code/run_ks_05_sln.py \
                --session ${SESSION} ${OVERWRITE:+--overwrite}"

echo "[ks_05_sln] done at $(date)"
