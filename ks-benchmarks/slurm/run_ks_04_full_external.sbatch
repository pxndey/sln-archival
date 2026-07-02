#!/bin/bash
#SBATCH --account=torch_pr_62_tandon_priority
#SBATCH --partition=l40s_public
#SBATCH --job-name=ks_04_full_external
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=5:00:00
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/ks_04_full_external_%x_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/ks_04_full_external_%x_%j.err

# Config 4 — fully external: both spike localizations AND drift estimate
# loaded from sidecar files. Requires outputs/prep/${SESSION}/{ext_loc.npz,
# ext_drift/} to exist (default paths; can be overridden in code with
# --ext-loc-npz / --ext-drift-dir).

set -euo pipefail
mkdir -p /scratch/ap7151/neurips-week/slurm_logs

if [ -z "${SESSION:-}" ]; then
    echo "ERROR: SESSION env var not set." >&2
    exit 2
fi

echo "[ks_04_full_external] SESSION=${SESSION}  JOB=${SLURM_JOB_ID}  $(date)"

singularity exec --nv \
    --overlay /scratch/ap7151/envs/pytorch-ibl.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && \
        PYTHONUNBUFFERED=1 \
        HDF5_USE_FILE_LOCKING=FALSE \
        DART_MAX_JOBS=0 \
        python3 /scratch/ap7151/neurips-week/ks-benchmarks/code/run_ks_04_full_external.py \
                --session ${SESSION} ${OVERWRITE:+--overwrite}"

echo "[ks_04_full_external] done at $(date)"
