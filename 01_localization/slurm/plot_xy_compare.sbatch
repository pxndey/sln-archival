#!/bin/bash
# Generate the cache-vs-new comparison scatter plot for one session, queued
# afterok on the 12 per-session H5 builders. Pass SESSION via --export.
#
#   sbatch --dependency=afterok:<JID1>:<JID2>:... \
#          --export=SESSION=AL032_2020-06-03 \
#          plot_xy_compare.sbatch

#SBATCH --account=torch_pr_60_general
#SBATCH --job-name=plot_xy
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/plot_xy_%x_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/plot_xy_%x_%j.err

set -euo pipefail

if [ -z "${SESSION:-}" ]; then
    echo "ERROR: SESSION env var not set." >&2
    exit 2
fi

echo "[plot_xy_compare.sbatch] SESSION=${SESSION}  JOB=${SLURM_JOB_ID}  $(date)"

singularity exec \
    --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && \
        python3 /scratch/ap7151/neurips-week/01_localization/code/plot_xy_compare.py \
                --session ${SESSION}"

echo "[plot_xy_compare.sbatch] done at $(date)"
