#!/bin/bash
#SBATCH --account=torch_pr_60_general
#SBATCH --job-name=ksbench_plot
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/ksbench_plot_%x_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/ksbench_plot_%x_%j.err

# 1×4 depth-vs-time raster per session, comparing all 4 configs.
# By default plots all 6 sessions; pass SESSION=dataset1_p1 for one.

set -euo pipefail
mkdir -p /scratch/ap7151/neurips-week/slurm_logs

EXTRA_ARGS=""
if [ -n "${SESSION:-}" ]; then
    EXTRA_ARGS="--session ${SESSION}"
fi

echo "[ksbench_plot] SESSION=${SESSION:-<all>}  JOB=${SLURM_JOB_ID}  $(date)"

singularity exec \
    --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && \
        PYTHONUNBUFFERED=1 \
        python3 /scratch/ap7151/neurips-week/ks-benchmarks/code/plot_depth_vs_time.py \
                ${EXTRA_ARGS}"

echo "[ksbench_plot] done at $(date)"
