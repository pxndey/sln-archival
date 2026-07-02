#!/bin/bash
#SBATCH --job-name=bench_icp
#SBATCH --account=torch_pr_62_tandon_priority
#SBATCH --partition=cpu_short
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/bench_icp_%x_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/bench_icp_%x_%j.err
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G

# Submit:
#   sbatch --export=ALL slurm/benchmark_icp.sbatch                                       # full recording, ICP only
#   sbatch --export=ALL,TIME_WINDOW=300:1958 slurm/benchmark_icp.sbatch                  # custom time window
#
# To also score e2e models, override partition + add gpu, and pass
# space-separated run names via E2E_RUNS:
#   sbatch --partition=a100_tandon --gres=gpu:1 \
#          --export=ALL,E2E_RUNS="e2e_a0_head e2e_a0_head_plus_last" \
#          slurm/benchmark_icp.sbatch

set -euo pipefail
mkdir -p /scratch/ap7151/neurips-week/slurm_logs

TIME_WINDOW="${TIME_WINDOW:-}"
E2E_RUNS="${E2E_RUNS:-}"
H5_PATH="${H5_PATH:-/scratch/ap7151/neurips-week/01_localization/h5/dataset1_p1.h5}"

CODE=/scratch/ap7151/neurips-week/05_thiago-e2e
echo "host=$(hostname)  date=$(date)  H5_PATH=$H5_PATH  TIME_WINDOW=$TIME_WINDOW  E2E_RUNS=$E2E_RUNS"

NV_FLAG=""
if [ -n "$E2E_RUNS" ]; then NV_FLAG="--nv"; fi

# Build extra args
EXTRA="${EXTRA_ARGS:-}"
[ -n "$TIME_WINDOW" ] && EXTRA="$EXTRA --time-window $TIME_WINDOW"
for r in $E2E_RUNS; do EXTRA="$EXTRA --e2e-run $r"; done

singularity exec $NV_FLAG \
    --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && \
        PYTHONUNBUFFERED=1 \
        HDF5_USE_FILE_LOCKING=FALSE \
        H5_PATH='${H5_PATH}' \
        cd ${CODE} && \
        python3 comparison/benchmark_icp.py ${EXTRA}"

echo "done date=$(date)"
