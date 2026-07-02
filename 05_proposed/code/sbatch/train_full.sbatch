#!/bin/bash
#SBATCH --job-name=sln_dredge
#SBATCH --account=torch_pr_62_tandon_priority
#SBATCH --partition=h100_tandon
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=10:00:00
#SBATCH --signal=USR1@60
#SBATCH --output=/scratch/ap7151/slurm_logs/sln_dredge_%j.out
#SBATCH --error=/scratch/ap7151/slurm_logs/sln_dredge_%j.err
#SBATCH --mail-type=BEGIN,END,FAIL,TIME_LIMIT
#SBATCH --mail-user=anushkpandey@gmail.com
# Override partition (still on torch_pr_62_tandon_priority):
#   sbatch --partition=a100_tandon train_full.sbatch

# Required env: H5_STEM (e.g. dataset1_p1), RUN_NAME
# Optional: SMOKE=1 → smoke flags
set -euo pipefail
mkdir -p /scratch/ap7151/slurm_logs

H5_STEM=${H5_STEM:-dataset1_p1}
RUN_NAME=${RUN_NAME:-sln_dredge_${H5_STEM}}
EXTRA_ARGS=${EXTRA_ARGS:-}
[[ "${SMOKE:-0}" == "1" ]] && EXTRA_ARGS="${EXTRA_ARGS} --smoke"

cd /scratch/ap7151/neurips-week/05_proposed/code

singularity exec --nv \
    --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "
        source /ext3/env.sh
        export H5_STEM=${H5_STEM}
        python3 train_sln_dredge_iterative.py \
            --run-name ${RUN_NAME} \
            ${EXTRA_ARGS}
    "
