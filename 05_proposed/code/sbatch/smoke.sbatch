#!/bin/bash
#SBATCH --job-name=sln_smoke
#SBATCH --account=torch_pr_62_tandon_priority
#SBATCH --partition=h100_tandon
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=0:30:00
#SBATCH --output=/scratch/ap7151/slurm_logs/sln_smoke_%j.out
#SBATCH --error=/scratch/ap7151/slurm_logs/sln_smoke_%j.err
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=anushkpandey@gmail.com
# a100_tandon also acceptable (different QOS bucket); override via:
#   sbatch --partition=a100_tandon smoke.sbatch  (account stays the same)

# End-to-end smoke (--smoke clips to ~80 train + 20 val bins, K=2, E=1).
# Required env: H5_STEM (default dataset1_p1), RUN_NAME, NO_DREDGE (0|1)
set -euo pipefail
mkdir -p /scratch/ap7151/slurm_logs

H5_STEM=${H5_STEM:-dataset1_p1}
RUN_NAME=${RUN_NAME:-smoke_${H5_STEM}}
EXTRA_ARGS=${EXTRA_ARGS:-}
[[ "${NO_DREDGE:-0}" == "1" ]] && EXTRA_ARGS="${EXTRA_ARGS} --no-dredge"

cd /scratch/ap7151/neurips-week/05_proposed/code

singularity exec --nv \
    --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "
        source /ext3/env.sh
        export H5_STEM=${H5_STEM}
        nvidia-smi -L
        echo '[sbatch] starting python …'
        python3 -u train_sln_dredge_iterative.py \
            --run-name ${RUN_NAME} --smoke ${EXTRA_ARGS}
        echo '[sbatch] python exit=\$?'
    "
