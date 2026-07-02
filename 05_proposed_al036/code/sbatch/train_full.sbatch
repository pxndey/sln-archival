#!/bin/bash
#SBATCH --job-name=al036_ssl
#SBATCH --account=torch_pr_60_tandon_priority
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --signal=USR1@60
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/al036_ssl_%x_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/al036_ssl_%x_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=anushkpandey@gmail.com

# Required env: H5_STEM (e.g. AL036_2020-02-14), SHANK (0..3), H5_PATH
# Optional: RUN_NAME (default sln_dredge_<H5_STEM>_s<SHANK>),
#           MAX_TIME_S (default 600), SMOKE=1, NO_DREDGE=1, EXTRA_ARGS

set -euo pipefail
mkdir -p /scratch/ap7151/neurips-week/slurm_logs

H5_STEM=${H5_STEM:?H5_STEM required}
SHANK=${SHANK:?SHANK required}
H5_PATH=${H5_PATH:-/scratch/ap7151/neurips-week/01_localization/h5/${H5_STEM}.h5}
MAX_TIME_S=${MAX_TIME_S:-600}
RUN_NAME=${RUN_NAME:-sln_dredge_${H5_STEM}_s${SHANK}}
EXTRA_ARGS=${EXTRA_ARGS:-}
[[ "${SMOKE:-0}" == "1" ]]     && EXTRA_ARGS="${EXTRA_ARGS} --smoke"
[[ "${NO_DREDGE:-0}" == "1" ]] && EXTRA_ARGS="${EXTRA_ARGS} --no-dredge"

cd /scratch/ap7151/neurips-week/05_proposed_al036/code

singularity exec --nv \
    --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "
        source /ext3/env.sh
        export PYTHONUNBUFFERED=1
        export HDF5_USE_FILE_LOCKING=FALSE
        export H5_STEM='${H5_STEM}'
        export SHANK='${SHANK}'
        export H5_PATH='${H5_PATH}'
        export MAX_TIME_S='${MAX_TIME_S}'
        python3 train_sln_dredge_iterative.py \
            --run-name '${RUN_NAME}' \
            ${EXTRA_ARGS}
    "
