#!/bin/bash
#SBATCH --job-name=exp02_dredge
#SBATCH --account=torch_pr_62_tandon_priority
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/exp02_dredge_%x_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/exp02_dredge_%x_%j.err
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=ap7151@nyu.edu

set -euo pipefail
mkdir -p /scratch/ap7151/neurips-week/slurm_logs
H5_PATH="${H5_PATH:?H5_PATH required}"
MODE="${MODE:-both}"

CODE=/scratch/ap7151/neurips-week/05_thiago-e2e
echo "host=$(hostname)  date=$(date)  H5_PATH=$H5_PATH  MODE=$MODE"

singularity exec \
    --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && \
        PYTHONUNBUFFERED=1 \
        HDF5_USE_FILE_LOCKING=FALSE \
        H5_PATH='${H5_PATH}' \
        cd ${CODE} && \
        python3 experiments/02_dredge_wrap/run_dredge.py --mode '${MODE}'"

echo "done date=$(date)"
