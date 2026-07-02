#!/bin/bash
#SBATCH --job-name=enc_xy
#SBATCH --account=torch_pr_62_tandon_priority
#SBATCH --partition=h100_tandon
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/enc_xy_%x_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/enc_xy_%x_%j.err
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:h100:1

# Submit:
#   sbatch --export=ALL slurm/plot_xy_density.sbatch                                  # both pretrain runs, val, global
#   sbatch --export=ALL,COORDS=local slurm/plot_xy_density.sbatch
#   sbatch --export=ALL,RUNS="raw2tpca",SPLIT=val slurm/plot_xy_density.sbatch

set -euo pipefail
mkdir -p /scratch/ap7151/neurips-week/slurm_logs

RUNS="${RUNS:-raw2tpca tpca2tpca}"
SPLIT="${SPLIT:-val}"
COORDS="${COORDS:-global}"
BINS="${BINS:-300}"
MAX_POINTS="${MAX_POINTS:-0}"
AXES_PAIRS="${AXES_PAIRS:-xy,yz}"
H5_PATH="${H5_PATH:-/scratch/ap7151/neurips-week/01_localization/h5/dataset1_p1.h5}"

CODE=/scratch/ap7151/neurips-week/05_thiago-e2e
echo "host=$(hostname)  date=$(date)  RUNS=$RUNS  SPLIT=$SPLIT  COORDS=$COORDS  H5_PATH=$H5_PATH"
nvidia-smi || true

singularity exec --nv \
    --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && \
        PYTHONUNBUFFERED=1 \
        HDF5_USE_FILE_LOCKING=FALSE \
        H5_PATH='${H5_PATH}' \
        cd ${CODE} && \
        python3 plot_xy_density.py \
            --runs ${RUNS} \
            --split '${SPLIT}' \
            --coords '${COORDS}' \
            --bins '${BINS}' \
            --max-points '${MAX_POINTS}' \
            --axes-pairs '${AXES_PAIRS}'"

echo "done date=$(date)"
