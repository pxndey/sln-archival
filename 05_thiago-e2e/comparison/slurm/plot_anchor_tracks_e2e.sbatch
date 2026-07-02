#!/bin/bash
#SBATCH --job-name=plot_e2e_anc
#SBATCH --account=torch_pr_62_tandon_priority
#SBATCH --partition=a100_tandon
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/plot_e2e_anc_%x_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/plot_e2e_anc_%x_%j.err
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1

# Submit:
#   ANCHOR=0   sbatch --export=ALL --job-name=plot_e2e_a0   slurm/plot_anchor_tracks_e2e.sbatch

set -euo pipefail
mkdir -p /scratch/ap7151/neurips-week/slurm_logs

ANCHOR="${ANCHOR:-0}"
HEAD_RUN="${HEAD_RUN:-e2e_a${ANCHOR}_head}"
HEAD_LAST_RUN="${HEAD_LAST_RUN:-e2e_a${ANCHOR}_head_plus_last}"
H5_PATH="${H5_PATH:-/scratch/ap7151/neurips-week/01_localization/h5/dataset1_p1.h5}"
# 04_matching layout: anchor 0 -> transforms_icp/<stem>/. Plot script
# default is the legacy anchor0_seeded subdir which doesn't exist in
# our tree, so override here.
ICP_SUBDIR="${ICP_SUBDIR:-}"

CODE=/scratch/ap7151/neurips-week/05_thiago-e2e
echo "host=$(hostname)  date=$(date)  H5_PATH=$H5_PATH  ANCHOR=$ANCHOR"
nvidia-smi || true

singularity exec --nv \
    --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && \
        PYTHONUNBUFFERED=1 \
        HDF5_USE_FILE_LOCKING=FALSE \
        H5_PATH='${H5_PATH}' \
        cd ${CODE} && \
        python3 comparison/plot_anchor_tracks_e2e.py \
            --anchor '${ANCHOR}' \
            --head-run '${HEAD_RUN}' \
            --head-last-run '${HEAD_LAST_RUN}' \
            ${ICP_SUBDIR:+--icp-subdir ${ICP_SUBDIR}}"

echo "done date=$(date)"
