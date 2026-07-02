#!/bin/bash
#SBATCH --job-name=dredge
#SBATCH --account=torch_pr_62_tandon_priority
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/dredge_%x_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/dredge_%x_%j.err
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=ap7151@nyu.edu

# DREDge baseline drift estimation. Runs SpikeInterface's estimate_motion
# against the H5 in $H5_PATH; outputs go to comparison/dredge_outputs/<stem>/.
# Needs the raw .bin file in RAW_DIR (override per dataset).
#
# Submit per recording:
#   sbatch --export=ALL,H5_PATH=$H5_DIR/dataset1_p1.h5,\
#                       RAW_DIR=/scratch/ap7151/neurips-week/00_raw/data/neurips-26-extra-motion/dataset1,\
#                       PROBE=p1 \
#          slurm/dredge.sbatch

set -euo pipefail
mkdir -p /scratch/ap7151/neurips-week/slurm_logs

MODE="${MODE:-both}"
H5_PATH="${H5_PATH:-/scratch/ap7151/neurips-week/01_localization/h5/dataset1_p1.h5}"

CODE=/scratch/ap7151/neurips-week/05_thiago-e2e
echo "host=$(hostname)  date=$(date)  H5_PATH=$H5_PATH  MODE=$MODE"

singularity exec \
    --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && \
        PYTHONUNBUFFERED=1 \
        HDF5_USE_FILE_LOCKING=FALSE \
        H5_PATH='${H5_PATH}' \
        cd ${CODE}/comparison && \
        python3 dredge_dataset1_p1.py --mode '${MODE}'"

echo "done date=$(date)"
