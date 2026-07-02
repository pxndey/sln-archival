#!/bin/bash
# Two-stage chain:
#   1. build_split_half.py  — extract per-unit split-half waveforms from
#      iblsorter sort + raw .bin (uses pytorch-ibl.ext3 since it has spikeglx).
#   2. run_unitmatch.py     — run UnitMatchPy on the half1/half2 pair (uses
#      pytorch.ext3 since UnitMatchPy needs numpy<2.0).
#
# This sbatch only runs stage 2; stage 1 is run from the launcher script
# `submit_unitmatch_dataset1_p1_splithalf.sh` so the build can be checked
# before the UM job starts.

#SBATCH --account=torch_pr_62_tandon_priority
#SBATCH --partition=cpu_short
#SBATCH --job-name=um_dataset1_p1_splithalf
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/um_dataset1_p1_splithalf_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/um_dataset1_p1_splithalf_%j.err
#SBATCH --mail-type=BEGIN,END,INVALID_DEPEND
#SBATCH --mail-user=ap7151@nyu.edu

set -euo pipefail

mkdir -p /scratch/ap7151/neurips-week/slurm_logs \
         /scratch/ap7151/neurips-week/03_preloc-unitmatch/dataset1_p1_splithalf

CONFIG=/scratch/ap7151/neurips-week/03_preloc-unitmatch/configs/dataset1_p1_splithalf_run_config.json
SCRIPT=/scratch/ap7151/neurips-week/03_preloc-unitmatch/code/run_unitmatch.py

echo "[um_split] config=${CONFIG}"
echo "[um_split] script=${SCRIPT}"
echo "[um_split] starting at $(date)"

singularity exec \
    --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && \
        PYTHONUNBUFFERED=1 \
        HDF5_USE_FILE_LOCKING=FALSE \
        MPLCONFIGDIR=/scratch/ap7151/neurips-week/03_preloc-unitmatch/dataset1_p1_splithalf/_mpl_cache \
        python3 ${SCRIPT} --config ${CONFIG} ${FORCE:+--force}"

echo "[um_split] done at $(date)"
