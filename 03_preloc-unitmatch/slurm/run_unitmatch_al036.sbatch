#!/bin/bash
# Run UnitMatchPy on the 16 AL036 sessions in /scratch/ap7151/neurips-week/00_raw/.
# Outputs ClusInfo.pickle + MatchTable.csv (plus auxiliary npz/pkl) to
# /scratch/ap7151/neurips-week/03_preloc-unitmatch/al036/.

#SBATCH --account=torch_pr_60_general
#SBATCH --job-name=um_al036
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/um_al036_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/um_al036_%j.err
#SBATCH --mail-type=BEGIN,END,INVALID_DEPEND
#SBATCH --mail-user=ap7151@nyu.edu

set -euo pipefail

mkdir -p /scratch/ap7151/neurips-week/slurm_logs \
         /scratch/ap7151/neurips-week/03_preloc-unitmatch/al036

CONFIG=/scratch/ap7151/neurips-week/03_preloc-unitmatch/configs/al036_run_config.json
SCRIPT=/scratch/ap7151/neurips-week/03_preloc-unitmatch/code/run_unitmatch.py

echo "[um_al036] config=${CONFIG}"
echo "[um_al036] script=${SCRIPT}"
echo "[um_al036] starting at $(date)"

singularity exec \
    --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && \
        PYTHONUNBUFFERED=1 \
        HDF5_USE_FILE_LOCKING=FALSE \
        MPLCONFIGDIR=/scratch/ap7151/neurips-week/03_preloc-unitmatch/al036/_mpl_cache \
        python3 ${SCRIPT} --config ${CONFIG} ${FORCE:+--force}"

echo "[um_al036] done at $(date)"
