#!/bin/bash
#SBATCH --job-name=al036_prep
#SBATCH --account=torch_pr_60_general
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/al036_prep_%x_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/al036_prep_%x_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=anushkpandey@gmail.com

# Required env: H5_STEM (session, e.g. AL036_2020-02-14), SHANK (0..3)
# Optional: H5_PATH (defaults from H5_STEM), MAX_TIME_S (default 600)

set -euo pipefail
mkdir -p /scratch/ap7151/neurips-week/slurm_logs

H5_STEM=${H5_STEM:?H5_STEM required}
SHANK=${SHANK:?SHANK required}
H5_PATH=${H5_PATH:-/scratch/ap7151/neurips-week/01_localization/h5/${H5_STEM}.h5}
MAX_TIME_S=${MAX_TIME_S:-600}

cd /scratch/ap7151/neurips-week/05_proposed_al036/code

singularity exec \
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
        python3 compute_centroid_stats.py --write
        python3 build_splits.py
    "
