#!/bin/bash
#SBATCH --job-name=al036_cmp
#SBATCH --account=torch_pr_60_general
#SBATCH --partition=cpu_short
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/al036_cmp_%x_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/al036_cmp_%x_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=anushkpandey@gmail.com

# Cache-only 3-method comparison: reads inference/<STEM>/, runs DREDGE on raw
# monopolar (CPU dredge_ap, ~1-2 min), writes per-method rasters/heatmaps/
# entropy + acceptance.json under figs/<run-name>/comparison/.
# Required env: H5_STEM, SHANK
# Optional:     RUN_NAME, MAX_TIME_S

set -euo pipefail
mkdir -p /scratch/ap7151/neurips-week/slurm_logs

H5_STEM=${H5_STEM:?H5_STEM required}
SHANK=${SHANK:?SHANK required}
H5_PATH=${H5_PATH:-/scratch/ap7151/neurips-week/01_localization/h5/${H5_STEM}.h5}
MAX_TIME_S=${MAX_TIME_S:-600}
RUN_NAME=${RUN_NAME:-sln_dredge_${H5_STEM}_s${SHANK}}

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
        python3 -u compare_from_cache.py --run-name '${RUN_NAME}'
    "
