#!/bin/bash
#SBATCH --job-name=enc_prep
#SBATCH --account=torch_pr_62_tandon_priority
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/enc_prep_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/enc_prep_%j.err
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=ap7151@nyu.edu

# Per-H5 setup: writes centroid_stats.json + splits/{train,val,test}.npy
# tied to whichever H5 cfg.H5_PATH (env H5_PATH) resolves to.
# Submit per recording:
#   sbatch --export=ALL,H5_PATH=/scratch/ap7151/neurips-week/01_localization/h5/dataset2_p1.h5 \
#          slurm/prep.sbatch

set -euo pipefail
mkdir -p /scratch/ap7151/neurips-week/slurm_logs
H5_PATH="${H5_PATH:-/scratch/ap7151/neurips-week/01_localization/h5/dataset1_p1.h5}"

CODE=/scratch/ap7151/neurips-week/05_thiago-e2e
echo "host=$(hostname)  date=$(date)  H5_PATH=$H5_PATH"

singularity exec \
    --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && \
        PYTHONUNBUFFERED=1 \
        HDF5_USE_FILE_LOCKING=FALSE \
        H5_PATH='${H5_PATH}' \
        cd ${CODE} && \
        python3 compute_centroid_stats.py --write && \
        python3 build_splits.py"
