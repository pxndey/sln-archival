#!/bin/bash
#SBATCH --job-name=recon_npair
#SBATCH --account=torch_pr_62_tandon_priority
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/recon_npair_%x_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/recon_npair_%x_%j.err
#SBATCH --time=00:45:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=ap7151@nyu.edu

set -euo pipefail
mkdir -p /scratch/ap7151/neurips-week/slurm_logs

MAX_PAIR_DIST="${MAX_PAIR_DIST:-50}"
MIN_SPIKES="${MIN_SPIKES:-3}"
ANCHOR_BIN="${ANCHOR_BIN:-0}"
BINS="${BINS:-}"
H5_PATH="${H5_PATH:-/scratch/ap7151/neurips-week/01_localization/h5/dataset1_p1.h5}"

EXTRA="--max-pair-dist ${MAX_PAIR_DIST} --min-spikes-per-cluster ${MIN_SPIKES} --anchor-bin ${ANCHOR_BIN}"
[ -n "$BINS" ] && EXTRA="$EXTRA --bins $BINS"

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
        python3 comparison/recon_npair.py ${EXTRA}"

echo "done date=$(date)"
