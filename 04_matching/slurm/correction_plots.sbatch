#!/bin/bash
# Generate the two correction-visualization plots for one recording:
#   raster_pre_rigid_affine.png
#   anchor_tracks_pre_rigid_affine.png
# Pass H5 + STEM via --export.

#SBATCH --account=torch_pr_62_tandon_priority
#SBATCH --partition=cpu_short
#SBATCH --job-name=corr_plots
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/corr_plots_%x_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/corr_plots_%x_%j.err

set -euo pipefail
mkdir -p /scratch/ap7151/neurips-week/slurm_logs

if [ -z "${H5:-}" ] || [ -z "${STEM:-}" ]; then
    echo "ERROR: H5 and STEM must both be set." >&2
    exit 2
fi
HIGHLIGHT="${HIGHLIGHT:-0,580,1500}"

CODE=/scratch/ap7151/neurips-week/04_matching
TX_DIR=$CODE/results/transforms_icp/$STEM
WITHIN_CSV=$CODE/results/within/$STEM/icp_anchor_metrics.csv
MAT_JSON=$TX_DIR/pairwise_transform_matrices.json
FIG_DIR=$TX_DIR/figures
mkdir -p $FIG_DIR

echo "[corr_plots] H5=${H5}  STEM=${STEM}  starting at $(date)"

singularity exec \
    --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && \
        PYTHONUNBUFFERED=1 \
        HDF5_USE_FILE_LOCKING=FALSE && \
        python3 ${CODE}/plot_corrected_raster.py \
            --h5 '${H5}' \
            --matrices-json '${MAT_JSON}' \
            --out '${FIG_DIR}/raster_pre_rigid_affine.png' \
            --highlight ${HIGHLIGHT} && \
        python3 ${CODE}/plot_anchor_tracks_icp.py \
            --h5 '${H5}' \
            --anchor-csv '${WITHIN_CSV}' \
            --matrices-json '${MAT_JSON}' \
            --out '${FIG_DIR}/anchor_tracks_pre_rigid_affine.png'"

echo "[corr_plots] done at $(date)"
