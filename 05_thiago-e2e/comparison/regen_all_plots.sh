#!/bin/bash
# Regenerate every "all-method" comparison plot for one stem in one shot.
#
# To add a new method to every plot at once: add its run-name to the RUNS
# array below. (You also need its predictions__<stem>.npy cache to exist;
# build that with cache_predictions.sbatch if missing.)
#
# Outputs land in comparison/results/<STEM>/:
#     localization_density_grid_all.png   2D density grid, one row per method
#     benchmark_metrics.{csv,json}        all numbers, machine-readable
#     benchmark_methods_compare.png       2-panel bar chart
#     benchmark_corr_matrices.png         T×T Pearson matrices side by side
#     benchmark_pearson_curves_ref0.png   per-frame r vs frame 0
#     benchmark_pearson_curves_refmean.png  per-frame r vs each method's mean
#     xy_entropy_all.{csv,png}            (x, y) Shannon-entropy bar chart
#
# All scripts run inline (singularity, no sbatch) and are CPU-only when the
# e2e prediction caches exist; missing caches trigger GPU inference inside
# model_corrected_y, which fails on the login node — submit via the matching
# slurm/*.sbatch in that case.
#
# Usage:
#     ./regen_all_plots.sh                  # uses STEM=dataset1_p1
#     STEM=dataset1_p2 ./regen_all_plots.sh

set -euo pipefail

# ----- configurable inputs --------------------------------------------------
STEM="${STEM:-dataset1_p1}"
H5_PATH="${H5_PATH:-/scratch/ap7151/neurips-week/01_localization/h5/${STEM}.h5}"
ICP_SUBDIR="${ICP_SUBDIR:-${STEM}}"
ICP_FAMILIES="${ICP_FAMILIES:-rigid affine}"

# Add new e2e run-names here — they will appear automatically in every plot.
# Order is preserved in plot legends.
RUNS=(
    e2e_a0_head_plus_last_${STEM}
    exp01_a0_head_plus_last_${STEM}
    exp03a_head_plus_last_${STEM}
    exp03b_full_baseline_head_plus_last_${STEM}
    exp03b_full_sw3d_pure_head_plus_last_${STEM}
    exp03b_full_sw3d_dual_head_plus_last_${STEM}
)

# ----- end of configurable inputs -------------------------------------------
ROOT=/scratch/ap7151/neurips-week/05_thiago-e2e
OVERLAY=/scratch/ap7151/envs/pytorch.ext3:ro
SIF=/share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif

if [ ! -f "${H5_PATH}" ]; then
    echo "[regen] H5_PATH not found: ${H5_PATH}" >&2; exit 1
fi

# Filter to runs whose best_model.pt actually exists (silently drops missing).
KEPT=()
DROPPED=()
for r in "${RUNS[@]}"; do
    if [ -f "${ROOT}/runs/${r}/best_model.pt" ]; then
        KEPT+=("$r")
    else
        DROPPED+=("$r")
    fi
done
if [ ${#DROPPED[@]} -gt 0 ]; then
    echo "[regen] dropping missing runs:"; printf '          %s\n' "${DROPPED[@]}"
fi
if [ ${#KEPT[@]} -eq 0 ]; then
    echo "[regen] no runs to plot — populate the RUNS array" >&2; exit 1
fi

E2E_APPEND=""
for r in "${KEPT[@]}"; do E2E_APPEND+=" --e2e-run $r"; done
RUNS_SPACE_SEP="${KEPT[*]}"

echo "[regen] STEM=${STEM}  ICP=${ICP_FAMILIES} (subdir=${ICP_SUBDIR})"
echo "[regen] runs (${#KEPT[@]}):"; printf '          %s\n' "${KEPT[@]}"

run_in_singularity() {
    singularity exec --overlay "${OVERLAY}" "${SIF}" \
        /bin/bash -c "source /ext3/env.sh && \
            PYTHONUNBUFFERED=1 \
            HDF5_USE_FILE_LOCKING=FALSE \
            H5_PATH='${H5_PATH}' \
            cd ${ROOT} && $1"
}

echo
echo "[regen] === benchmark_icp.py (Pearson curves + corr matrices + bar) ==="
run_in_singularity "python3 comparison/benchmark_icp.py \
    --icp-anchor0-subdir '${ICP_SUBDIR}' \
    --no-dredge-wrap \
    ${E2E_APPEND}"

echo
echo "[regen] === plot_localization_density.py (2D density grid) ==="
run_in_singularity "python3 comparison/plot_localization_density.py \
    --icp-anchor0-subdir '${ICP_SUBDIR}' \
    --icp-families ${ICP_FAMILIES} \
    --no-dredge-wrap \
    --out-name localization_density_grid_all \
    ${E2E_APPEND}"

echo
echo "[regen] === compute_xy_entropy.py (xy entropy bar chart) ==="
run_in_singularity "python3 comparison/compute_xy_entropy.py \
    --icp-anchor0-subdir '${ICP_SUBDIR}' \
    --icp-families ${ICP_FAMILIES} \
    --no-dredge-wrap \
    --out-name xy_entropy_all \
    --e2e-runs ${RUNS_SPACE_SEP}"

echo
echo "[regen] DONE.  outputs in ${ROOT}/comparison/results/${STEM}/"
