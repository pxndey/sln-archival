#!/bin/bash
# Re-queue the broken pieces from the first submit_all.sh round:
#   - all 6 ks_01 (failed: DARTsort multiprocessing bug, fixed via DART_MAX_JOBS=1)
#   - all 6 ks_03 (same bug)
#   - ks_02_dataset1_p1 (cascade-cancelled when prep_loc errored on pre-existing .npz)
# Each KS sort chains into a fresh bombcell job. After all bombcells finish,
# we queue a final plot job.

set -euo pipefail

SLURM_DIR=/scratch/ap7151/neurips-week/ks-benchmarks/slurm
SESSIONS="dataset1_p1 dataset1_p2 dataset2_p1 dataset2_p2 dataset3_p1 dataset3_p2"

ALL_BC=()

for s in ${SESSIONS}; do
    echo "===== ${s} ====="

    # Config 1 — stock. OVERWRITE=1 wipes the partial outputs from the failed run.
    KS01=$(sbatch --parsable \
        --export="SESSION=${s},OVERWRITE=1" \
        --job-name="ks_01_${s}" \
        "${SLURM_DIR}/run_ks_01_stock.sbatch")
    BC01=$(sbatch --parsable \
        --dependency=afterok:${KS01} \
        --export="SESSION=${s},CONFIG_NAME=01_stock,OVERWRITE=1" \
        --job-name="bc_01_stock_${s}" \
        "${SLURM_DIR}/run_bombcell.sbatch")
    ALL_BC+=("${BC01}")

    # Config 3 — external drift. prep_drift dirs from round 1 are still on disk.
    KS03=$(sbatch --parsable \
        --export="SESSION=${s},OVERWRITE=1" \
        --job-name="ks_03_${s}" \
        "${SLURM_DIR}/run_ks_03_ext_drift.sbatch")
    BC03=$(sbatch --parsable \
        --dependency=afterok:${KS03} \
        --export="SESSION=${s},CONFIG_NAME=03_ext_drift,OVERWRITE=1" \
        --job-name="bc_03_ext_drift_${s}" \
        "${SLURM_DIR}/run_bombcell.sbatch")
    ALL_BC+=("${BC03}")

    echo "  ks_01=${KS01}  bc_01=${BC01}"
    echo "  ks_03=${KS03}  bc_03=${BC03}"

    # Config 2 — only re-queue the one missing session (dataset1_p1).
    if [ "${s}" = "dataset1_p1" ]; then
        KS02=$(sbatch --parsable \
            --export="SESSION=${s},OVERWRITE=1" \
            --job-name="ks_02_${s}" \
            "${SLURM_DIR}/run_ks_02_ext_loc.sbatch")
        BC02=$(sbatch --parsable \
            --dependency=afterok:${KS02} \
            --export="SESSION=${s},CONFIG_NAME=02_ext_loc,OVERWRITE=1" \
            --job-name="bc_02_ext_loc_${s}" \
            "${SLURM_DIR}/run_bombcell.sbatch")
        ALL_BC+=("${BC02}")
        echo "  ks_02=${KS02}  bc_02=${BC02}  (dataset1_p1 catch-up)"
    fi
done

# Plot afterok all NEW bombcells + the 5 already-pending bc_02 jobs from round 1.
ROUND1_BC02=(8011472 8011501 8011532 8011552 8011581)
ALL_FOR_PLOT=("${ALL_BC[@]}" "${ROUND1_BC02[@]}")
DEP=$(IFS=:; echo "${ALL_FOR_PLOT[*]}")

PLOT=$(sbatch --parsable \
       --dependency=afterok:${DEP} \
       --job-name=ksbench_plot \
       "${SLURM_DIR}/plot_depth_vs_time.sbatch")
echo "===== ksbench_plot=${PLOT}  (afterok ${#ALL_FOR_PLOT[@]} bombcells) ====="
