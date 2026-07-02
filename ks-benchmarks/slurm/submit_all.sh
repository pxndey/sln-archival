#!/bin/bash
# Submit the full ks-benchmarks pipeline for the 6 Steinmetz extra-motion
# sessions (or a subset via the SESSIONS env var).
#
# Per session:
#   1. prep_external_loc      (CPU,  ~minutes)
#   2. prep_external_drift    (CPU,  ~minutes — afterok #1 not required, can run in parallel)
#   3. run_ks_01_stock        (GPU,  no deps)
#   4. run_ks_02_ext_loc      (GPU,  afterok #1)
#   5. run_ks_03_ext_drift    (GPU,  afterok #2)
#   6. run_ks_04_full_external (GPU, afterok #1 and #2)
#   7. bombcell_NN            (CPU,  afterok corresponding KS job)
# After all bombcells across all sessions finish:
#   8. plot_depth_vs_time     (CPU)
#
# Usage:
#   ./submit_all.sh                              # all 6 sessions
#   SESSIONS="dataset1_p1" ./submit_all.sh       # one (smoke)
#   OVERWRITE=1 ./submit_all.sh                  # wipe & re-run

set -euo pipefail

SESSIONS=${SESSIONS:-"dataset1_p1 dataset1_p2 dataset2_p1 dataset2_p2 dataset3_p1 dataset3_p2"}
SLURM_DIR=/scratch/ap7151/neurips-week/ks-benchmarks/slurm
CONFIGS=("01_stock" "02_ext_loc" "03_ext_drift" "04_full_external")

# Common --export string. ${OVERWRITE:+OVERWRITE=${OVERWRITE}} only sets it
# when the env var is non-empty.
export_var() {
    local s="SESSION=$1"
    if [ -n "${OVERWRITE:-}" ]; then
        s="${s},OVERWRITE=${OVERWRITE}"
    fi
    echo "${s}"
}

ALL_BC_JIDS=()

for s in ${SESSIONS}; do
    echo "===== ${s} ====="

    LOC=$(sbatch --parsable \
                 --export="$(export_var "${s}")" \
                 --job-name="prep_loc_${s}" \
                 "${SLURM_DIR}/prep_external_loc.sbatch")
    DRIFT=$(sbatch --parsable \
                   --export="$(export_var "${s}")" \
                   --job-name="prep_drift_${s}" \
                   "${SLURM_DIR}/prep_external_drift.sbatch")
    echo "  prep_loc=${LOC}  prep_drift=${DRIFT}"

    declare -A KS_JID
    # Config 1 — stock, no deps
    KS_JID["01_stock"]=$(sbatch --parsable \
        --export="$(export_var "${s}")" \
        --job-name="ks_01_${s}" \
        "${SLURM_DIR}/run_ks_01_stock.sbatch")
    # Config 2 — needs ext_loc
    KS_JID["02_ext_loc"]=$(sbatch --parsable \
        --dependency=afterok:${LOC} \
        --export="$(export_var "${s}")" \
        --job-name="ks_02_${s}" \
        "${SLURM_DIR}/run_ks_02_ext_loc.sbatch")
    # Config 3 — needs ext_drift
    KS_JID["03_ext_drift"]=$(sbatch --parsable \
        --dependency=afterok:${DRIFT} \
        --export="$(export_var "${s}")" \
        --job-name="ks_03_${s}" \
        "${SLURM_DIR}/run_ks_03_ext_drift.sbatch")
    # Config 4 — needs both
    KS_JID["04_full_external"]=$(sbatch --parsable \
        --dependency=afterok:${LOC}:${DRIFT} \
        --export="$(export_var "${s}")" \
        --job-name="ks_04_${s}" \
        "${SLURM_DIR}/run_ks_04_full_external.sbatch")

    for cfg in "${CONFIGS[@]}"; do
        # Bombcell needs SESSION + CONFIG_NAME
        BC_EXPORT="SESSION=${s},CONFIG_NAME=${cfg}"
        if [ -n "${OVERWRITE:-}" ]; then
            BC_EXPORT="${BC_EXPORT},OVERWRITE=${OVERWRITE}"
        fi
        BC=$(sbatch --parsable \
            --dependency=afterok:${KS_JID[${cfg}]} \
            --export="${BC_EXPORT}" \
            --job-name="bc_${cfg}_${s}" \
            "${SLURM_DIR}/run_bombcell.sbatch")
        ALL_BC_JIDS+=("${BC}")
        echo "  ks_${cfg}=${KS_JID[${cfg}]}  bc_${cfg}=${BC}"
    done
done

DEP=$(IFS=:; echo "${ALL_BC_JIDS[*]}")
PLOT=$(sbatch --parsable \
       --dependency=afterok:${DEP} \
       --job-name="ksbench_plot" \
       "${SLURM_DIR}/plot_depth_vs_time.sbatch")
echo "===== plot_depth_vs_time=${PLOT}  (afterok:${#ALL_BC_JIDS[@]} bombcell jobs) ====="
