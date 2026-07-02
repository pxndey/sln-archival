#!/bin/bash
# Submit the 2-stage chain (iblsorter → bombcell) per session for the 6
# Steinmetz extra-motion sessions, plus a final notifier afterok on all 6
# bombcell stages.
#
# Usage:
#   ./submit_extra_motion_ks_bombcell.sh                      # all 6 sessions
#   SESSIONS="dataset1_p1" ./submit_extra_motion_ks_bombcell.sh   # one (smoke)

set -euo pipefail

SESSIONS=${SESSIONS:-"dataset1_p1 dataset1_p2 dataset2_p1 dataset2_p2 dataset3_p1 dataset3_p2"}
SLURM_DIR=/scratch/ap7151/neurips-week/01_localization/slurm

BC_JIDS=()
for s in ${SESSIONS}; do
    SORT=$(sbatch --parsable --export=SESSION=${s} \
                  --job-name="iblsort_${s}" \
                  "${SLURM_DIR}/run_iblsorter.sbatch")
    BC=$(sbatch --parsable --dependency=afterok:${SORT} \
                --export=SESSION=${s} \
                --job-name="bc_${s}" \
                "${SLURM_DIR}/run_bombcell.sbatch")
    BC_JIDS+=("${BC}")
    echo "[ks_bc] ${s}  iblsort=${SORT}  bombcell=${BC}"
done

DEP=$(IFS=:; echo "${BC_JIDS[*]}")
NOTIFY=$(sbatch --parsable \
    --dependency=afterok:${DEP} \
    --export=DEP_JOBS=${DEP} \
    --job-name=ks_bc_done \
    "${SLURM_DIR}/notify_ks_bombcell_done.sbatch")
echo "[ks_bc] notifier  →  ${NOTIFY}  (afterok:${DEP})"
