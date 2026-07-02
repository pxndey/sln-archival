#!/bin/bash
# Submit the 3-stage chain (build_detect → tpca → reloc) per session for the
# 6 extra-motion sessions, plus a final notifier afterok on all 6 reloc.
# Each stage parallel-per-session; per-session stages chained via afterok.

set -euo pipefail

SESSIONS=(
    dataset1_p1 dataset1_p2
    dataset2_p1 dataset2_p2
    dataset3_p1 dataset3_p2
)

SLURM_DIR=/scratch/ap7151/neurips-week/01_localization/slurm

RELOC_JIDS=()
for s in "${SESSIONS[@]}"; do
    BUILD=$(sbatch --parsable --export=SESSION=${s} \
                   --job-name="loc_${s}" \
                   "${SLURM_DIR}/run_session_detect.sbatch")
    TPCA=$(sbatch --parsable --dependency=afterok:${BUILD} \
                  --export=SESSION=${s},OVERWRITE=1 \
                  --job-name="tpca_${s}" \
                  "${SLURM_DIR}/smoke_test_tpca.sbatch")
    RELOC=$(sbatch --parsable --dependency=afterok:${TPCA} \
                   --export=SESSION=${s} \
                   --job-name="reloc_${s}" \
                   "${SLURM_DIR}/relocalize_clean.sbatch")
    RELOC_JIDS+=("${RELOC}")
    echo "[xm] ${s}  build=${BUILD}  tpca=${TPCA}  reloc=${RELOC}"
done

DEP=$(IFS=:; echo "${RELOC_JIDS[*]}")
NOTIFY=$(sbatch --parsable \
    --dependency=afterok:${DEP} \
    --export=DEP_JOBS=${DEP} \
    --job-name=xm_done \
    "${SLURM_DIR}/notify_tpca_done.sbatch")
echo "[xm] notifier  →  ${NOTIFY}  (afterok:${DEP})"
