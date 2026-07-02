#!/bin/bash
# Submit the full 3-stage H5 pipeline for the 16 AL036 sessions.
#   Stage 1: build_session_h5  (run_session.sbatch)
#   Stage 2: smoke_test_tpca   (smoke_test_tpca.sbatch)   afterok stage 1
#   Stage 3: relocalize_clean  (relocalize_clean.sbatch)  afterok stage 2
#   Notifier: notify_al036_done.sbatch  afterok all stage-3 jobs
#
# Optional env:
#   UM_AFTEROK=<jobid>  — make every stage-1 job depend afterok on this
#                          (use the UnitMatch AL036 job id while it's still running)
#
# Usage:
#   ./submit_al036_pipeline.sh
#   UM_AFTEROK=7671757 ./submit_al036_pipeline.sh

set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)

SESSIONS=(
    AL036_2020-02-14 AL036_2020-02-19 AL036_2020-02-20 AL036_2020-02-24
    AL036_2020-02-25 AL036_2020-02-27 AL036_2020-03-05 AL036_2020-03-11
    AL036_2020-03-19 AL036_2020-03-31 AL036_2020-04-15 AL036_2020-05-15
    AL036_2020-06-03 AL036_2020-07-01 AL036_2020-08-04 AL036_2020-08-05
)

UM_DEP_ARG=""
if [ -n "${UM_AFTEROK:-}" ]; then
    UM_DEP_ARG="--dependency=afterok:${UM_AFTEROK}"
    echo "[al036] all stage-1 jobs will wait afterok:${UM_AFTEROK}"
fi

JIDS3=()
for s in "${SESSIONS[@]}"; do
    j1=$(sbatch --parsable ${UM_DEP_ARG} \
                --export=SESSION=${s} \
                --job-name="loc_${s}" \
                "${HERE}/run_session.sbatch")
    j2=$(sbatch --parsable --dependency=afterok:${j1} \
                --export=SESSION=${s},OVERWRITE=1 \
                --job-name="tpca_${s}" \
                "${HERE}/smoke_test_tpca.sbatch")
    j3=$(sbatch --parsable --dependency=afterok:${j2} \
                --export=SESSION=${s} \
                --job-name="reloc_${s}" \
                "${HERE}/relocalize_clean.sbatch")
    echo "[al036] ${s}  build=${j1}  tpca=${j2}  reloc=${j3}"
    JIDS3+=("${j3}")
done

DEP_LIST=$(IFS=:; echo "${JIDS3[*]}")
NOTIFY=$(sbatch --parsable --dependency=afterok:${DEP_LIST} \
                --export=DEP_JOBS=${DEP_LIST} \
                "${HERE}/notify_al036_done.sbatch")
echo "[al036] notifier  →  ${NOTIFY}  (afterok:${DEP_LIST})"

echo
squeue -u $USER -o "%.10i %.30j %.8T %R" --noheader | grep -E '_AL036|al036|um_al036' | head -40
