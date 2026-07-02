#!/bin/bash
# Build a dredge manifest (session,method,shank lines) for AL032 (12 sessions
# × 4 shanks) and extra-motion (6 sessions × 1 shank) across 3 methods, then
# submit the array job.
#
# Prereqs: relocalize_clean.py + relocalize_com.py + relocalize_avi.py have
# all run for every session in the manifest. Pass --dependency=afterok:<jid>
# via the AFTEROK env var to chain after Stage A.
#
# Usage:
#   ./submit_dredge.sh                            # both cohorts
#   ./submit_dredge.sh extra_motion               # extra-motion only
#   ./submit_dredge.sh al032                      # AL032 only
#   AFTEROK=12345:12346 ./submit_dredge.sh extra_motion
#   OVERWRITE=1 ./submit_dredge.sh extra_motion

set -euo pipefail

SLURM_DIR=/scratch/ap7151/neurips-week/01_localization/slurm
COHORT="${1:-all}"
MANIFEST=/scratch/ap7151/neurips-week/drift-correction-benchmarks/dredge_manifest_${COHORT}.csv
mkdir -p "$(dirname "${MANIFEST}")"

SESSIONS_AL032_4SHANK=(
    AL032_2019-11-21 AL032_2019-11-22 AL032_2019-12-03 AL032_2019-12-13
    AL032_2020-01-07 AL032_2020-01-16 AL032_2020-02-04 AL032_2020-02-19
    AL032_2020-03-06 AL032_2020-03-19 AL032_2020-03-31 AL032_2020-06-03
)
SESSIONS_EXTRA_MOTION_1SHANK=(
    dataset1_p1 dataset1_p2
    dataset2_p1 dataset2_p2
    dataset3_p1 dataset3_p2
)
METHODS=(monopolar_tpca com avi)

# Wipe & rewrite manifest deterministically based on cohort.
: > "${MANIFEST}"
case "${COHORT}" in
    al032|all)
        for s in "${SESSIONS_AL032_4SHANK[@]}"; do
            for m in "${METHODS[@]}"; do
                for k in 0 1 2 3; do
                    echo "${s},${m},${k}" >> "${MANIFEST}"
                done
            done
        done
        ;;
esac
case "${COHORT}" in
    extra_motion|all)
        for s in "${SESSIONS_EXTRA_MOTION_1SHANK[@]}"; do
            for m in "${METHODS[@]}"; do
                echo "${s},${m},0" >> "${MANIFEST}"
            done
        done
        ;;
esac
case "${COHORT}" in
    al032|extra_motion|all) ;;
    *) echo "unknown cohort: ${COHORT} (expected al032|extra_motion|all)" >&2; exit 2 ;;
esac

N=$(wc -l < "${MANIFEST}")
echo "[dredge] manifest: ${MANIFEST}  (${N} tasks)"

DEP_FLAG=""
if [ -n "${AFTEROK:-}" ]; then
    DEP_FLAG="--dependency=afterok:${AFTEROK}"
fi

EXPORT_VARS="MANIFEST=${MANIFEST}"
if [ "${OVERWRITE:-0}" = "1" ]; then
    EXPORT_VARS="${EXPORT_VARS},OVERWRITE=1"
fi

# Cap concurrent tasks at 24 to keep filesystem load reasonable.
JID=$(sbatch --parsable \
    --array=1-${N}%24 \
    ${DEP_FLAG} \
    --export="${EXPORT_VARS}" \
    "${SLURM_DIR}/run_dredge.sbatch")

echo "[dredge] submitted array job ${JID} (1-${N}%24)"
