#!/bin/bash
# Submit one sbatch per session.
#
# Usage
# -----
#   ./submit_all.sh                 # all 12 sessions
#   ./submit_all.sh AL032_2020-06-03 AL032_2019-11-21  # specific sessions
#   OVERWRITE=1 ./submit_all.sh AL032_2020-06-03       # force re-build
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SBATCH_FILE="${SCRIPT_DIR}/run_session.sbatch"

ALL_SESSIONS=(
    AL032_2019-11-21 AL032_2019-11-22 AL032_2019-12-03 AL032_2019-12-13
    AL032_2020-01-07 AL032_2020-01-16 AL032_2020-02-04 AL032_2020-02-19
    AL032_2020-03-06 AL032_2020-03-19 AL032_2020-03-31 AL032_2020-06-03
)

if [ "$#" -ge 1 ]; then
    SESSIONS=("$@")
else
    SESSIONS=("${ALL_SESSIONS[@]}")
fi

PREV_JOB="${DEPEND_HEAD:-}"   # optional: chain head depends on an external job
for s in "${SESSIONS[@]}"; do
    EXPORT="SESSION=${s}"
    if [ "${OVERWRITE:-0}" = "1" ]; then
        EXPORT="${EXPORT},OVERWRITE=1"
    fi

    DEP_ARG=""
    if [ -n "${PREV_JOB}" ]; then
        DEP_ARG="--dependency=afterok:${PREV_JOB}"
    fi

    JOBID=$(sbatch --parsable ${DEP_ARG} \
                   --export="${EXPORT}" \
                   --job-name="loc_${s}" \
                   "${SBATCH_FILE}")
    if [ -z "${PREV_JOB}" ]; then
        echo "[submit_all] ${s}  →  job ${JOBID}"
    else
        echo "[submit_all] ${s}  →  job ${JOBID}  (afterok:${PREV_JOB})"
    fi
    PREV_JOB="${JOBID}"
done
