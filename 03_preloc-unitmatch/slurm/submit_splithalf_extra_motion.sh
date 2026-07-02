#!/bin/bash
# Submit per-session split-half UnitMatch chains for completed Steinmetz
# extra-motion sessions. Per session: K1 build → K2 UnitMatch (afterok).
# All 4-5 chains run in parallel on cpu_short.
#
# Usage:
#   ./submit_splithalf_extra_motion.sh                    # dataset1_p2 ds2_p2 ds3_p1 ds3_p2 (skip ds1_p1, already done)
#   SESSIONS="dataset2_p1" ./submit_splithalf_extra_motion.sh    # one (e.g. after retry)

set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)

SESSIONS=${SESSIONS:-"dataset1_p2 dataset2_p2 dataset3_p1 dataset3_p2"}

for s in ${SESSIONS}; do
    SH_ROOT="/scratch/ap7151/neurips-week/03_preloc-unitmatch/${s}_splithalf"
    if [ -f "${SH_ROOT}/MatchTable.csv" ]; then
        echo "[splithalf] ${s}  already has MatchTable.csv — skip (rm -rf ${SH_ROOT} to redo)"
        continue
    fi
    BUILD=$(sbatch --parsable --export=SESSION=${s} \
                   --job-name="build_split_${s}" \
                   "${HERE}/build_split_half.sbatch")
    UM=$(sbatch --parsable --dependency=afterok:${BUILD} \
                --export=SESSION=${s} \
                --job-name="um_split_${s}" \
                "${HERE}/run_unitmatch_splithalf.sbatch")
    echo "[splithalf] ${s}  build=${BUILD}  um=${UM}  (UM afterok:${BUILD})"
done
