#!/bin/bash
# Submit relocalize_com + relocalize_avi per session for the AL032 (12) and
# extra-motion (6) cohorts. CoM and AVI write disjoint H5 datasets but share
# the same .h5 file, so we chain AVI afterok:CoM per session to avoid
# concurrent writers (HDF5 file locking is disabled, but we still don't want
# two writers racing on the same file).
#
# Prereqs: relocalize_clean.py must have been run for each session first
# (its TPCA basis pickle is reused by both CoM and AVI).
#
# Usage:
#   ./submit_com_avi.sh                # both cohorts
#   ./submit_com_avi.sh al032          # AL032 only
#   ./submit_com_avi.sh extra_motion   # extra-motion only

set -euo pipefail

SLURM_DIR=/scratch/ap7151/neurips-week/01_localization/slurm

SESSIONS_AL032=(
    AL032_2019-11-21 AL032_2019-11-22 AL032_2019-12-03 AL032_2019-12-13
    AL032_2020-01-07 AL032_2020-01-16 AL032_2020-02-04 AL032_2020-02-19
    AL032_2020-03-06 AL032_2020-03-19 AL032_2020-03-31 AL032_2020-06-03
)
SESSIONS_EXTRA_MOTION=(
    dataset1_p1 dataset1_p2
    dataset2_p1 dataset2_p2
    dataset3_p1 dataset3_p2
)

COHORT="${1:-all}"
SESSIONS=()
case "${COHORT}" in
    al032)        SESSIONS=("${SESSIONS_AL032[@]}") ;;
    extra_motion) SESSIONS=("${SESSIONS_EXTRA_MOTION[@]}") ;;
    all|"")       SESSIONS=("${SESSIONS_AL032[@]}" "${SESSIONS_EXTRA_MOTION[@]}") ;;
    *) echo "unknown cohort: ${COHORT} (expected al032|extra_motion|all)" >&2; exit 2 ;;
esac

JIDS=()
for s in "${SESSIONS[@]}"; do
    COM=$(sbatch --parsable \
        --export=SESSION=${s} \
        --job-name="com_${s}" \
        "${SLURM_DIR}/relocalize_com.sbatch")
    AVI=$(sbatch --parsable \
        --dependency=afterok:${COM} \
        --export=SESSION=${s} \
        --job-name="avi_${s}" \
        "${SLURM_DIR}/relocalize_avi.sbatch")
    JIDS+=("${AVI}")
    echo "[com_avi] ${s}  com=${COM}  avi=${AVI}"
done

DEP=$(IFS=:; echo "${JIDS[*]}")
echo "[com_avi] all-AVI dependency string for downstream chaining: afterok:${DEP}"
