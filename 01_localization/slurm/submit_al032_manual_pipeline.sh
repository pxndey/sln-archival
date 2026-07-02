#!/bin/bash
# Submit the 3-stage chain (build_detect → tpca → reloc) per session for the
# 12 manual_AL032 sessions, plus a final notifier afterok on all 12 reloc.
#
# Each stage parallel-per-session; per-session stages chained via afterok.
# All jobs run on torch_pr_62_tandon_priority / partition=cs, overriding the
# sbatch-script defaults of the shared TPCA + reloc scripts.
#
# Outputs: 01_localization/h5/manual_AL032_<date>.h5 (12 files), each with
# raw waveforms + xyz_global (Stage 1), waveforms_tpca (Stage 2), and
# xyz_global_tpca / alpha_tpca / xyz_local_tpca (Stage 3).

set -euo pipefail

SESSIONS=(
    manual_AL032_2019-11-21 manual_AL032_2019-11-22
    manual_AL032_2019-12-03 manual_AL032_2019-12-13
    manual_AL032_2020-01-07 manual_AL032_2020-01-16
    manual_AL032_2020-02-04 manual_AL032_2020-02-19
    manual_AL032_2020-03-06 manual_AL032_2020-03-19
    manual_AL032_2020-03-31 manual_AL032_2020-06-03
)

SLURM_DIR=/scratch/ap7151/neurips-week/01_localization/slurm
ACCOUNT=torch_pr_62_general
PARTITION=cs

# Per-stage walltime caps for this cohort. Shared sbatch scripts default to
# 10h/8h/12h; we halve them here without editing those scripts so other
# cohorts keep their original budgets.
T_BUILD=05:00:00   # build sbatch already halved internally; --time here is just belt-and-suspenders
T_TPCA=04:00:00
T_RELOC=06:00:00

RELOC_JIDS=()
for s in "${SESSIONS[@]}"; do
    BUILD=$(sbatch --parsable \
                   --account=${ACCOUNT} --partition=${PARTITION} \
                   --time=${T_BUILD} \
                   --export=SESSION=${s} \
                   --job-name="m_${s}_build" \
                   "${SLURM_DIR}/run_session_manual_al032.sbatch")
    TPCA=$(sbatch --parsable --dependency=afterok:${BUILD} \
                  --account=${ACCOUNT} --partition=${PARTITION} \
                  --time=${T_TPCA} \
                  --export=SESSION=${s},OVERWRITE=1 \
                  --job-name="m_${s}_tpca" \
                  "${SLURM_DIR}/smoke_test_tpca.sbatch")
    RELOC=$(sbatch --parsable --dependency=afterok:${TPCA} \
                   --account=${ACCOUNT} --partition=${PARTITION} \
                   --time=${T_RELOC} \
                   --export=SESSION=${s} \
                   --job-name="m_${s}_reloc" \
                   "${SLURM_DIR}/relocalize_clean.sbatch")
    RELOC_JIDS+=("${RELOC}")
    echo "[manual_AL032] ${s}  build=${BUILD}  tpca=${TPCA}  reloc=${RELOC}"
done

DEP=$(IFS=:; echo "${RELOC_JIDS[*]}")
NOTIFY=$(sbatch --parsable \
    --account=${ACCOUNT} --partition=${PARTITION} \
    --dependency=afterok:${DEP} \
    --export=DEP_JOBS=${DEP} \
    --job-name=manual_AL032_done \
    "${SLURM_DIR}/notify_when_done.sbatch")
echo "[manual_AL032] notifier  →  ${NOTIFY}  (afterok:${DEP})"
