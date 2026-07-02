#!/bin/bash
# Post-patch rerun: re-runs SSL, inference, plots, and compare for all 60
# (session, shank) chains. Localizer checkpoints (runs/raw2tpca_*) are
# preserved — they're DREDGE-independent — so no prep/loc rerun needed.
#
# Per chain dependency chain:
#   ssl -> inf -> plot   |
#               \-> cmp  -> (both feed DONE_AL036 afterany)
# All 60 chains submitted in parallel (no cross-chain dependency).
set -euo pipefail

SESSIONS=(
    AL036_2020-02-14 AL036_2020-02-20 AL036_2020-02-24 AL036_2020-02-25
    AL036_2020-02-27 AL036_2020-03-05 AL036_2020-03-11 AL036_2020-03-19
    AL036_2020-03-31 AL036_2020-04-15 AL036_2020-05-15 AL036_2020-06-03
    AL036_2020-07-01 AL036_2020-08-04 AL036_2020-08-05
)
SHANKS=(0 1 2 3)
H5_DIR=/scratch/ap7151/neurips-week/01_localization/h5
SB=/scratch/ap7151/neurips-week/05_proposed_al036/code/sbatch
MAX_TIME_S=${MAX_TIME_S:-600}

mkdir -p /scratch/ap7151/neurips-week/slurm_logs

LEAVES=()
for sess in "${SESSIONS[@]}"; do
    H5=${H5_DIR}/${sess}.h5
    [[ -f "$H5" ]] || { echo "MISSING $H5 — skipping"; continue; }
    for s in "${SHANKS[@]}"; do
        stem=${sess}_s${s}

        ssl=$(sbatch --parsable --job-name=ssl_${stem} \
              --export=ALL,H5_STEM=${sess},SHANK=${s},H5_PATH=${H5},MAX_TIME_S=${MAX_TIME_S},RUN_NAME=sln_dredge_${stem} \
              ${SB}/train_full.sbatch)

        inf=$(sbatch --parsable --dependency=afterok:${ssl} --job-name=inf_${stem} \
              --export=ALL,H5_STEM=${sess},SHANK=${s},H5_PATH=${H5},MAX_TIME_S=${MAX_TIME_S},RUN_NAME=sln_dredge_${stem} \
              ${SB}/cache_inference.sbatch)

        plot=$(sbatch --parsable --dependency=afterok:${inf} --job-name=plot_${stem} \
               --export=ALL,H5_STEM=${sess},SHANK=${s},H5_PATH=${H5},MAX_TIME_S=${MAX_TIME_S},RUN_NAME=sln_dredge_${stem} \
               ${SB}/plot.sbatch)

        cmp=$(sbatch --parsable --dependency=afterok:${inf} --job-name=cmp_${stem} \
              --export=ALL,H5_STEM=${sess},SHANK=${s},H5_PATH=${H5},MAX_TIME_S=${MAX_TIME_S},RUN_NAME=sln_dredge_${stem} \
              ${SB}/compare.sbatch)

        LEAVES+=("$plot" "$cmp")
        echo "${stem}: ssl=${ssl}  inf=${inf}  plot=${plot}  cmp=${cmp}"
    done
done

# DONE_AL036 fires after all leaves (plots + compares) — afterany so it runs
# even if some chains failed; verify_outputs.py reports the diff.
DEP=$(IFS=:; echo "${LEAVES[*]}")
done_jid=$(sbatch --parsable --dependency=afterany:${DEP} --job-name=DONE_AL036 ${SB}/done.sbatch)

echo
echo "submitted 60 chains × 4 stages = 240 jobs + DONE_AL036=${done_jid}"
