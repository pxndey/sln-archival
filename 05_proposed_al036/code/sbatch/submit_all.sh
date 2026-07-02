#!/bin/bash
# Fan-out: 15 sessions × 4 shanks = 60 chains.
# Per chain: prep -> afterok: train_localizer -> afterok: train_full (SSL).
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

for sess in "${SESSIONS[@]}"; do
    H5=${H5_DIR}/${sess}.h5
    if [[ ! -f "$H5" ]]; then
        echo "MISSING $H5 — skipping session ${sess}"
        continue
    fi
    for s in "${SHANKS[@]}"; do
        stem=${sess}_s${s}

        jp=$(sbatch --parsable --job-name=prep_${stem} \
             --export=ALL,H5_STEM=${sess},SHANK=${s},H5_PATH=${H5},MAX_TIME_S=${MAX_TIME_S} \
             ${SB}/prep.sbatch)

        jl=$(sbatch --parsable --dependency=afterok:${jp} --job-name=loc_${stem} \
             --export=ALL,H5_STEM=${sess},SHANK=${s},H5_PATH=${H5},MAX_TIME_S=${MAX_TIME_S},INPUT_FIELD=waveforms,RUN_NAME=raw2tpca_${stem},EPOCHS=50,BATCH=2048 \
             ${SB}/train_localizer.sbatch)

        js=$(sbatch --parsable --dependency=afterok:${jl} --job-name=ssl_${stem} \
             --export=ALL,H5_STEM=${sess},SHANK=${s},H5_PATH=${H5},MAX_TIME_S=${MAX_TIME_S},RUN_NAME=sln_dredge_${stem} \
             ${SB}/train_full.sbatch)

        echo "${stem}: prep=${jp}  loc=${jl}  ssl=${js}"
    done
done

echo
echo "submitted 60 chains (15 sessions × 4 shanks). Track with:"
echo "  squeue -u \$USER -o '%i %j %T %r %S' | head -50"
