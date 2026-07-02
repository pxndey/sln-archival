#!/bin/bash
# Resubmit AL036 jobs on torch_pr_60_tandon_priority. Skips SSL for chains
# whose sln_best.pt already exists; submits ssl+inf+plot+cmp for the rest.
set -euo pipefail

SESSIONS=(
    AL036_2020-02-14 AL036_2020-02-20 AL036_2020-02-24 AL036_2020-02-25
    AL036_2020-02-27 AL036_2020-03-05 AL036_2020-03-11 AL036_2020-03-19
    AL036_2020-03-31 AL036_2020-04-15 AL036_2020-05-15 AL036_2020-06-03
    AL036_2020-07-01 AL036_2020-08-04 AL036_2020-08-05
)
SHANKS=(0 1 2 3)
H5_DIR=/scratch/ap7151/neurips-week/01_localization/h5
ROOT=/scratch/ap7151/neurips-week/05_proposed_al036
SB=$ROOT/code/sbatch
MAX_TIME_S=${MAX_TIME_S:-600}

mkdir -p /scratch/ap7151/neurips-week/slurm_logs

LEAVES=()
n_skip=0; n_full=0
for sess in "${SESSIONS[@]}"; do
    H5=${H5_DIR}/${sess}.h5
    [[ -f "$H5" ]] || { echo "MISSING $H5"; continue; }
    for s in "${SHANKS[@]}"; do
        stem=${sess}_s${s}
        ssl_ckpt=$ROOT/runs/sln_dredge_${stem}/sln_best.pt
        common="--export=ALL,H5_STEM=${sess},SHANK=${s},H5_PATH=${H5},MAX_TIME_S=${MAX_TIME_S},RUN_NAME=sln_dredge_${stem}"

        if [[ -s "$ssl_ckpt" ]]; then
            inf=$(sbatch --parsable --job-name=inf_${stem} $common $SB/cache_inference.sbatch)
            n_skip=$((n_skip+1))
            tag="(ssl skipped)"
        else
            ssl=$(sbatch --parsable --job-name=ssl_${stem} $common $SB/train_full.sbatch)
            inf=$(sbatch --parsable --dependency=afterok:${ssl} --job-name=inf_${stem} $common $SB/cache_inference.sbatch)
            n_full=$((n_full+1))
            tag="ssl=${ssl}"
        fi

        plot=$(sbatch --parsable --dependency=afterok:${inf} --job-name=plot_${stem} $common $SB/plot.sbatch)
        cmp=$(sbatch  --parsable --dependency=afterok:${inf} --job-name=cmp_${stem}  $common $SB/compare.sbatch)
        LEAVES+=("$plot" "$cmp")
        echo "${stem}: ${tag}  inf=${inf}  plot=${plot}  cmp=${cmp}"
    done
done

DEP=$(IFS=:; echo "${LEAVES[*]}")
done_jid=$(sbatch --parsable --dependency=afterany:${DEP} --job-name=DONE_AL036 $SB/done.sbatch)

echo
echo "skipped SSL: ${n_skip}; full chains: ${n_full}; DONE_AL036=${done_jid}"
