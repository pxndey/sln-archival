#!/bin/bash
# Tiny sentinel: fires when all per-session bombcell stages finish.
# Mails on BEGIN (chain finished, this fired), END (summary done), and
# INVALID_DEPEND (one of the upstream sessions failed).

#SBATCH --account=torch_pr_62_tandon_priority
#SBATCH --partition=cpu_short
#SBATCH --job-name=ks_bombcell_done
#SBATCH --time=00:10:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/ks_bombcell_done_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/ks_bombcell_done_%j.err
#SBATCH --mail-type=BEGIN,END,INVALID_DEPEND
#SBATCH --mail-user=ap7151@nyu.edu

set -euo pipefail

echo "[notify_ks_bombcell_done] fired at $(date)  job ${SLURM_JOB_ID}"
echo "[notify_ks_bombcell_done] dependency was: ${DEP_JOBS:-<unset>}"
echo
echo "=== KS+bombcell outputs (Steinmetz) ==="
for ds in dataset1 dataset2 dataset3; do
    for p in p1 p2; do
        d=/scratch/ap7151/data/neurips-26-extra-motion/${ds}/ks_iblsorter_${p}
        if [ -d "${d}" ]; then
            echo "--- ${ds}_${p}: ${d}"
            ls -la "${d}" | head -25
            cg="${d}/cluster_group.tsv"
            if [ -f "${cg}" ]; then
                echo "  cluster_group.tsv label counts:"
                awk -F'\t' 'NR>1{c[$2]++} END{for(k in c) print "    "k"="c[k]}' "${cg}"
            fi
        else
            echo "--- ${ds}_${p}: (missing) ${d}"
        fi
    done
done

echo
echo "[notify_ks_bombcell_done] done at $(date)"
