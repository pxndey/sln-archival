#!/bin/bash
#SBATCH --job-name=zigzag_cmp
#SBATCH --account=torch_pr_60_general
#SBATCH --partition=cpu_short
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/tjv235/zigzag_compare/logs/cmp_%A_%a.out
#SBATCH --error=/scratch/tjv235/zigzag_compare/logs/cmp_%A_%a.err
#SBATCH --array=0-23
# 24 tasks = 6 sessions × 4 methods.
# Submit:
#   sbatch /scratch/tjv235/zigzag_compare/code/sbatch/run_compare.sbatch
# Override partition/account if needed via --account=... --partition=...

set -euo pipefail
mkdir -p /scratch/tjv235/zigzag_compare/logs

H5_DIR=/scratch/ap7151/neurips-week/01_localization/h5
STEMS=(dataset1_p1 dataset1_p2 dataset2_p1 dataset2_p2 dataset3_p1 dataset3_p2)
METHODS=(monopolar com grid_convolution ours)

# task_id -> (stem, method)
SI=$(( SLURM_ARRAY_TASK_ID / 4 ))
MI=$(( SLURM_ARRAY_TASK_ID % 4 ))
STEM=${STEMS[$SI]}
METHOD=${METHODS[$MI]}

echo "=== task=${SLURM_ARRAY_TASK_ID} stem=${STEM} method=${METHOD} ==="
nproc; free -g; date

singularity exec \
    --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "
        source /ext3/env.sh
        cd /scratch/tjv235/zigzag_compare/code
        python3 -u run_compare.py \
            --h5 ${H5_DIR}/${STEM}.h5 \
            --method ${METHOD}
    "
