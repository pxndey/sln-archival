#!/bin/bash
#SBATCH --job-name=sln_plot
#SBATCH --account=torch_pr_62_tandon_priority
#SBATCH --partition=h100_tandon
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=0:30:00
#SBATCH --output=/scratch/ap7151/slurm_logs/sln_plot_%j.out
#SBATCH --error=/scratch/ap7151/slurm_logs/sln_plot_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=anushkpandey@gmail.com

# Required env: H5_STEM, RUN_NAME, PLOT_SCRIPT (path under code/plots/)
set -euo pipefail
mkdir -p /scratch/ap7151/slurm_logs

H5_STEM=${H5_STEM:-dataset1_p1}
RUN_NAME=${RUN_NAME:-sln_dredge_${H5_STEM}}
PLOT_SCRIPT=${PLOT_SCRIPT:-plots/raster_top_bottom.py}
EXTRA_ARGS=${EXTRA_ARGS:-}

cd /scratch/ap7151/neurips-week/05_proposed/code

singularity exec --nv \
    --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "
        source /ext3/env.sh
        export H5_STEM=${H5_STEM}
        nvidia-smi -L
        python3 -u ${PLOT_SCRIPT} --run-name ${RUN_NAME} ${EXTRA_ARGS}
    "
