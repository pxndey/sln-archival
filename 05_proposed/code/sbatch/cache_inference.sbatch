#!/bin/bash
#SBATCH --job-name=sln_cache
#SBATCH --account=torch_pr_62_tandon_priority
#SBATCH --partition=h100_tandon
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=0:30:00
#SBATCH --output=/scratch/ap7151/slurm_logs/sln_cache_%j.out
#SBATCH --error=/scratch/ap7151/slurm_logs/sln_cache_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=anushkpandey@gmail.com

# Run the SLN forward pass + apply final motion + persist everything that
# downstream plots could ever need. After this job, all plots are CPU-only.
# Required env: H5_STEM, RUN_NAME
set -euo pipefail
mkdir -p /scratch/ap7151/slurm_logs

H5_STEM=${H5_STEM:-dataset1_p1}
RUN_NAME=${RUN_NAME:-sln_dredge_${H5_STEM}}

cd /scratch/ap7151/neurips-week/05_proposed/code

singularity exec --nv \
    --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "
        source /ext3/env.sh
        export H5_STEM=${H5_STEM}
        nvidia-smi -L
        python3 -u cache_inference.py --run-name ${RUN_NAME}
    "
