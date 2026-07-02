#!/bin/bash
#SBATCH --job-name=DONE_AL036
#SBATCH --account=torch_pr_60_general
#SBATCH --partition=cpu_short
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:01:00
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/DONE_AL036_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/DONE_AL036_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=anushkpandey@gmail.com

set -euo pipefail
mkdir -p /scratch/ap7151/neurips-week/slurm_logs

cd /scratch/ap7151/neurips-week/05_proposed_al036/code

singularity exec \
    --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "
        source /ext3/env.sh
        export PYTHONUNBUFFERED=1
        python3 -u verify_outputs.py
    "
