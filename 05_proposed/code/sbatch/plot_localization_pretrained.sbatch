#!/bin/bash
#SBATCH --job-name=plot_localization_pretrained
#SBATCH --account=torch_pr_62_general
#SBATCH --partition=l40s_public
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/plot_localization_pretrained_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/plot_localization_pretrained_%j.err

mkdir -p /scratch/ap7151/neurips-week/slurm_logs

cd /scratch/ap7151/neurips-week/05_proposed/code/plots

singularity exec --nv --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && python3 plot_localization_pretrained.py"
