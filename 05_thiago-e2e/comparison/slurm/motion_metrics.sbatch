#!/bin/bash
#SBATCH --job-name=mot_metrics
#SBATCH --account=torch_pr_62_tandon_priority
#SBATCH --partition=cpu_short
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/mot_metrics_%x_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/mot_metrics_%x_%j.err
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G

# CPU-only — per-frame Pearson r diagnostic, no GPU.
# Submit:
#   sbatch --export=ALL slurm/motion_metrics.sbatch                       # tPCA monopolar, default sweep
#   sbatch --export=ALL,SOURCE=com slurm/motion_metrics.sbatch            # CoM-style sanity check
#   sbatch --export=ALL,REF_WINDOWS=1,5,30,120,all slurm/motion_metrics.sbatch

set -euo pipefail
mkdir -p /scratch/ap7151/neurips-week/slurm_logs

SOURCE="${SOURCE:-tpca}"
REF="${REF:-0}"
REF_WINDOWS="${REF_WINDOWS:-1,5,30,120,all}"
ICP_SPECS="${ICP_SPECS:-icp_rigid_anchor0:anchor0_seeded:rigid icp_affine_anchor0:anchor0_seeded:affine}"
H5_PATH="${H5_PATH:-/scratch/ap7151/neurips-week/01_localization/h5/dataset1_p1.h5}"

EXTRA="--source ${SOURCE} --ref-frame ${REF} --ref-windows ${REF_WINDOWS}"
for s in $ICP_SPECS; do EXTRA="$EXTRA --icp-spec $s"; done

CODE=/scratch/ap7151/neurips-week/05_thiago-e2e
echo "host=$(hostname)  date=$(date)  H5_PATH=$H5_PATH  SOURCE=$SOURCE"
echo "ICP_SPECS=$ICP_SPECS"

singularity exec \
    --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && \
        PYTHONUNBUFFERED=1 \
        HDF5_USE_FILE_LOCKING=FALSE \
        H5_PATH='${H5_PATH}' \
        cd ${CODE} && \
        python3 comparison/motion_metrics.py ${EXTRA}"

echo "done date=$(date)"
