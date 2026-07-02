#!/bin/bash
# afterok notifier for the AL036 3-stage pipeline. Pass DEP_JOBS as colon-separated.

#SBATCH --account=torch_pr_60_general
#SBATCH --job-name=al036_done
#SBATCH --time=00:15:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/al036_done_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/al036_done_%j.err
#SBATCH --mail-type=BEGIN,END,INVALID_DEPEND
#SBATCH --mail-user=ap7151@nyu.edu

set -euo pipefail

H5_DIR=/scratch/ap7151/neurips-week/01_localization/h5
MODEL_DIR=/scratch/ap7151/neurips-week/01_localization/models/tpca

echo "[al036_done] fired at $(date)  job ${SLURM_JOB_ID}"
echo "[al036_done] dependency was: ${DEP_JOBS:-<unset>}"
echo
echo "=== AL036 H5 outputs ==="
ls -la "${H5_DIR}"/AL036_*.h5 2>/dev/null || echo "  (no AL036 .h5 files)"
echo
echo "=== AL036 TPCA models ==="
ls -la "${MODEL_DIR}"/AL036_*.pkl 2>/dev/null || echo "  (no AL036 models)"
echo
echo "=== per-AL036-session dataset summary ==="
singularity exec \
    --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && \
                  HDF5_USE_FILE_LOCKING=FALSE \
                  python3 - <<'PY'
import h5py, glob, os
total = 0; full = 0
for p in sorted(glob.glob('${H5_DIR}/AL036_*.h5')):
    with h5py.File(p, 'r') as h:
        n = int(h.attrs.get('n_spikes', -1))
        has_w   = 'waveforms_tpca'   in h
        has_xyz = 'xyz_global_tpca' in h
        mouse   = h.attrs.get('mouse', '?')
        sz      = os.path.getsize(p) / 1e9
    flag = 'OK' if (has_w and has_xyz) else 'INCOMPLETE'
    print(f'  {os.path.basename(p):28s}  mouse={mouse}  N={n:>10d}  size={sz:6.2f}GB  '
          f'wf_tpca={has_w}  xyz_tpca={has_xyz}  [{flag}]')
    total += 1
    if has_w and has_xyz: full += 1
print(f'  fully populated: {full}/{total}')
PY"

echo "[al036_done] done at $(date)"
