#!/bin/bash
# Notifier for the 12-session relocalize_clean run. Pass DEP_JOBS as a
# colon-separated list of upstream sbatch IDs.

#SBATCH --account=torch_pr_60_general
#SBATCH --job-name=reloc_done
#SBATCH --time=00:15:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/reloc_done_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/reloc_done_%j.err
#SBATCH --mail-type=BEGIN,END,INVALID_DEPEND
#SBATCH --mail-user=ap7151@nyu.edu

set -euo pipefail

H5_DIR=/scratch/ap7151/neurips-week/01_localization/h5

echo "[reloc_done] fired at $(date)  job ${SLURM_JOB_ID}"
echo "[reloc_done] dependency was: ${DEP_JOBS:-<unset>}"
echo
echo "=== H5 outputs ==="
ls -la "${H5_DIR}"/*.h5 2>/dev/null || echo "  (no .h5 files)"
echo
echo "=== per-session relocalize verification ==="
singularity exec \
    --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && \
        HDF5_USE_FILE_LOCKING=FALSE python3 - <<'PY'
import h5py, glob, os, numpy as np
total = 0; ok = 0
for p in sorted(glob.glob('${H5_DIR}/*.h5')):
    with h5py.File(p, 'r') as h:
        has_xyz   = 'xyz_global_tpca' in h
        has_alpha = 'alpha_tpca' in h
        has_local = 'xyz_local_tpca' in h
        n = int(h.attrs.get('n_spikes', -1))
        done = bool(h.attrs.get('tpca_relocalize_done', False))
    sz = os.path.getsize(p) / 1e9
    flag = 'OK' if (has_xyz and has_alpha and has_local and done) else 'MISSING'
    print(f'  {os.path.basename(p):28s}  N={n:>10d}  size={sz:6.2f}GB  reloc={flag}')
    if has_xyz and has_alpha and has_local and done:
        ok += 1
    total += 1
print(f'  reloc-complete: {ok}/{total}')
PY"

echo "[reloc_done] done at $(date)"
