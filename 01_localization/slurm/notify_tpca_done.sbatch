#!/bin/bash
# Sentinel notifier for the 12-session TPCA smoke run. Pass DEP_JOBS as a
# colon-separated list of upstream sbatch IDs.

#SBATCH --account=torch_pr_60_general
#SBATCH --job-name=tpca_done
#SBATCH --time=00:15:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/tpca_done_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/tpca_done_%j.err
#SBATCH --mail-type=BEGIN,END,INVALID_DEPEND
#SBATCH --mail-user=ap7151@nyu.edu

set -euo pipefail

H5_DIR=/scratch/ap7151/neurips-week/01_localization/h5
MODEL_DIR=/scratch/ap7151/neurips-week/01_localization/models/tpca

echo "[tpca_done] fired at $(date)  job ${SLURM_JOB_ID}"
echo "[tpca_done] dependency was: ${DEP_JOBS:-<unset>}"
echo
echo "=== H5 outputs ==="
ls -la "${H5_DIR}"/*.h5 2>/dev/null || echo "  (no .h5 files)"
echo
echo "=== TPCA models ==="
ls -la "${MODEL_DIR}"/*.pkl 2>/dev/null || echo "  (no models)"
echo
echo "=== per-session TPCA verification ==="
singularity exec \
    --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && python3 - <<'PY'
import h5py, glob, os
total = 0
ok = 0
for p in sorted(glob.glob('${H5_DIR}/*.h5')):
    with h5py.File(p, 'r') as h:
        has_tpca = 'waveforms_tpca' in h
        n = int(h.attrs.get('n_spikes', -1))
        k = int(h.attrs.get('tpca_n_components', -1)) if has_tpca else -1
    sz = os.path.getsize(p) / 1e9
    flag = 'OK' if has_tpca else 'MISSING'
    print(f'  {os.path.basename(p):28s}  N={n:>10d}  size={sz:6.2f}GB  tpca={flag}  k={k}')
    if has_tpca: ok += 1
    total += 1
print(f'  TPCA-complete: {ok}/{total}')
PY"

echo "[tpca_done] done at $(date)"
