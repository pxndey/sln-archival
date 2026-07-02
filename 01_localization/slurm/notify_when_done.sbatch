#!/bin/bash
# Tiny sentinel job: fires when all 12 per-session H5 builds finish ok.
# Emails a short summary; pass the per-session job ids via the env var
# DEP_JOBS (colon-separated), e.g.:
#   DEP_JOBS=7579179:7579180:7579181:...:7579190 \
#     sbatch slurm/notify_when_done.sbatch
#
# Emails on BEGIN (we know the chain finished and this fired), END (summary
# done), and INVALID_DEPEND (we know one of the upstream sessions failed
# so the dep was never satisfied).

#SBATCH --account=torch_pr_60_general
#SBATCH --job-name=loc_h5_done
#SBATCH --time=00:10:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --output=/scratch/ap7151/neurips-week/slurm_logs/loc_h5_done_%j.out
#SBATCH --error=/scratch/ap7151/neurips-week/slurm_logs/loc_h5_done_%j.err
#SBATCH --mail-type=BEGIN,END,INVALID_DEPEND
#SBATCH --mail-user=ap7151@nyu.edu

set -euo pipefail

H5_DIR=/scratch/ap7151/neurips-week/01_localization/h5

echo "[notify_when_done] fired at $(date)  job ${SLURM_JOB_ID}"
echo "[notify_when_done] dependency was: ${DEP_JOBS:-<unset>}"
echo
echo "=== H5 outputs ==="
ls -la "${H5_DIR}"
echo
echo "=== sizes ==="
du -sh "${H5_DIR}"/*.h5 2>/dev/null || echo "  (no .h5 files yet)"
echo
echo "=== spike-count summary (per session) ==="
singularity exec \
    --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "source /ext3/env.sh && python3 - <<'PY'
import h5py, glob, os
total = 0
for p in sorted(glob.glob('${H5_DIR}/*.h5')):
    with h5py.File(p, 'r') as h:
        n = int(h.attrs.get('n_spikes', -1))
    sz = os.path.getsize(p) / 1e9
    print(f'  {os.path.basename(p):28s}  N={n:>10d}  {sz:6.2f} GB')
    total += n
print(f'  {\"TOTAL\":28s}  N={total:>10d}')
PY"

echo
echo "[notify_when_done] done at $(date)"
