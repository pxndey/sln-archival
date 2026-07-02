#!/bin/bash
# Two-stage chain for split-half UnitMatch on dataset1_p1:
#   K1: build_split_half_dataset1_p1.sbatch (CPU; extracts per-unit split-half waveforms)
#   K2: run_unitmatch_dataset1_p1_splithalf.sbatch (CPU; runs UnitMatchPy across half1/half2)
# K2 fires afterok on K1.

set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)

BUILD=$(sbatch --parsable "${HERE}/build_split_half_dataset1_p1.sbatch")
UM=$(sbatch --parsable --dependency=afterok:${BUILD} \
            "${HERE}/run_unitmatch_dataset1_p1_splithalf.sbatch")
echo "[split_um] build=${BUILD}  unitmatch=${UM}  (UM afterok:${BUILD})"
