#!/bin/bash --login
# ==============================================================================
# SCRIPT 09: Companion Paper II WLS Slope-Systematic & Imposter Campaign
# ==============================================================================
# Purpose:
#   Executes Study 9A (noiseless vs. noisy WLS slope systematic & engine parity)
#   and Study 9B (8-class extragalactic imposter contamination + color gates)
#   against the fixed survey-sim engine and searched ZTF exposures when present.
#
# Usage:
#   EXPOSURE_DIR=/path/to/ztf_boom_searched sbatch scripts/09_run_imposter_campaign.sh
# ==============================================================================
#SBATCH -p msismall
#SBATCH --time=03:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64g
#SBATCH --tmp=16g
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=barna314@umn.edu
#SBATCH --job-name=kn_s09_imposters
#SBATCH --output=logs/09_imposter_contamination/%x_%j.log
#SBATCH --error=logs/09_imposter_contamination/%x_%j.err

set -euo pipefail

export JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=8

PROJECT_DIR="${PROJECT_DIR:-$(git rev-parse --show-toplevel 2>/dev/null || pwd)}"
cd "${PROJECT_DIR}"

mkdir -p logs/09_imposter_contamination results/09_imposter_contamination

if command -v module &>/dev/null; then
    module load conda 2>/dev/null || true
    module load hdf5 2>/dev/null || true
fi

eval "$(conda shell.bash hook 2>/dev/null || true)"
if conda env list | grep -q "kn_rates_dev"; then
    conda activate kn_rates_dev
elif conda env list | grep -q "simsurvey_no_gpu"; then
    conda activate simsurvey_no_gpu
elif [ -d "$HOME/.conda/envs/simsurvey_no_gpu" ]; then
    conda activate "$HOME/.conda/envs/simsurvey_no_gpu"
elif [ -d "${PROJECT_DIR}/.conda" ]; then
    conda activate "${PROJECT_DIR}/.conda"
fi
if [ -n "${CONDA_PREFIX:-}" ]; then
    export PATH="${CONDA_PREFIX}/bin:${PATH}"
fi

OUT_DIR="${OUT_DIR:-results/09_imposter_contamination}"
N_STUDY9A="${N_STUDY9A:-150000}"
SCALE_9B="${SCALE_9B:-1.0}"
SEED="${SEED:-20261126}"
EXPOSURE_DIR="${EXPOSURE_DIR:-}"

EXTRA_ARGS=()
if [ -n "${EXPOSURE_DIR}" ] && [ -d "${EXPOSURE_DIR}" ]; then
    EXTRA_ARGS+=(--exposure-dir "${EXPOSURE_DIR}")
fi

echo "=============================================================================="
echo "Suite 09 Imposter Campaign | Job=${SLURM_JOB_ID:-LOCAL} | Out=${OUT_DIR}"
echo "ExposureDir=${EXPOSURE_DIR:-<generic ztf_boom>} | n_9a=${N_STUDY9A} | scale_9b=${SCALE_9B}"
echo "=============================================================================="

python analysis_suites/09_imposter_contamination/run_suite09_campaign.py \
    --out-dir "${OUT_DIR}" \
    --n-study9a "${N_STUDY9A}" \
    --scale-9b "${SCALE_9B}" \
    --seed "${SEED}" \
    "${EXTRA_ARGS[@]}"

echo "Suite 09 completed at $(date)."
