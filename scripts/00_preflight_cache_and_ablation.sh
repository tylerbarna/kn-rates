#!/bin/bash --login
# ==============================================================================
# SCRIPT 00: Preflight Cache-Warmer, Memory Benchmark & 4-Stage Factor Ablation
# ==============================================================================
# Purpose:
#   1. Sequentially warms survey-sim's boom_cache_v2_n*.bin binary caches for
#      both generic ztf_boom and searched ztf_boom_searched (preventing
#      concurrent-writer corruption when Slurm arrays launch).
#   2. Runs a 200k-transient controlled-seed factor ablation and records peak RSS.
#   3. Regenerates results/model_lightcurves/ against updated survey-sim.
#
# Usage:
#   EXPOSURE_DIR=/path/to/ztf_boom_searched sbatch --wait scripts/00_preflight_cache_and_ablation.sh
# ==============================================================================
#SBATCH -p msismall
#SBATCH --time=00:45:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64g
#SBATCH --tmp=16g
#SBATCH --job-name=kn_preflight
#SBATCH --output=logs/preflight_%j.log
#SBATCH --error=logs/preflight_%j.err

set -euo pipefail

export JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=8
export PATH="$HOME/.cargo/bin:$PATH"

PROJECT_DIR="${PROJECT_DIR:-$(git rev-parse --show-toplevel 2>/dev/null || pwd)}"
cd "${PROJECT_DIR}"

mkdir -p logs results/preflight_benchmark_20261208 results/model_lightcurves

if command -v module &>/dev/null; then
    module load git 2>/dev/null || true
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

EXPOSURE_DIR="${EXPOSURE_DIR:-/scratch.global/barna314/real-ztf-search/runs/full_aux_p123_20261126/ztf_boom_searched}"
N_TRANSIENTS="${N_TRANSIENTS:-200000}"

echo "=============================================================================="
echo "PREFLIGHT CACHE WARMER & FACTOR ABLATION"
echo "Project Dir:  ${PROJECT_DIR}"
echo "Exposure Dir: ${EXPOSURE_DIR}"
echo "N Transients: ${N_TRANSIENTS}"
echo "Hostname:     $(hostname -f 2>/dev/null || hostname)"
echo "Date:         $(date)"
echo "=============================================================================="

python scripts/preflight_and_ablation_msi.py \
    --exposure-dir "${EXPOSURE_DIR}" \
    --n-transients "${N_TRANSIENTS}" \
    --out-dir results/preflight_benchmark_20261208

echo "[preflight] Generating updated Bu2026 and Metzger model lightcurves..."
python scripts/make_model_lightcurves.py --out results/model_lightcurves/bu2026_lightcurves.csv
python scripts/make_metzger_check.py || echo "[WARN] make_metzger_check.py failed (continuing)"

echo "[preflight] Preflight job finished at $(date)."
