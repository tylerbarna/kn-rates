#!/bin/bash --login
# ==============================================================================
# SCRIPT 03: Broad Swath Priors vs. AT2017gfo-Like Kilonovae Comparison
# ==============================================================================
# Purpose:
#   Directly contrasts the performance of detection criteria against kilonovae
#   drawn from broad parameter priors vs. an AT2017gfo-like archetype.
#
# Scientific Focus:
#   - Isolates viewing angle effects (polar iota=26 deg vs. isotropic cos iota).
#   - Quantifies the selection bias toward high-mass, blue wind components.
#   - Evaluates the divergence in effective search volume <VT> and rate limits R_95%.
# ==============================================================================
# Resource allocations aligned with MSI msismall telemetry (median RSS 35.92 GB, max 39.56 GB; max walltime 12557s = 3.49h):
#SBATCH -p msismall
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64g
#SBATCH --tmp=30g
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=barna314@umn.edu
#SBATCH --job-name=kn_prior_vs_at2017gfo
#SBATCH --output=logs/03_prior_vs_at2017gfo/%x_%j.log
#SBATCH --error=logs/03_prior_vs_at2017gfo/%x_%j.err

set -euo pipefail

# Suppress CUPTI initialization warnings on CPU compute nodes
export JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=8

PROJECT_DIR="${PROJECT_DIR:-$(git rev-parse --show-toplevel 2>/dev/null || pwd)}"
cd "${PROJECT_DIR}"

mkdir -p logs/03_prior_vs_at2017gfo results/03_prior_vs_at2017gfo

# Activate Conda environment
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

echo "=============================================================================="
echo "Job ID:           ${SLURM_JOB_ID:-LOCAL}"
echo "Hostname:         $(hostname -f)"
echo "Date/Time:        $(date)"
echo "=============================================================================="

# Use 1,000,000 transients to prevent zero-detection dropouts and small-N Poisson spikes
N_TRANSIENTS="${N_TRANSIENTS:-1000000}"
N_RUNS="${N_RUNS:-3}"
SEED="${SEED:-20261020}"
OUTPUT_DIR="${OUTPUT_DIR:-results/03_prior_vs_at2017gfo}"

python analysis_suites/03_prior_vs_at2017gfo/compare_priors_at2017gfo.py \
    --n-transients "${N_TRANSIENTS}" \
    --n-runs "${N_RUNS}" \
    --seed "${SEED}" \
    --output-dir "${OUTPUT_DIR}"

bash scripts/update_results_snapshot.sh --suites suite03 || echo "[WARN] snapshot update failed; previous snapshot kept"

echo "Comparison suite completed successfully at $(date)."
