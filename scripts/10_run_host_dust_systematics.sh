#!/bin/bash --login
# ==============================================================================
# SUITE 10: Host-Galaxy Dust Systematics Across 4 A_V Priors (160 x 1M tasks)
# ==============================================================================
# Slurm Array Mapping (160 tasks total, 20 tasks x 1M per (model, dust_tier)):
#   - 000..019 : Bu2026Fixed x NoHostDust               (0.00, 0.00, 0.0)
#   - 020..039 : Bu2026Fixed x sGRB_Fong2022            (0.05, 0.15, 1.5)
#   - 040..059 : Bu2026Fixed x sGRB_DustyTail_Nugent2022(0.20, 0.35, 2.5)
#   - 060..079 : Bu2026Fixed x StarFormingDisk_HighDust (0.50, 0.50, 3.0)
#   - 080..099 : Bu2026Vary  x NoHostDust
#   - 100..119 : Bu2026Vary  x sGRB_Fong2022
#   - 120..139 : Bu2026Vary  x sGRB_DustyTail_Nugent2022
#   - 140..159 : Bu2026Vary  x StarFormingDisk_HighDust
# ==============================================================================
#SBATCH -p msismall
#SBATCH --array=0-159%80
#SBATCH --time=01:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48g
#SBATCH --tmp=4g
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=barna314@umn.edu
#SBATCH --job-name=kn_s10_dust
#SBATCH --output=logs/10_host_dust_systematics/s10_%A_%a.log
#SBATCH --error=logs/10_host_dust_systematics/s10_%A_%a.err

set -euo pipefail

export JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=4

PROJECT_DIR="${PROJECT_DIR:-$(git rev-parse --show-toplevel 2>/dev/null || pwd)}"
cd "${PROJECT_DIR}"

mkdir -p logs/10_host_dust_systematics results/10_host_dust_systematics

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

EXTRA_ARGS=""
if [ -n "${EXPOSURE_DIR:-}" ]; then
    EXTRA_ARGS="--exposure-dir ${EXPOSURE_DIR}"
fi

python analysis_suites/10_host_dust_systematics/run_host_dust_study.py \
    --n-tasks 20 \
    --n-transients 1000000 \
    ${EXTRA_ARGS}
