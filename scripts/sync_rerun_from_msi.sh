#!/bin/bash
# ==============================================================================
# Sync live or finalized fixed survey-sim rerun results from MSI Agate
# and re-execute the 3 pre-vs-post comparison notebooks.
# ==============================================================================
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$(git rev-parse --show-toplevel 2>/dev/null || pwd)}"
cd "${PROJECT_DIR}"

MSI_HOST="${MSI_HOST:-agate.msi.umn.edu}"
MSI_REPO="${MSI_REPO:-/users/8/barna314/kn-rates}"
SKIP_NOTEBOOKS="${SKIP_NOTEBOOKS:-0}"

echo "=============================================================================="
echo "Syncing MSI fixed survey-sim rerun status & results from ${MSI_HOST}"
echo "=============================================================================="

LIVE_COLLECT_OK=0
if ssh -o BatchMode=yes "${MSI_HOST}" '
set -euo pipefail
echo "=== Active Slurm Queue ==="
squeue -u "$USER" || true
echo "=== Collecting non-destructive live snapshot ==="
module load conda hdf5 2>/dev/null || true
export JAX_PLATFORMS=cpu
export PATH="$HOME/.conda/envs/simsurvey_no_gpu/bin:$PATH"
cd '"${MSI_REPO}"'
rm -rf /tmp/kn_live_snap_sync
mkdir -p /tmp/kn_live_snap_sync
python -m knrates.collect --force --allow-shrink --out-dir /tmp/kn_live_snap_sync
'; then
    LIVE_COLLECT_OK=1
else
    echo "[WARN] Live MSI snapshot collection skipped (jobs still initializing)."
fi

mkdir -p data/comparison_baselines/preflight_benchmark_20261208 \
         data/comparison_baselines/model_lightcurves_post_fix \
         data/comparison_baselines/suite09_post_surveysim_fix \
         snapshots

if [ "${LIVE_COLLECT_OK}" = "1" ]; then
    scp -q "${MSI_HOST}:/tmp/kn_live_snap_sync/knrates_results_latest.zip" snapshots/knrates_results_post_live.zip || true
fi
scp -q "${MSI_HOST}:${MSI_REPO}/results/preflight_benchmark_20261208/*" data/comparison_baselines/preflight_benchmark_20261208/ 2>/dev/null || true
scp -q "${MSI_HOST}:${MSI_REPO}/results/model_lightcurves/*" data/comparison_baselines/model_lightcurves_post_fix/ 2>/dev/null || true
scp -q "${MSI_HOST}:${MSI_REPO}/results/rerun_completion_report.json" data/comparison_baselines/rerun_completion_report.json 2>/dev/null || true
scp -q "${MSI_HOST}:${MSI_REPO}/results/09_imposter_contamination/*" data/comparison_baselines/suite09_post_surveysim_fix/ 2>/dev/null || true

# If finalizer already generated a new production snapshot, also mirror it if present
if ssh -o BatchMode=yes "${MSI_HOST}" "test -f ${MSI_REPO}/results/rerun_completion_report.json"; then
    scp -q "${MSI_HOST}:${MSI_REPO}/snapshots/knrates_results_latest.zip" snapshots/knrates_results_latest.zip || true
fi

if [ "${SKIP_NOTEBOOKS}" != "1" ]; then
    echo "=== Re-executing comparison notebooks ==="
    python3 execute_notebooks.py \
        notebooks/comparison/01_engine_fixes_and_lightcurve_anatomy.ipynb \
        notebooks/comparison/02_headline_rates_and_distributions_diff.ipynb \
        notebooks/comparison/03_criteria_sweep_and_imposters_diff.ipynb
fi

echo "Sync complete at $(date)."
