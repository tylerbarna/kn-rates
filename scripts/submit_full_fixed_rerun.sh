#!/bin/bash --login
# ==============================================================================
# MASTER SUBMITTER: Full Fixed survey-sim Rerun Pipeline on MSI Agate
# ==============================================================================
# Submits Suites 01, 02 (fiducial + 100-sample ensemble), 03, 07, 08, 09 plus
# chained aggregators and the autonomous finalizer job.
#
# Prerequisite:
#   Run `EXPOSURE_DIR=... sbatch --wait scripts/00_preflight_cache_and_ablation.sh`
#   first so `boom_cache_v2_n*.bin` binary caches are warmed cleanly.
# ==============================================================================
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$(git rev-parse --show-toplevel 2>/dev/null || pwd)}"
cd "${PROJECT_DIR}"

EXPOSURE_DIR="${EXPOSURE_DIR:-/scratch.global/barna314/real-ztf-search/runs/full_aux_p123_20261126/ztf_boom_searched}"
SKIP_PREFLIGHT_CHECK="${SKIP_PREFLIGHT_CHECK:-0}"

if [ ! -d "${EXPOSURE_DIR}" ]; then
    echo "[ERROR] EXPOSURE_DIR not found: ${EXPOSURE_DIR}" >&2
    exit 2
fi

n_h5=$(find "${EXPOSURE_DIR}" -maxdepth 1 -name 'ztf_*.h5' | wc -l)
if [ "${n_h5}" -lt 90 ]; then
    echo "[ERROR] Expected >=90 monthly ztf_*.h5 files in ${EXPOSURE_DIR}, found ${n_h5}" >&2
    exit 2
fi

if [ "${SKIP_PREFLIGHT_CHECK}" != "1" ]; then
    n_gen_cache=$(find "$HOME/.cache/survey-sim/ztf_boom" -maxdepth 1 -name 'boom_cache_v3_*.bin' 2>/dev/null | wc -l)
    n_srch_cache=$(find "${EXPOSURE_DIR}" -maxdepth 1 -name 'boom_cache_v3_*.bin' 2>/dev/null | wc -l)
    if [ "${n_gen_cache}" -eq 0 ] || [ "${n_srch_cache}" -eq 0 ]; then
        echo "[ERROR] boom_cache_v3_*.bin missing (generic=${n_gen_cache}, searched=${n_srch_cache})." >&2
        echo "        Run: EXPOSURE_DIR=${EXPOSURE_DIR} sbatch --wait scripts/00_preflight_cache_and_ablation.sh" >&2
        exit 3
    fi
fi

mkdir -p logs \
         logs/01_large_scale_rate_limits \
         logs/02_fast_criteria_sweep \
         logs/03_prior_vs_at2017gfo \
         logs/07_gw170817_rate_limits \
         logs/08_matched_ensembles \
         logs/09_imposter_contamination \
         logs/10_host_dust_systematics \
         results/01_large_scale_rate_limits \
         results/02_granular_criteria_sweep/candidates \
         results/03_prior_vs_at2017gfo \
         results/07_gw170817_rate_limits \
         results/08_matched_ensembles \
         results/09_imposter_contamination \
         results/10_host_dust_systematics

echo "=============================================================================="
echo "SUBMITTING FULL FIXED survey-sim RERUN PIPELINE"
echo "Project Dir:  ${PROJECT_DIR}"
echo "Exposure Dir: ${EXPOSURE_DIR} (${n_h5} HDF5 files)"
echo "Git Branch:   $(git rev-parse --abbrev-ref HEAD) @ $(git rev-parse --short HEAD)"
echo "Date:         $(date)"
echo "=============================================================================="

# 1. Suite 01 (300 array tasks %100) + Aggregator
s01_id=$(sbatch --parsable scripts/01_run_large_scale_rate_limits.sh)
agg01_id=$(sbatch --parsable --dependency="afterany:${s01_id}" scripts/01_aggregate_and_build_distributions.sh)

# 2. Suite 02 (3 fiducial tasks + 300 100-sample ensemble tasks %100 -> 3-model filter -> merge)
s02_fid_id=$(sbatch --parsable --array=0-2 --export=ALL,MODE=fiducial,FORCE_RERUN=1 scripts/02_run_fast_candidates_simulation.sh)
s02_ens_id=$(sbatch --parsable --array=0-299%100 --export=ALL,MODE=ensemble,N_SAMPLES=100,FORCE_RERUN=1 scripts/02_run_fast_candidates_simulation.sh)
s02_flt_id=$(sbatch --parsable --array=0-2 --dependency="afterany:${s02_fid_id}:${s02_ens_id}" --export=ALL,GRID_PRESET=ultra_fine scripts/02_run_fast_filter.sh)
s02_mrg_id=$(sbatch --parsable \
    --dependency="afterok:${s02_flt_id}" \
    -p msismall --time=00:15:00 --cpus-per-task=1 --mem=8g \
    --job-name=kn_crit_merge \
    --output=logs/02_fast_criteria_sweep/merge_%j.log \
    --wrap="
        set -euo pipefail
        module load conda hdf5 2>/dev/null || true
        eval \"\$(conda shell.bash hook 2>/dev/null || true)\"
        if conda env list | grep -q \"kn_rates_dev\"; then
            conda activate kn_rates_dev
        elif conda env list | grep -q \"simsurvey_no_gpu\"; then
            conda activate simsurvey_no_gpu
        else
            conda activate \"\$HOME/.conda/envs/simsurvey_no_gpu\"
        fi
        if [ -n \"\${CONDA_PREFIX:-}\" ]; then
            export PATH=\"\${CONDA_PREFIX}/bin:\${PATH}\"
        fi
        python analysis_suites/02_granular_criteria_sweep/fast_criteria_filter.py --merge-only
        bash scripts/update_results_snapshot.sh --suites suite02 || echo \"[WARN] snapshot update failed\"
    ")

# 3. Suite 03
s03_id=$(sbatch --parsable scripts/03_run_prior_vs_at2017gfo_comparison.sh)

# 4. Suite 07 (400 array tasks %100) + Aggregator
s07_id=$(sbatch --parsable scripts/07_run_gw170817_rate_limits.sh)
agg07_id=$(sbatch --parsable --dependency="afterany:${s07_id}:${agg01_id}" scripts/07_aggregate_and_compare.sh)

# 5. Suite 08 (1000 array tasks %100, matched searched exposures)
s08_id=$(EXPOSURE_DIR="${EXPOSURE_DIR}" sbatch --parsable --export=ALL,EXPOSURE_DIR="${EXPOSURE_DIR}" scripts/08_run_matched_ensembles.sh)

# 6. Suite 09 (imposter campaign on searched exposures)
s09_id=$(EXPOSURE_DIR="${EXPOSURE_DIR}" sbatch --parsable --export=ALL,EXPOSURE_DIR="${EXPOSURE_DIR}" scripts/09_run_imposter_campaign.sh)

# 7. Suite 10 (host-galaxy dust systematics, 160 array tasks %80)
s10_id=$(sbatch --parsable scripts/10_run_host_dust_systematics.sh)

# 8. Autonomous Finalizer (runs after all suites terminate)
fin_id=$(sbatch --parsable \
    --dependency="afterany:${agg01_id}:${s02_mrg_id}:${s03_id}:${agg07_id}:${s08_id}:${s09_id}:${s10_id}" \
    scripts/finalize_fixed_rerun.sh)

STAMP=$(date -u +%Y%m%dT%H%M%SZ)
MANIFEST_PATH="logs/submitted_rerun_jobs_${STAMP}.json"
SURVEY_SIM_SHA=$(git -C "$HOME/survey-sim" rev-parse HEAD 2>/dev/null || echo "unknown")
KN_RATES_SHA=$(git rev-parse HEAD 2>/dev/null || echo "unknown")

if [ -d "$HOME/.conda/envs/simsurvey_no_gpu/bin" ]; then
    export PATH="$HOME/.conda/envs/simsurvey_no_gpu/bin:${PATH}"
fi
python - <<PY
import json
from pathlib import Path

payload = {
    "submitted_utc": "${STAMP}",
    "kn_rates_branch": "$(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown)",
    "kn_rates_commit": "${KN_RATES_SHA}",
    "survey_sim_commit": "${SURVEY_SIM_SHA}",
    "exposure_dir": "${EXPOSURE_DIR}",
    "jobs": {
        "suite01_array": {"id": "${s01_id}", "tasks": "0-299%100", "mem": "64g", "time": "01:30:00"},
        "suite01_agg": {"id": "${agg01_id}", "dep": "afterany:${s01_id}"},
        "suite02_fiducial": {"id": "${s02_fid_id}", "tasks": "0-2", "mem": "64g", "time": "01:30:00"},
        "suite02_ensemble": {"id": "${s02_ens_id}", "tasks": "0-299%100", "mem": "64g", "time": "01:30:00"},
        "suite02_filter": {"id": "${s02_flt_id}", "tasks": "0-2", "dep": "afterany:${s02_fid_id}:${s02_ens_id}"},
        "suite02_merge": {"id": "${s02_mrg_id}", "dep": "afterok:${s02_flt_id}"},
        "suite03": {"id": "${s03_id}", "mem": "64g", "time": "04:00:00"},
        "suite07_array": {"id": "${s07_id}", "tasks": "0-399%100", "mem": "64g", "time": "01:30:00"},
        "suite07_agg": {"id": "${agg07_id}", "dep": "afterany:${s07_id}:${agg01_id}"},
        "suite08_array": {"id": "${s08_id}", "tasks": "0-999%100", "mem": "32g", "time": "02:00:00"},
        "suite09": {"id": "${s09_id}", "mem": "64g", "time": "03:00:00"},
        "suite10_array": {"id": "${s10_id}", "tasks": "0-159%80", "mem": "24g", "time": "01:30:00"},
        "finalizer": {"id": "${fin_id}", "dep": "afterany:${agg01_id}:${s02_mrg_id}:${s03_id}:${agg07_id}:${s08_id}:${s09_id}:${s10_id}"},
    },
}
Path("${MANIFEST_PATH}").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print(json.dumps(payload, indent=2))
PY

python -m telemetry update || echo "[WARN] telemetry update failed"
echo "Submission manifest saved to ${MANIFEST_PATH}"
