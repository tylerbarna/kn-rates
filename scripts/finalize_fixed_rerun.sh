#!/bin/bash --login
# ==============================================================================
# FINALIZER: Audit Fixed survey-sim Rerun, Build Snapshot, Macros & Notebooks
# ==============================================================================
# Chained with --dependency=afterany:... on all simulation suites.
# Writes results/rerun_completion_report.json with completion counts and exact
# recovery commands for any missing array tasks, then rebuilds snapshots, macros,
# and executed notebooks.
# ==============================================================================
#SBATCH -p msismall
#SBATCH --time=01:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32g
#SBATCH --tmp=16g
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=barna314@umn.edu
#SBATCH --job-name=kn_finalize_rerun
#SBATCH --output=logs/finalize_rerun_%j.log
#SBATCH --error=logs/finalize_rerun_%j.err

set -euo pipefail

export JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=4

PROJECT_DIR="${PROJECT_DIR:-$(git rev-parse --show-toplevel 2>/dev/null || pwd)}"
cd "${PROJECT_DIR}"

mkdir -p logs results snapshots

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
echo "FINALIZING FIXED SURVEY-SIM RERUN | Job=${SLURM_JOB_ID:-LOCAL} | $(date)"
echo "=============================================================================="

echo "[1/5] Updating cluster telemetry..."
python -m telemetry update || echo "[WARN] telemetry update failed"

echo "[2/5] Auditing disk outputs and building results/rerun_completion_report.json..."
python - <<'PY'
import datetime as dt
import json
import re
from pathlib import Path

root = Path("results")
report = {
    "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "suites": {},
    "recovery_commands": [],
    "all_complete": True,
}

def compress_ranges(nums):
    if not nums:
        return ""
    nums = sorted(set(nums))
    ranges = []
    start = prev = nums[0]
    for n in nums[1:]:
        if n == prev + 1:
            prev = n
        else:
            ranges.append(f"{start}-{prev}" if start != prev else f"{start}")
            start = prev = n
    ranges.append(f"{start}-{prev}" if start != prev else f"{start}")
    return ",".join(ranges)

# Model lightcurves
ml_files = ["bu2026_lightcurves.csv", "metzger_lightcurves.csv", "at2017gfo_photometry.csv"]
ml_present = [f for f in ml_files if (root / "model_lightcurves" / f).is_file()]
report["suites"]["model_lightcurves"] = {"present": ml_present, "expected": len(ml_files), "found": len(ml_present)}
if len(ml_present) < len(ml_files):
    report["all_complete"] = False

# Suite 01: 3 models x 100 tasks (0..299)
s01_models = ["Metzger", "Bu2026Fixed", "Bu2026Vary"]
s01_missing = []
s01_counts = {}
for m_idx, m in enumerate(s01_models):
    d = root / "01_large_scale_rate_limits" / m
    seen = set()
    if d.is_dir():
        for p in d.glob("*.json"):
            if p.name.endswith(".metadata.json"):
                continue
            mt = re.search(r"_task_([0-9]+)_", p.name)
            if mt:
                seen.add(int(mt.group(1)))
    s01_counts[m] = len(seen)
    for sid in range(100):
        tid = m_idx * 100 + sid
        if tid not in seen:
            s01_missing.append(tid)
report["suites"]["suite01"] = {"counts": s01_counts, "expected": 300, "found": sum(s01_counts.values()), "missing_indices": s01_missing}
if s01_missing:
    report["all_complete"] = False
    report["recovery_commands"].append(f"sbatch --array={compress_ranges(s01_missing)}%100 scripts/01_run_large_scale_rate_limits.sh")

# Suite 02: 3 fiducial + 300 ensemble candidates + granular_sweep_metrics.csv
s02_models = ["Metzger", "Bu2026Fixed", "Bu2026Vary"]
s02_ens_missing = []
s02_fid_missing = []
s02_counts = {}
for m_idx, m in enumerate(s02_models):
    d = root / "02_granular_criteria_sweep" / "candidates" / m
    fid_ok = (d / f"candidates_{m}_fiducial.json").is_file()
    if not fid_ok:
        s02_fid_missing.append(m_idx)
    seen = set()
    if d.is_dir():
        for p in d.glob(f"candidates_{m}_sample_*.json"):
            if p.name.endswith(".metadata.json"):
                continue
            mt = re.search(r"_sample_([0-9]+)\.json$", p.name)
            if mt:
                seen.add(int(mt.group(1)))
    s02_counts[m] = {"fiducial": fid_ok, "ensemble_samples": len(seen)}
    for sid in range(100):
        if sid not in seen:
            s02_ens_missing.append(m_idx * 100 + sid)
s02_csv_ok = (root / "02_granular_criteria_sweep" / "granular_sweep_metrics.csv").is_file()
report["suites"]["suite02"] = {
    "counts": s02_counts,
    "granular_sweep_metrics_csv": s02_csv_ok,
    "missing_fiducial_indices": s02_fid_missing,
    "missing_ensemble_indices": s02_ens_missing,
}
if s02_fid_missing or s02_ens_missing or not s02_csv_ok:
    report["all_complete"] = False
    if s02_fid_missing:
        report["recovery_commands"].append(f"sbatch --array={compress_ranges(s02_fid_missing)} --export=ALL,MODE=fiducial,FORCE_RERUN=1 scripts/02_run_fast_candidates_simulation.sh")
    if s02_ens_missing:
        report["recovery_commands"].append(f"sbatch --array={compress_ranges(s02_ens_missing)}%100 --export=ALL,MODE=ensemble,N_SAMPLES=100,FORCE_RERUN=1 scripts/02_run_fast_candidates_simulation.sh")

# Suite 03: 27 runs + summary CSV
s03_dir = root / "03_prior_vs_at2017gfo"
s03_jsons = [p for p in s03_dir.glob("sim_*.json") if not p.name.endswith(".metadata.json")] if s03_dir.is_dir() else []
s03_csv = (s03_dir / "prior_vs_at2017gfo_summary.csv").is_file()
report["suites"]["suite03"] = {"found_jsons": len(s03_jsons), "expected_jsons": 27, "summary_csv": s03_csv}
if len(s03_jsons) < 27 or not s03_csv:
    report["all_complete"] = False
    report["recovery_commands"].append("sbatch scripts/03_run_prior_vs_at2017gfo_comparison.sh")

# Suite 07: 4 models x 100 tasks (0..399)
s07_models = ["GW170817_Bu2026_FixedView", "GW170817_Bu2026_Isotropic", "GW170817_Metzger_Blue", "GW170817_Metzger_Mean"]
s07_missing = []
s07_counts = {}
for m_idx, m in enumerate(s07_models):
    d = root / "07_gw170817_rate_limits" / m
    seen = set()
    if d.is_dir():
        for p in d.glob("*.json"):
            if p.name.endswith(".metadata.json"):
                continue
            mt = re.search(r"_task_([0-9]+)_", p.name)
            if mt:
                seen.add(int(mt.group(1)))
    s07_counts[m] = len(seen)
    for sid in range(100):
        tid = m_idx * 100 + sid
        if tid not in seen:
            s07_missing.append(tid)
report["suites"]["suite07"] = {"counts": s07_counts, "expected": 400, "found": sum(s07_counts.values()), "missing_indices": s07_missing}
if s07_missing:
    report["all_complete"] = False
    report["recovery_commands"].append(f"sbatch --array={compress_ranges(s07_missing)}%100 scripts/07_run_gw170817_rate_limits.sh")

# Suite 08: 5 tiers x 200 tasks (0..999)
s08_tiers = ["Bu2026_Polar", "Bu2026_Isotropic", "AT2017gfo_Posterior_Polar", "AT2017gfo_Posterior_Isotropic", "BNS_NR_Population"]
s08_missing = []
s08_counts = {}
for t_idx, tier in enumerate(s08_tiers):
    d = root / "08_matched_ensembles" / tier
    seen = set()
    if d.is_dir():
        for p in d.glob("*.json"):
            if p.name.endswith(".metadata.json"):
                continue
            mt = re.search(r"_task_([0-9]+)_", p.name)
            if mt:
                seen.add(int(mt.group(1)))
    s08_counts[tier] = len(seen)
    for draw_idx in range(200):
        if draw_idx not in seen:
            s08_missing.append(t_idx * 200 + draw_idx)
report["suites"]["suite08"] = {"counts": s08_counts, "expected": 1000, "found": sum(s08_counts.values()), "missing_indices": s08_missing}
if s08_missing:
    report["all_complete"] = False
    report["recovery_commands"].append(
        f"EXPOSURE_DIR=/scratch.global/barna314/real-ztf-search/runs/full_aux_p123_20261126/ztf_boom_searched "
        f"sbatch --array={compress_ranges(s08_missing)}%100 scripts/08_run_matched_ensembles.sh"
    )

# Suite 09: 5 CSVs + manifest
s09_dir = root / "09_imposter_contamination"
s09_expected = [
    "wls_slope_and_rise_systematic.csv",
    "suite09_vt_by_regime.csv",
    "suite09_color_summary.csv",
    "suite09_contamination_frontier.csv",
    "suite09_fiesta_vs_parametric.csv",
    "suite09_manifest.json",
]
s09_present = [f for f in s09_expected if (s09_dir / f).is_file()]
report["suites"]["suite09"] = {"present": s09_present, "expected": len(s09_expected), "found": len(s09_present)}
if len(s09_present) < len(s09_expected):
    report["all_complete"] = False
    report["recovery_commands"].append(
        "EXPOSURE_DIR=/scratch.global/barna314/real-ztf-search/runs/full_aux_p123_20261126/ztf_boom_searched "
        "sbatch scripts/09_run_imposter_campaign.sh"
    )

# Suite 10: 2 base models x 4 host dust tiers x 20 tasks (0..159)
s10_combos = [
    f"{bm}__{tier}"
    for bm in ("Bu2026Fixed", "Bu2026Vary")
    for tier in ("NoHostDust", "sGRB_Fong2022", "sGRB_DustyTail_Nugent2022", "StarFormingDisk_HighDust")
]
s10_missing = []
s10_counts = {}
for c_idx, cname in enumerate(s10_combos):
    d = root / "10_host_dust_systematics" / cname
    seen = set()
    if d.is_dir():
        for p in d.glob("*.json"):
            if p.name.endswith(".metadata.json"):
                continue
            mt = re.search(r"_task_([0-9]+)_", p.name)
            if mt:
                seen.add(int(mt.group(1)))
    s10_counts[cname] = len(seen)
    for draw_idx in range(20):
        if draw_idx not in seen:
            s10_missing.append(c_idx * 20 + draw_idx)
report["suites"]["suite10"] = {"counts": s10_counts, "expected": 160, "found": sum(s10_counts.values()), "missing_indices": s10_missing}
if s10_missing:
    report["all_complete"] = False
    report["recovery_commands"].append(f"sbatch --array={compress_ranges(s10_missing)}%80 scripts/10_run_host_dust_systematics.sh")

(root / "rerun_completion_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
print(json.dumps(report, indent=2))
PY

echo "[3/5] Rebuilding version-controlled snapshot..."
if python -m knrates.collect --force --timestamped --also-latest; then
    echo "[snapshot] Standard collect succeeded."
else
    echo "[WARN] Standard collect failed (likely shrink guard on partial array); retrying with --allow-shrink..."
    python -m knrates.collect --force --allow-shrink --timestamped --also-latest
    python - <<'PY'
import json
from pathlib import Path
p = Path("results/rerun_completion_report.json")
rep = json.loads(p.read_text())
rep["snapshot_warning"] = "Snapshot rebuilt with --allow-shrink because at least one suite had fewer runs than the prior snapshot."
p.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
PY
fi

echo "[4/5] Regenerating Paper I & II LaTeX macros (paper/numbers*.tex)..."
python -m knrates.macros --all || echo "[WARN] knrates.macros --all failed"

echo "[5/5] Executing Paper I & II notebooks headlessly..."
python execute_notebooks.py --keep-going || echo "[WARN] one or more notebooks returned errors"

echo "Finalizer completed at $(date)."
