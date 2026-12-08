# Autonomous MSI Handoff — Fixed `survey-sim` Full Rerun (Dec 8, 2026)

This handoff documents the active MSI (`agate.msi.umn.edu`) rerun launched on branch `rerun/fixed-survey-sim` (`3307abe`) against `survey-sim` `main` (`4882c15`) and the searched ZTF exposure export (`/scratch.global/barna314/real-ztf-search/runs/full_aux_p123_20261126/ztf_boom_searched`, 97 monthly HDF5 files). Everything runs autonomously on MSI and is designed so you can check, recover, collect, and merge from **any laptop** without needing access to the desktop PC.

---

## 1. Environment & Backup State on MSI

- **`~/survey-sim` (`agate.msi.umn.edu`):** `main` @ `4882c157dd72f9421a8ce213d2f363a01b4a6963` (all PRs `#19`–`#30`), compiled in release mode into `~/.conda/envs/simsurvey_no_gpu`.
  - Rust lib tests: `120 passed; 0 failed` (`3 ignored`).
  - Python regression tests (`test_survey_footprints.py`, `test_detection_noise_pruning_vt.py`, `test_fiesta_redshift_salt3_dust.py`): `14 passed`.
- **`~/kn-rates` (`agate.msi.umn.edu`):** `rerun/fixed-survey-sim`, installed editable into `~/.conda/envs/simsurvey_no_gpu` (`pytest`, `nbclient`, `nbformat` installed).
- **Pre-fix backups on MSI (untouched):**
  - `~/kn-rates/results_pre_surveysim_fix_20261208/` (original `results/` moved cleanly with zero extra disk quota)
  - `~/kn-rates/snapshots/knrates_results_pre_surveysim_fix_20261111.zip`
- **Warmed `boom_cache_v2` binary caches:**
  - `~/.cache/survey-sim/ztf_boom/boom_cache_v2_n97_ca2da5585173ddea.bin` (`416.91 MB`)
  - `/scratch.global/barna314/real-ztf-search/runs/full_aux_p123_20261126/ztf_boom_searched/boom_cache_v2_n97_9ff8a3f9487010af.bin` (`415.56 MB`)
- **Preflight job `9105192` (`kn_preflight`):** Completed cleanly in `476.56 s`, peak RSS `13.796 GiB`.

---

## 2. Active Slurm Pipeline DAG (`submitted_rerun_jobs_20261208T200921Z.json`)

| Suite / Step | Slurm Job ID | Array / Tasks | Allocation | Dependency | Expected Outputs (`~/kn-rates/results/...`) |
|---|---|---|---|---|---|
| Suite 01 Ensemble | `9106741` | `0-299%100` | `8 CPU / 64 GB / 01:30:00` | None | `01_large_scale_rate_limits/{Metzger,Bu2026Fixed,Bu2026Vary}/*.json` (300) |
| Suite 01 Aggregator | `9106742` | `1` | `2 CPU / 16 GB / 00:30:00` | `afterany:9106741` | `rate_limit_summary.csv`, `rate_limit_benchmark.csv`, Notebook 02 |
| Suite 02 Fiducial Cand | `9106743` | `0-2` | `4 CPU / 64 GB / 01:30:00` | None | `02_granular_criteria_sweep/candidates/*/candidates_*_fiducial.json` (3) |
| Suite 02 Ensemble Cand | `9106744` | `0-299%100` | `4 CPU / 64 GB / 01:30:00` | None | `02_granular_criteria_sweep/candidates/*/candidates_*_sample_*.json` (300) |
| Suite 02 Ultra-Fine Filter | `9106745` | `0-2` | `64 CPU / 64 GB / 06:00:00` | `afterany:9106743:9106744` | `02_granular_criteria_sweep/granular_sweep_metrics_*.csv` |
| Suite 02 Merge | `9106746` | `1` | `1 CPU / 8 GB / 00:15:00` | `afterok:9106745` | `02_granular_criteria_sweep/granular_sweep_metrics.csv` |
| Suite 03 Prior vs AT2017gfo | `9106747` | `1` | `8 CPU / 64 GB / 04:00:00` | None | `03_prior_vs_at2017gfo/prior_vs_at2017gfo_summary.csv` + 27 JSONs |
| Suite 07 Ensemble | `9106748` | `0-399%100` | `8 CPU / 64 GB / 01:30:00` | None | `07_gw170817_rate_limits/*/*.json` (400) |
| Suite 07 Aggregator | `9106749` | `1` | `2 CPU / 16 GB / 00:30:00` | `afterany:9106748:9106742` | `07_gw170817_rate_limits/` summary + Notebook 04 |
| Suite 08 Matched Ensemble | `9106750` | `0-999%100` | `4 CPU / 32 GB / 02:00:00` | None | `08_matched_ensembles/<5 tiers>/*.json` (1000) |
| Suite 09 Imposter Campaign | `9106751` | `1` | `8 CPU / 64 GB / 03:00:00` | None | `09_imposter_contamination/*.csv` + `suite09_manifest.json` |
| **Autonomous Finalizer** | **`9106752`** | `1` | `4 CPU / 32 GB / 01:30:00` | `afterany:9106742:9106746:9106747:9106749:9106750:9106751` | `results/rerun_completion_report.json`, full snapshot, macros, notebooks |

---

## 3. Monitoring & Recovery From Any Laptop

### A. Check Queue & Completion Status

```bash
ssh barna314@agate.msi.umn.edu '
  squeue -u barna314
  echo "=== sacct summary (since 2026-12-08) ==="
  sacct -u barna314 -S 2026-12-08 --format=JobID,JobName%24,State,Elapsed,MaxRSS -X | tail -n 30
  echo "=== Completion Report ==="
  cat ~/kn-rates/results/rerun_completion_report.json 2>/dev/null || echo "Finalizer 9106752 has not run yet."
'
```

### B. If Any Tasks Failed (`all_complete: false`)

`results/rerun_completion_report.json` prints ready-to-paste `sbatch --array=<missing>` commands for any missing array tasks. Re-run those commands on MSI, then re-run aggregation/finalization:

```bash
ssh barna314@agate.msi.umn.edu '
  cd ~/kn-rates
  # Example if Suite 02 filter needs re-merge or finalizer needs re-run:
  sbatch scripts/finalize_fixed_rerun.sh
'
```

### C. Collect Final Snapshot, Macros & Executed Notebooks Into Git (From Laptop)

Once `9106752` (`kn_finalize_rerun`) finishes with `"all_complete": true`:

```bash
# 1. On your laptop, ensure you are on rerun/fixed-survey-sim
git checkout rerun/fixed-survey-sim
git pull --ff-only

# 2. Pull updated snapshot, Suite 09 CSVs, paper macros, figures, and executed notebooks from MSI
scp agate.msi.umn.edu:~/kn-rates/snapshots/knrates_results_latest.zip snapshots/
scp agate.msi.umn.edu:~/kn-rates/results/09_imposter_contamination/*.csv \
    agate.msi.umn.edu:~/kn-rates/results/09_imposter_contamination/suite09_manifest.json \
    results/09_imposter_contamination/
scp agate.msi.umn.edu:~/kn-rates/paper/numbers*.tex paper/
scp agate.msi.umn.edu:~/kn-rates/paper/table1_master_rate_limits.* paper/
scp agate.msi.umn.edu:~/kn-rates/paper/figures/* paper/figures/
scp agate.msi.umn.edu:~/kn-rates/notebooks/*.ipynb notebooks/
scp agate.msi.umn.edu:~/kn-rates/notebooks/companion/*.ipynb notebooks/companion/

# 3. Rebuild Paper I & Companion Paper II PDFs locally
cd paper && tectonic -X compile ms.tex && tectonic -X compile companion_paper_imposters_criteria.tex && cd ..

# 4. Run unit tests & push
python3 -m pytest -q --ignore=tests/test_suite07_gw170817.py
git status
```

Or on the comparison branch (`compare/pre-vs-post-surveysim-fixes`), run:

```bash
bash scripts/sync_rerun_from_msi.sh
```
which pulls live MSI progress (or the finalized snapshot), refreshes the 3 comparison notebooks headlessly, and prints the queue summary.

---

## 4. Important MSI Operating Reminders

- Always run `module load hdf5` and `export JAX_PLATFORMS=cpu` before importing `survey_sim` on CPU/login nodes.
- Because `module load conda` prepends `miniforge3` (Python 3.14) ahead of `${CONDA_PREFIX}/bin`, every Slurm script now enforces `export PATH="${CONDA_PREFIX}/bin:${PATH}"` right after `conda activate`.
- An hourly `scrontab` job (`cron_update_telemetry.sh`) updates `telemetry/{fairshare_snapshots.csv,job_resource_registry.csv,scaling_models.json}` on MSI `~/kn-rates`; stash or copy those files before running `git pull` on MSI.
