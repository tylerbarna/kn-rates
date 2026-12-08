# Scientific & Engine Review — December 2026 Fixed `survey-sim` Rerun

This document reviews all changes across `kn-rates` (`3b63e78..01a6989`), `survey-sim` (`e60966f..4882c15`, PRs `#19`–`#30`), and `real-ztf-search` since the last work on MSI Agate, formulates how each fix changes the simulated volumetric rate limits and imposter contamination results, and documents the rightsized cluster rerun plan.

---

## 1. Upstream Changes Since Last MSI Work

### 1.1 `survey-sim` (`e60966f` -> `4882c15`, PRs `#19`–`#30`)

1. **PR `#25` (`856314c`) — Exact ZTF Focal-Plane Footprint, 64-Quadrant Depths, and `programid` Filtering:**
   - Replaced the circular-FoV + exposure-median depth approximation with the actual 16-CCD / 64-quadrant ZTF tangent-plane focal plane anchored on official `ZTF_Fields.txt` bore-sights (with circular mean RA fallback avoiding the $\text{RA}=0^\circ/360^\circ$ wrap).
   - Evaluates `survey.depth_at(obs_idx, coord)` per quadrant (inter-CCD gaps and dead/masked quadrants return `0.0`, i.e., non-detectable), persisted in a collision-free `boom_cache_v2_n*_<fnv1a>.bin` binary cache.
2. **PR `#26` (`1424af8`) — `FiestaKNModel` Time-Dilation Fix + Planck MW & Host Dust Extinction:**
   - Removed a double-$(1+z)$ time-dilation division in `FiestaKNModel` (`FluxModel.predict`/`vpredict` already returns observer-frame times alongside exact 2D spectral K-corrections).
   - Wired all-sky Planck $E(B-V)$ (`planck_ebv_nside64_icrs.bin`) Milky Way dust extinction ($R_V = 3.1$) and rest-frame host-galaxy dust extinction (`apply_host_extinction = True` on `FiestaKNModel`) into `SimulationPipeline`.
3. **PR `#27` (`e73caad`) — Sky-Flux Noise Realization Before Thresholding, Model-Aware Pruning, and Unbinned Horvitz–Thompson $\langle VT \rangle$:**
   - `DetectionCriteria(..., noiseless=False)` is now the default: Gaussian sky-flux noise is realized *before* primary/secondary S/N thresholding and weighted least-squares (WLS) rise/fade fitting, rather than evaluating noiseless `model_mags` against `five_sigma_depth`.
   - Model-aware pruning includes a $+5\sigma$ upward sky-noise scatter margin so noisy threshold crossings are never prematurely pruned.
   - Replaces coarse $z$-bin histogram integration with unbinned Horvitz–Thompson $\langle VT \rangle$ integration.
4. **PR `#28` (`11685aa`) & PR `#29` (`7e00680`) — Multi-Shell Metzger KN, Hogg+2002 K-Corrections, Karmen+2026 TDE Rates, and Per-Timescale Stacking:**
   - Fixed K-corrections (`kcorrection.rs`), Metzger `lightcurve-fitting` lockfile/multi-shell updates, and TDE volumetric rate evolution.
5. **PRs `#19` (`01979fa`), `#21` (`19aec02`), `#23` (`29fd5f6`), and `af2175e` — `ParametricModel` Template Mapping & Two-Component SN IIb:**
   - Fixed `ParametricModel` Bazin positional layout and log-scale amplitude/timescale conversion (previously Bazin read linear parameters in wrong slots, producing curves 9–43 mag brighter than `peak_abs_mag` with an artificial 1.09 mag/day fade), normalized Bazin/Villar peaks, fixed SN Ia `"c"` color key collision, mapped per-population Villar shape keys with positivity bounds, fixed Afterglow/Arnett/Magnetar/ShockCooling/TDE mappings, and implemented two-component SN IIb shock-cooling + Arnett light curves.

### 1.2 `kn-rates` (`3b63e78` -> `01a6989`)

1. **Canonical Criteria & Two-Snapshot Search Bridge (`knrates/criteria.py`, `knrates/notebook.py`, `knrates/macros.py`):**
   - Unified the 10-parameter `FIDUCIAL_CRITERIA` and `band_wls_rates` with `real-ztf-search`, added auto-discovery of `knsearch_results_latest.zip` (`eps_pipe`), and added `knrates.macros` to emit `paper/numbers.tex` and `paper/numbers_paper2.tex` directly from snapshots.
2. **Pure Fade-Only Parity (`knrates/ensembles.py`):**
   - `resolve_survey_sim_min_rise_rate` normalizes `min_rise_rate <= 0` to `99.0` across Suites 01, 03, 07, and 08 whenever `require_fast_transient=True`, disabling `survey-sim`'s legacy `min_rise_rate=0.0` OR-rise branch that accepted rising non-fading transients.
3. **Suite 08 Matched-Exposure 5-Tier Ensembles (`analysis_suites/08_matched_ensembles/`):**
   - Evaluates `Bu2026_Polar`, `Bu2026_Isotropic`, `AT2017gfo_Posterior_Polar`, `AT2017gfo_Posterior_Isotropic`, and `BNS_NR_Population` (`200 × 500k = 10^8` injections per tier) against the exact searched ZTF monthly HDF5 logs exported by `real-ztf-search` (`/scratch.global/barna314/real-ztf-search/runs/full_aux_p123_20261126/ztf_boom_searched`, 97 months across programs 1–3).
4. **Companion Paper II Suite 09 (`analysis_suites/09_imposter_contamination/`):**
   - Quantifies noisy-vs.-noiseless WLS slope bias (`Study 9A`) and 8-class extragalactic contaminant yields & color-gate Completeness–Purity Pareto frontiers (`Study 9B`).

---

## 2. Formulated Impact on Rate & Contamination Results

1. **Paper I Kilonova $\langle VT \rangle$ and $\mathcal{R}_{95}$ Shifts (Cumulative Reduction in $\langle VT \rangle$, Increase in $\mathcal{R}_{95}$):**
   - **Exact 64-quadrant footprint + inter-CCD gaps (`PR #25`):** Active focal-plane fill factor is smaller than a circular disk of equivalent outer radius, and per-quadrant `diffmaglim` removes the positive bias from using a single exposure-median depth.
   - **Planck MW + host-galaxy dust (`PR #26`):** Dimming at low-to-intermediate $|b|$ ($|b| \ge 15^\circ$) and host extinction compress the recovery horizon $d_{L,99}$, reducing $\langle VT \rangle \propto d_L^3$.
   - **Removing double-$(1+z)$ dilation in `FiestaKNModel` (`PR #26`):** Eliminates artificial time stretching in the observer frame (previously slowing apparent fade rates at $z \sim 0.05$–$0.10$, helping marginal detections pass or fail `min_fade_rate >= 0.3`).
   - **Pure-fade parity (`min_rise_rate = 99.0`):** Removes the ~2–3% rising-transient leakage present in old Suites 01/07.
   - **In-engine sky-flux noise (`PR #27`, `noiseless=False`):** Previous Suite 01/07/08 runs evaluated noiseless `model_mags`; noise scatter both drops borderline peaks and scatters WLS fade slopes below `0.3 mag/day`, lowering $\langle VT \rangle$ by ~9–14% (and closing the ~10% Suite 01 vs. Suite 02 fiducial gap!).
   - **Searched-exposure footprint (Suite 08):** Restricts ZTF observations to the 50,162,761 quadrant rows (`1,324,247` unique exposures) actually present in the searched local BOOM archive.
2. **Companion Paper II Imposter Yields (`Study 9B`):**
   - Old Suite 09 ran prior to PRs `#25`–`#30` (when `SNIa` had to avoid the Bazin `"c"` bug via `ParametricModel("villar")`, `ParametricModel` lacked fixed TDE/SNIIb/ShockCooling/Villar calibrations, and `FiestaKNModel`/surveys lacked MW/host dust and 64-quadrant footprints). Re-running Suite 09 against the fixed engine and searched ZTF exposures produces consistent completeness–purity frontiers on the exact same physical footing as Paper I.

---

## 3. Rerun & Verification Architecture on MSI Agate

1. **Empirical Resource Rightsizing (from `telemetry/job_resource_registry.csv`):**
   - Suite 01 (`kn_rate_limits_1M_ensemble`, $N=890$): median RSS `20.25 GB`, max `38.30 GB`; median walltime `118.5 s`, max `942 s` -> rightsize from `128 GB / 4 h` to `64 GB / 1.5 h`, `%100` concurrency cap.
   - Suite 07 (`kn_gw170817_fixed_ensemble`, $N=400$): median RSS `23.47 GB`, max `28.05 GB`; median `114.5 s`, max `370 s` -> rightsize from `128 GB / 4 h` to `64 GB / 1.5 h`, `%100` concurrency cap.
   - Suite 02 candidates (`kn_crit_cand`, $N=917$): median RSS `19.00 GB`, max `28.13 GB`; median `95 s`, max `606 s` -> `64 GB / 1.5 h`, `FORCE_RERUN=1`, `%100` cap for 100-sample ensemble.
   - Suite 03 (`kn_prior_vs_at2017gfo`, $N=8$): median RSS `35.92 GB`, max `39.56 GB`; median `1996.5 s`, max `12557 s` (`3.49 h`) -> rightsize from `256 GB / 12 h` to `64 GB / 4 h`.
   - Suite 08 (`kn_s08_matched`): `32 GB / 4 CPUs / 2 h` with `%100` cap (`200 × 500k` per tier).
   - Suite 09 (`kn_s09_imposters`): `64 GB / 8 CPUs / 3 h` with `--exposure-dir` pointing to `ztf_boom_searched`.
2. **Cache-Warming Preflight (`scripts/00_preflight_cache_and_ablation.sh`):**
   - Runs single-task before any Slurm array so `ZtfBoomLoader::save_cache` builds `boom_cache_v2_n97_*.bin` atomically without multi-writer race conditions, checks post-fix RSS, generates `results/model_lightcurves/`, and outputs a 4-stage factor ablation table (`results/preflight_benchmark_20261208/`).
3. **Autonomous Finalizer (`scripts/finalize_fixed_rerun.sh`):**
   - Chained with `afterany` on all suite aggregators/arrays, updates telemetry, audits file counts and missing array indices into `results/rerun_completion_report.json`, rebuilds `snapshots/knrates_results_latest.zip`, regenerates `paper/numbers*.tex`, and executes all notebooks headlessly.
