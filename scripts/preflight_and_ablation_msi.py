#!/usr/bin/env python3
"""Preflight cache warmer, memory benchmark, and 4-stage factor ablation on MSI.

1. Loads both generic ``ztf_boom`` and searched ``ztf_boom_searched`` ZTF 8-year
   exposure stores sequentially in a single process so ``survey-sim`` writes its
   ``boom_cache_v3_n*.bin`` binary caches safely without multi-writer races.
2. Runs a controlled-seed (``20261208``) 4-stage ablation for ``Bu2026Fixed`` and
   ``Bu2026Vary`` isolating:
   - ``1_generic_noiseless_rise0``   (exact 64-quadrant footprint + Planck MW/host dust + (1+z) fix)
   - ``2_generic_noiseless_purefade`` (adds ``min_rise_rate=99.0`` pure-fade parity)
   - ``3_generic_noisy_purefade``    (adds in-engine sky-flux noise thresholding = new Suite 01)
   - ``4_searched_noisy_purefade``   (adds searched-exposure HDF5 logs = new Suite 08)
3. Records per-detected-source ``mw_extinction_av``, ``host_extinction_av``, ``z``,
   and ``photometry_mags - model_mags`` noise residuals plus measured peak RSS.
"""
from __future__ import annotations

import argparse
import datetime as dt
import gc
import json
import math
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from knrates.ensembles import (  # noqa: E402
    BASELINE_BU2026_EJECTA,
    FADE_ONLY_MIN_RISE_RATE,
    resolve_local_boom_hdf5_paths,
)


def _peak_rss_gb() -> float:
    """Return process peak RSS in GiB (Linux ru_maxrss is KiB)."""
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (1024.0 * 1024.0)


def _cache_inventory(directory: Path) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    if not directory.is_dir():
        return items
    for p in sorted(directory.glob("boom_cache_v3_*.bin")):
        st = p.stat()
        items.append({"path": str(p), "size_bytes": int(st.st_size), "size_mb": round(st.st_size / (1024.0 * 1024.0), 2)})
    return items


def _call_or_attr(obj: Any, name: str) -> Any:
    val = getattr(obj, name)
    return val() if callable(val) else val


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--exposure-dir",
        type=Path,
        default=Path("/scratch.global/barna314/real-ztf-search/runs/full_aux_p123_20261126/ztf_boom_searched"),
        help="Directory of searched monthly ZTF HDF5 logs from knsearch.exposure_export.",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "results" / "preflight_benchmark_20261208",
        help="Directory for preflight ablation CSVs and metrics JSON.",
    )
    ap.add_argument("--n-transients", type=int, default=200_000, help="Injections per ablation stage/model.")
    ap.add_argument("--seed", type=int, default=20261208, help="Controlled Monte Carlo seed.")
    ap.add_argument("--z-max", type=float, default=0.15, help="Injection redshift horizon.")
    ap.add_argument("--rate", type=float, default=1000.0, help="Fiducial volumetric rate [Gpc^-3 yr^-1].")
    return ap.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    import survey_sim
    from survey_sim import (
        DetectionCriteria,
        FixedBu2026KilonovaPopulation,
        SimulationPipeline,
        SurveyStore,
        load_ztf_survey,
    )
    from survey_sim.fiesta_model import FiestaKNModel

    t0_all = time.perf_counter()

    # 1. Warm generic ztf_boom cache
    t0 = time.perf_counter()
    survey_generic = load_ztf_survey(start="201803", end="202603", nside=64)
    generic_load_s = time.perf_counter() - t0
    print(
        f"[preflight] Generic ZTF loaded: {survey_generic.n_observations:,} obs, "
        f"{survey_generic.duration_years:.4f} yr in {generic_load_s:.1f}s (RSS={_peak_rss_gb():.2f} GiB)",
        flush=True,
    )

    # 2. Warm searched ztf_boom_searched cache
    h5_paths = resolve_local_boom_hdf5_paths(Path(args.exposure_dir), start="201803", end="202603")
    t0 = time.perf_counter()
    survey_searched = SurveyStore.from_ztf_boom(h5_paths, nside=64)
    searched_load_s = time.perf_counter() - t0
    print(
        f"[preflight] Searched ZTF ({len(h5_paths)} files) loaded: {survey_searched.n_observations:,} obs, "
        f"{survey_searched.duration_years:.4f} yr in {searched_load_s:.1f}s (RSS={_peak_rss_gb():.2f} GiB)",
        flush=True,
    )

    kn_model = FiestaKNModel(survey="ztf")

    stages = [
        ("1_generic_noiseless_rise0", "generic_ztf_boom", survey_generic, True, 0.0),
        ("2_generic_noiseless_purefade", "generic_ztf_boom", survey_generic, True, FADE_ONLY_MIN_RISE_RATE),
        ("3_generic_noisy_purefade", "generic_ztf_boom", survey_generic, False, FADE_ONLY_MIN_RISE_RATE),
        ("4_searched_noisy_purefade", "msi_searched_ztf_boom_p123", survey_searched, False, FADE_ONLY_MIN_RISE_RATE),
    ]

    model_specs = [
        ("Bu2026Fixed", 0.45, False),
        ("Bu2026Vary", 0.0, True),
    ]

    ablation_rows: List[Dict[str, Any]] = []
    diag_rows: List[Dict[str, Any]] = []

    for model_name, inc_rad, vary_inc in model_specs:
        pop = FixedBu2026KilonovaPopulation(
            log10_mej_dyn=BASELINE_BU2026_EJECTA["log10_mej_dyn"],
            v_ej_dyn=BASELINE_BU2026_EJECTA["v_ej_dyn"],
            ye_dyn=BASELINE_BU2026_EJECTA["ye_dyn"],
            log10_mej_wind=BASELINE_BU2026_EJECTA["log10_mej_wind"],
            v_ej_wind=BASELINE_BU2026_EJECTA["v_ej_wind"],
            ye_wind=BASELINE_BU2026_EJECTA["ye_wind"],
            inclination_em=inc_rad,
            rate=args.rate,
            z_max=args.z_max,
            vary_inclination=vary_inc,
            host_av_mean=0.0,
            host_av_std=0.0,
            host_av_max=0.0,
        )

        for stage_name, exp_src, survey_obj, is_noiseless, rise_cut in stages:
            det = DetectionCriteria(
                snr_threshold=5.0,
                snr_threshold_secondary=3.0,
                min_detections=2,
                min_detections_primary=1,
                max_timespan_days=14.0,
                min_time_separation_hours=3.0,
                require_fast_transient=True,
                min_rise_rate=rise_cut,
                min_fade_rate=0.30,
                min_galactic_lat=15.0,
                noiseless=is_noiseless,
            )
            t_run = time.perf_counter()
            res = SimulationPipeline(
                survey=survey_obj,
                populations=[pop],
                models={"Kilonova": kn_model},
                detection=det,
                n_transients=args.n_transients,
                seed=args.seed,
            ).run()
            elapsed = time.perf_counter() - t_run

            n_sim = int(res.n_simulated)
            n_det = int(res.n_detected)
            rs = res.rate_summaries[0]
            vt = float(rs.effective_vt_gpc3_yr)
            eff = float(n_det) / max(float(n_sim), 1.0)
            r95 = (-math.log(0.05) / vt) if vt > 0 else float("nan")
            vt_se = (vt / math.sqrt(n_det)) if n_det > 0 else float("nan")

            ablation_rows.append({
                "model": model_name,
                "stage": stage_name,
                "exposure_source": exp_src,
                "noiseless": bool(is_noiseless),
                "min_rise_rate": float(rise_cut),
                "n_simulated": n_sim,
                "n_detected": n_det,
                "efficiency": eff,
                "vt_gpc3_yr": vt,
                "vt_se_mc": vt_se,
                "r95_gpc3_yr": r95,
                "elapsed_seconds": round(elapsed, 2),
                "peak_rss_gb": round(_peak_rss_gb(), 3),
                "seed": args.seed,
                "z_max": args.z_max,
            })

            print(
                f"[ablation] {model_name:11s} | {stage_name:28s} | det={n_det:5d}/{n_sim:,} "
                f"VT={vt:.5f} R95={r95:.1f} ({elapsed:.1f}s, RSS={_peak_rss_gb():.2f} GiB)",
                flush=True,
            )

            if stage_name in ("3_generic_noisy_purefade", "4_searched_noisy_purefade"):
                sources = _call_or_attr(res, "sources")
                mw_avs, host_avs, zs, noise_resids = [], [], [], []
                for s in sources:
                    zs.append(float(s.z))
                    mw_avs.append(float(getattr(s, "mw_extinction_av", float("nan"))))
                    host_avs.append(float(getattr(s, "host_extinction_av", float("nan"))))
                    _, mags, _, _ = _call_or_attr(s, "photometry")
                    mm = getattr(s, "model_mags", None)
                    if mm is not None and len(mm) == len(mags):
                        for m_obs, m_mod in zip(mags, mm):
                            dm = float(m_obs) - float(m_mod)
                            if math.isfinite(dm):
                                noise_resids.append(dm)

                def _q(arr: List[float], q: float) -> float:
                    vals = [x for x in arr if math.isfinite(x)]
                    return float(np.percentile(vals, q)) if vals else float("nan")

                def _mean(arr: List[float]) -> float:
                    vals = [x for x in arr if math.isfinite(x)]
                    return float(np.mean(vals)) if vals else float("nan")

                diag_rows.append({
                    "model": model_name,
                    "stage": stage_name,
                    "n_detected": len(sources),
                    "z_median": _q(zs, 50.0),
                    "z_p90": _q(zs, 90.0),
                    "z_p99": _q(zs, 99.0),
                    "mw_av_mean": _mean(mw_avs),
                    "mw_av_median": _q(mw_avs, 50.0),
                    "mw_av_p90": _q(mw_avs, 90.0),
                    "host_av_mean": _mean(host_avs),
                    "host_av_median": _q(host_avs, 50.0),
                    "host_av_p90": _q(host_avs, 90.0),
                    "n_phot_points": len(noise_resids),
                    "mag_minus_model_median": _q(noise_resids, 50.0),
                    "mag_minus_model_p16": _q(noise_resids, 16.0),
                    "mag_minus_model_p84": _q(noise_resids, 84.0),
                })

            del res
            gc.collect()

    df_abl = pd.DataFrame(ablation_rows)
    df_abl.to_csv(out_dir / "factor_ablation_summary.csv", index=False)

    df_diag = pd.DataFrame(diag_rows)
    df_diag.to_csv(out_dir / "extinction_and_noise_diagnostics.csv", index=False)

    metrics = {
        "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "survey_sim_file": str(getattr(survey_sim, "__file__", "")),
        "default_noiseless_flag": bool(DetectionCriteria().noiseless),
        "n_transients_per_stage": int(args.n_transients),
        "seed": int(args.seed),
        "generic_survey": {
            "n_observations": int(survey_generic.n_observations),
            "duration_years": float(survey_generic.duration_years),
            "load_seconds": round(generic_load_s, 2),
            "v3_caches": _cache_inventory(Path.home() / ".cache" / "survey-sim" / "ztf_boom"),
        },
        "searched_survey": {
            "exposure_dir": str(args.exposure_dir),
            "n_h5_files": len(h5_paths),
            "n_observations": int(survey_searched.n_observations),
            "duration_years": float(survey_searched.duration_years),
            "load_seconds": round(searched_load_s, 2),
            "v3_caches": _cache_inventory(Path(args.exposure_dir)),
        },
        "peak_rss_gb": round(_peak_rss_gb(), 3),
        "total_elapsed_seconds": round(time.perf_counter() - t0_all, 2),
    }
    (out_dir / "preflight_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"[preflight] Complete in {metrics['total_elapsed_seconds']:.1f}s (peak RSS {metrics['peak_rss_gb']:.2f} GiB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
