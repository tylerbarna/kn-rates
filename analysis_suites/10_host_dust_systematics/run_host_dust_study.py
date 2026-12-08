#!/usr/bin/env python3
"""Suite 10: Host-galaxy dust extinction systematics study (parallel to zero-dust fiducial).

Evaluates 4 physically motivated truncated-Gaussian host-galaxy A_V priors across
``Bu2026Fixed`` (polar, iota=26 deg) and ``Bu2026Vary`` (isotropic cos iota) with
paired Monte Carlo seeds:
  1. NoHostDust                : (mean=0.00, std=0.00, max=0.0) -- fiducial halo/offset BNS (AT2017gfo)
  2. sGRB_Fong2022             : (mean=0.05, std=0.15, max=1.5) -- empirical sGRB host Av (Fong+2022)
  3. sGRB_DustyTail_Nugent2022 : (mean=0.20, std=0.35, max=2.5) -- star-forming sGRB tail (Nugent+2022)
  4. StarFormingDisk_HighDust  : (mean=0.50, std=0.50, max=3.0) -- disk-embedded merger stress test
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from knrates.ensembles import (  # noqa: E402
    BASELINE_BU2026_EJECTA,
    FADE_ONLY_MIN_RISE_RATE,
    resolve_local_boom_hdf5_paths,
)

HOST_DUST_TIERS: Dict[str, Tuple[float, float, float]] = {
    "NoHostDust": (0.0, 0.0, 0.0),
    "sGRB_Fong2022": (0.05, 0.15, 1.5),
    "sGRB_DustyTail_Nugent2022": (0.20, 0.35, 2.5),
    "StarFormingDisk_HighDust": (0.50, 0.50, 3.0),
}
BASE_MODELS = ("Bu2026Fixed", "Bu2026Vary")


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--base-model", choices=list(BASE_MODELS), default=None,
                    help="Optional base kilonova model (if omitted, decoded from task index).")
    ap.add_argument("--dust-tier", choices=list(HOST_DUST_TIERS), default=None,
                    help="Optional host-galaxy extinction tier (if omitted, decoded from task index).")
    ap.add_argument("--task-index", type=int, default=None,
                    help="0-based task index within [0, n_tasks) per (model, tier) or global Slurm array.")
    ap.add_argument("--n-tasks", type=int, default=20,
                    help="Number of Monte Carlo realizations per (base_model, dust_tier).")
    ap.add_argument("--n-transients", type=int, default=1_000_000,
                    help="Injected kilonovae per task (20 x 1M = 20M per config).")
    ap.add_argument("--base-seed", type=int, default=20261210,
                    help="Shared seed base; paired across all 4 dust tiers for fixed (base_model, draw).")
    ap.add_argument("--rate", type=float, default=1000.0)
    ap.add_argument("--z-max", type=float, default=0.15)
    ap.add_argument("--exposure-dir", type=str, default=None,
                    help="Optional local directory of boom HDF5 files (defaults to generic 8-yr ZTF boom).")
    ap.add_argument("--start", type=str, default="201803")
    ap.add_argument("--end", type=str, default="202603")
    ap.add_argument("--output-dir", type=str, default="results/10_host_dust_systematics")
    ap.add_argument("--no-overwrite", dest="overwrite", action="store_false")
    ap.set_defaults(overwrite=True)
    return ap.parse_args(argv)


def decode_task(args: argparse.Namespace) -> Tuple[str, str, int]:
    """Resolve (base_model, dust_tier, draw_idx) from CLI args or SLURM_ARRAY_TASK_ID."""
    n_t = int(args.n_tasks)
    if args.base_model is not None and args.dust_tier is not None:
        draw = int(args.task_index or 0)
        return args.base_model, args.dust_tier, draw
    raw_tid = args.task_index
    if raw_tid is None:
        env_tid = os.environ.get("SLURM_ARRAY_TASK_ID")
        raw_tid = int(env_tid) if env_tid is not None else 0
    combos = [(m, t) for m in BASE_MODELS for t in HOST_DUST_TIERS]
    combo_idx = raw_tid // n_t
    draw = raw_tid % n_t
    if not (0 <= combo_idx < len(combos)):
        raise ValueError(f"Decoded combo index {combo_idx} out of range for {len(combos)} combinations")
    base_model, dust_tier = combos[combo_idx]
    return base_model, dust_tier, draw


def main(argv=None) -> int:
    args = parse_args(argv)
    base_model, dust_tier, draw_idx = decode_task(args)
    av_mean, av_std, av_max = HOST_DUST_TIERS[dust_tier]

    from survey_sim import (
        DetectionCriteria,
        FixedBu2026KilonovaPopulation,
        SimulationPipeline,
        SurveyStore,
        load_ztf_survey,
    )
    from survey_sim.fiesta_model import FiestaKNModel
    from survey_sim.serialization import save_result

    if args.exposure_dir:
        paths = resolve_local_boom_hdf5_paths(Path(args.exposure_dir), start=args.start, end=args.end)
        survey = SurveyStore.from_ztf_boom(paths, nside=64)
        exp_src = f"local_boom:{Path(args.exposure_dir).name}"
    else:
        survey = load_ztf_survey(start=args.start, end=args.end, nside=64)
        exp_src = "generic_ztf_boom"

    vary_inc = base_model == "Bu2026Vary"
    model_idx = BASE_MODELS.index(base_model)
    # Pair identical Monte Carlo draws across dust tiers for variance-reduced ratios
    seed = int(args.base_seed + model_idx * 1_000_003 + (draw_idx + 1) * 10_007)

    pop_params: Dict[str, Any] = {
        **BASELINE_BU2026_EJECTA,
        "inclination_em": 0.45,
        "vary_inclination": vary_inc,
        "rate": float(args.rate),
        "z_max": float(args.z_max),
        "host_av_mean": av_mean,
        "host_av_std": av_std,
        "host_av_max": av_max,
    }
    pop = FixedBu2026KilonovaPopulation(**pop_params)
    kn_model = FiestaKNModel(survey="ztf")
    crit_dict = {
        "snr_threshold": 5.0,
        "snr_threshold_secondary": 3.0,
        "min_detections": 2,
        "min_detections_primary": 1,
        "max_timespan_days": 14.0,
        "min_time_separation_hours": 3.0,
        "min_rise_rate": FADE_ONLY_MIN_RISE_RATE,
        "min_fade_rate": 0.30,
        "min_galactic_lat": 15.0,
        "require_fast_transient": True,
    }
    det = DetectionCriteria(**crit_dict)

    t0 = time.perf_counter()
    res = SimulationPipeline(
        survey=survey,
        populations=[pop],
        models={"Kilonova": kn_model},
        detection=det,
        n_transients=args.n_transients,
        seed=seed,
    ).run()
    elapsed = time.perf_counter() - t0

    label = f"{base_model}__{dust_tier}"
    out_dir = Path(args.output_dir) / label
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d_%H:%M:%S")
    fname = out_dir / f"ztf_{label}_{args.n_transients // 1000}k_task_{draw_idx:03d}_run_0_{stamp}.json"
    save_result(res, str(fname), overwrite=args.overwrite)

    srcs = res.sources()
    host_avs = [float(getattr(s, "host_extinction_av", 0.0)) for s in srcs]
    mw_avs = [float(getattr(s, "mw_extinction_av", 0.0)) for s in srcs]
    metadata = {
        "suite": "10",
        "model": label,
        "base_model": base_model,
        "dust_tier": dust_tier,
        "model_family": "Bu2026",
        "host_av_mean": av_mean,
        "host_av_std": av_std,
        "host_av_max": av_max,
        "detected_host_av_mean": float(np.mean(host_avs)) if host_avs else 0.0,
        "detected_host_av_median": float(np.median(host_avs)) if host_avs else 0.0,
        "detected_host_av_p90": float(np.percentile(host_avs, 90.0)) if host_avs else 0.0,
        "detected_mw_av_mean": float(np.mean(mw_avs)) if mw_avs else 0.0,
        "exposure_source": exp_src,
        "n_transients": int(args.n_transients),
        "run_index": 0,
        "task_id": f"{draw_idx:03d}",
        "seed": seed,
        "z_max": float(args.z_max),
        "rate": float(args.rate),
        "randomize_params": False,
        "elapsed_seconds": elapsed,
        "parameters": pop_params,
        "detection_criteria": crit_dict,
    }
    Path(f"{fname}.metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    rs = res.rate_summaries[0]
    vt = float(rs.effective_vt_gpc3_yr)
    r95 = -math.log(0.05) / vt if vt > 0 else float("nan")
    print(
        f"[Suite 10] {label:42s} | draw={draw_idx:02d} | det={res.n_detected:,}/{res.n_simulated:,} | "
        f"VT={vt:.5f} | R95={r95:.1f} | <Av_host>={metadata['detected_host_av_mean']:.3f} | {elapsed:.1f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
