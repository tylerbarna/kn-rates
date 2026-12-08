"""Unit tests for dynamic pre-vs-post comparison helpers in knrates.comparison."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from knrates import collect as C
from knrates import comparison as CMP


def _write_mock_suite01_run(base: Path, model: str, task_id: int, vt: float, n_det: int, n_sim: int = 1000) -> None:
    d = base / "01_large_scale_rate_limits" / model
    d.mkdir(parents=True, exist_ok=True)
    stem = d / f"ztf_{model}_1k_task_{task_id:03d}_run_0_2026-12-08_00:00:00.json"
    payload = {
        "n_simulated": n_sim,
        "n_detected": n_det,
        "rate_summaries": [{
            "n_simulated": n_sim,
            "n_detected": n_det,
            "overall_efficiency": n_det / n_sim,
            "effective_vt_gpc3_yr": vt,
            "z_max": 0.15,
        }],
        "detected_sources": [
            {
                "z": 0.02 + 0.005 * i,
                "t_exp": 59000.0 + 30.0 * i,
                "true_params": {"inclination_EM": 0.45 if model == "Bu2026Fixed" else 0.7},
                "photometry_times": [59000.5 + 30.0 * i, 59001.5 + 30.0 * i],
                "photometry_mags": [19.0, 19.6],
                "photometry_errs": [0.1, 0.15],
                "photometry_bands": ["g", "r"],
            }
            for i in range(n_det)
        ],
    }
    stem.write_text(json.dumps(payload), encoding="utf-8")
    Path(f"{stem}.metadata.json").write_text(
        json.dumps({"model": model, "task_id": f"{task_id:03d}", "seed": 1000 + task_id, "z_max": 0.15}),
        encoding="utf-8",
    )


def _write_mock_suite09(dir_path: Path, exposure_source: str, scale: float) -> None:
    dir_path.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([
        {
            "exposure_source": exposure_source,
            "model": "Bu2026Fixed",
            "regime": "Fiducial_PureFade",
            "n_simulated": 10000,
            "n_pass_noiseless": int(100 * scale),
            "n_pass_noisy": int(90 * scale),
            "vt_noiseless_gpc3_yr": 0.015 * scale,
            "vt_noisy_gpc3_yr": 0.0135 * scale,
            "noisy_over_noiseless_ratio": 0.90,
            "noisy_minus_noiseless_pct": -10.0,
            "engine_direct_noiseless_n": int(100 * scale),
        }
    ]).to_csv(dir_path / "wls_slope_and_rise_systematic.csv", index=False)
    pd.DataFrame([
        {
            "exposure_source": exposure_source,
            "regime": "Fiducial",
            "color_gate": "none",
            "transient_class": "SNIIb",
            "model_variant": "hybrid_fiesta",
            "engine": "fiesta",
            "n_simulated": 10000,
            "n_detected": int(50 * scale),
            "efficiency": 0.005 * scale,
            "vt_gpc3_yr": 0.02 * scale,
            "vt_err_mc": 0.001,
        }
    ]).to_csv(dir_path / "suite09_vt_by_regime.csv", index=False)
    pd.DataFrame([
        {
            "signal_model": "Bu2026Vary",
            "model_variant": "hybrid_fiesta",
            "regime": "Fiducial",
            "color_gate": "none",
            "n_imposters_expected": 2000.0 * scale,
            "signal_vt_gpc3_yr": 0.004 * scale,
            "purity": 0.0002,
            "completeness_vs_fiducial": 1.0,
            "pareto_optimal": True,
        }
    ]).to_csv(dir_path / "suite09_contamination_frontier.csv", index=False)
    pd.DataFrame([
        {
            "exposure_source": exposure_source,
            "transient_class": "Bu2026Vary",
            "engine": "fiesta",
            "n_simulated": 10000,
            "n_loose": 200,
            "n_fiducial": 100,
            "n_with_gr_slope": 50,
            "median_dgr_dt": 0.9,
            "p16_dgr_dt": 0.4,
            "p84_dgr_dt": 1.3,
            "median_late_gr": 0.8,
        }
    ]).to_csv(dir_path / "suite09_color_summary.csv", index=False)
    (dir_path / "suite09_manifest.json").write_text(
        json.dumps({"exposure_source": exposure_source, "scale_9b": scale}),
        encoding="utf-8",
    )


def test_compare_headline_and_distances_and_suite09(tmp_path: Path):
    old_res = tmp_path / "old_res"
    new_res = tmp_path / "new_res"
    for m, vt_o, vt_n in (("Bu2026Fixed", 0.015, 0.0045), ("Bu2026Vary", 0.0045, 0.0015)):
        for tid in range(3):
            _write_mock_suite01_run(old_res, m, tid, vt_o, n_det=8)
            _write_mock_suite01_run(new_res, m, tid, vt_n, n_det=3)

    old_snap_dir = tmp_path / "old_snap"
    new_snap_dir = tmp_path / "new_snap"
    assert C.main(["--results-dir", str(old_res), "--out-dir", str(old_snap_dir)]) == 0
    assert C.main(["--results-dir", str(new_res), "--out-dir", str(new_snap_dir)]) == 0

    old_snap = CMP.load_snapshot(old_snap_dir / C.LATEST_NAME)
    new_snap = CMP.load_snapshot(new_snap_dir / C.LATEST_NAME)

    hl = CMP.compare_headline_limits(old_snap, new_snap).set_index("model")
    assert np.isclose(hl.loc["Bu2026Fixed", "vt_ratio"], 0.0045 / 0.015)
    assert np.isclose(hl.loc["Bu2026Vary", "r95_ratio"], 0.0045 / 0.0015)

    dist_sum, curves = CMP.compare_distance_horizons(old_snap, new_snap)
    assert len(dist_sum) == 2
    assert {"pre_fix", "post_fix"} <= set(curves["epoch_tag"])

    old_s09 = tmp_path / "s09_old"
    new_s09 = tmp_path / "s09_new"
    _write_mock_suite09(old_s09, "local_mac_generic_ztf_boom_exploratory", 1.0)
    _write_mock_suite09(new_s09, "msi_searched_ztf_boom_p123", 0.4)
    s09_cmp = CMP.compare_suite09_imposters(old_s09, new_s09)
    assert np.isclose(s09_cmp["study9a_diff"].iloc[0]["vt_noisy_gpc3_yr_ratio"], 0.4)
    assert np.isclose(s09_cmp["frontier_diff"].iloc[0]["n_imposters_expected_ratio"], 0.4)


def test_write_snapshot_handles_empty_table(tmp_path: Path):
    dest = tmp_path / "empty_ok.zip"
    tables = {
        "suite01_runs": pd.DataFrame([{"model": "Metzger", "n_detected": 0, "n_simulated": 1000, "vt_gpc3_yr": 0.0}]),
        "suite01_sources": pd.DataFrame(),
    }
    manifest = {"schema_version": 1, "created_utc": "20261208T200000Z"}
    out = C.write_snapshot(tables, manifest, dest)
    assert out.is_file()
    reloaded = CMP.load_snapshot(out)
    assert len(reloaded["suite01_runs"]) == 1
    assert reloaded["suite01_sources"].empty


def test_compare_suite10_host_dust_and_run_counts():
    import math

    old_snap = {}
    empty_df = CMP.compare_suite10_host_dust(None)
    assert empty_df.empty
    assert "r95_inflation_pct" in empty_df.columns

    s10 = pd.DataFrame([
        {
            "model": "Bu2026Fixed_NoHostDust",
            "base_model": "Bu2026Fixed",
            "dust_tier": "NoHostDust",
            "host_av_mean": 0.0,
            "host_av_std": 0.0,
            "host_av_max": 0.0,
            "n_simulated": 100000,
            "n_detected": 50,
            "vt_gpc3_yr": 0.0080,
            "r95": -math.log(0.05) / 0.0080,
        },
        {
            "model": "Bu2026Fixed_sGRB_Fong2022",
            "base_model": "Bu2026Fixed",
            "dust_tier": "sGRB_Fong2022",
            "host_av_mean": 0.25,
            "host_av_std": 0.30,
            "host_av_max": 2.0,
            "n_simulated": 100000,
            "n_detected": 40,
            "vt_gpc3_yr": 0.0064,
            "r95": -math.log(0.05) / 0.0064,
        },
    ])
    new_snap = {"suite10_runs": s10}
    counts = CMP.summarize_suite_run_counts(old_snap, new_snap)
    s10_row = counts[counts["table_key"] == "suite10_runs"]
    assert len(s10_row) == 1
    assert int(s10_row.iloc[0]["new_runs"]) == 2

    res = CMP.compare_suite10_host_dust(new_snap)
    assert len(res) == 2
    dusty = res[res["dust_tier"] == "sGRB_Fong2022"].iloc[0]
    assert np.isclose(float(dusty["vt_ratio_vs_nodust"]), 0.8)
    assert np.isclose(float(dusty["r95_inflation_pct"]), 25.0)
