#!/usr/bin/env python3
"""Unit tests for Suite 07: Fixed-Parameter GW170817 Kilonova Suite and Suite 01 Comparison."""

import importlib
import importlib.util
import json
import math
from pathlib import Path
import tempfile
import types
import unittest

import numpy as np
import pandas as pd

try:
    import pytest
except ImportError:
    pytest = None

sim_mod = importlib.import_module("analysis_suites.07_gw170817_rate_limits.run_gw170817_simulation")
agg_mod = importlib.import_module("analysis_suites.07_gw170817_rate_limits.aggregate_and_compare_suite01")

GW170817_PARAMETERS = sim_mod.GW170817_PARAMETERS
MODEL_ALIASES = sim_mod.MODEL_ALIASES
canonicalize_model_name = sim_mod.canonicalize_model_name
build_gw170817_population = sim_mod.build_gw170817_population
build_gw170817_lightcurve_model = sim_mod.build_gw170817_lightcurve_model
create_detection_criteria = sim_mod.create_detection_criteria

process_suite07_file = agg_mod.process_suite07_file
perform_comparison = agg_mod.perform_comparison
load_suite01_data = agg_mod.load_suite01_data
generate_markdown_report = agg_mod.generate_markdown_report


def _skip_unless_jax():
    if pytest is not None:
        pytest.importorskip("jax")
    elif importlib.util.find_spec("jax") is None:
        raise unittest.SkipTest("requires jax")


def _jax_mark(fn):
    return pytest.mark.jax(fn) if pytest is not None else fn


class TestSuite07GW170817(unittest.TestCase):
    """Test suite for GW170817 fixed-parameter definitions, criteria parity, and execution."""

    def test_canonical_models_present(self):
        """Ensure all 4 required canonical archetypes exist in definitions."""
        expected = [
            "GW170817_Bu2026_FixedView",
            "GW170817_Bu2026_Isotropic",
            "GW170817_Metzger_Blue",
            "GW170817_Metzger_Mean",
        ]
        for m in expected:
            self.assertIn(m, GW170817_PARAMETERS)
            cfg = GW170817_PARAMETERS[m]
            self.assertIn("model_family", cfg)
            self.assertIn("description", cfg)
            self.assertIn("citations", cfg)
            self.assertTrue(len(cfg["citations"]) > 0)

    def test_gw170817_bu2026_parameters(self):
        """Verify Bu2026 models match literature-accepted GW170817 values."""
        fixed_cfg = GW170817_PARAMETERS["GW170817_Bu2026_FixedView"]
        self.assertEqual(fixed_cfg["model_family"], "Bu2026")
        self.assertAlmostEqual(fixed_cfg["log10_mej_dyn"], -1.80)
        self.assertAlmostEqual(fixed_cfg["v_ej_dyn"], 0.20)
        self.assertAlmostEqual(fixed_cfg["ye_dyn"], 0.15)
        self.assertAlmostEqual(fixed_cfg["log10_mej_wind"], -1.10)
        self.assertAlmostEqual(fixed_cfg["v_ej_wind"], 0.10)
        self.assertAlmostEqual(fixed_cfg["ye_wind"], 0.35)
        self.assertAlmostEqual(fixed_cfg["inclination_em"], 0.45)
        self.assertFalse(fixed_cfg["vary_inclination"])

        iso_cfg = GW170817_PARAMETERS["GW170817_Bu2026_Isotropic"]
        self.assertEqual(iso_cfg["model_family"], "Bu2026")
        self.assertTrue(iso_cfg["vary_inclination"])
        self.assertEqual(iso_cfg["log10_mej_dyn"], fixed_cfg["log10_mej_dyn"])
        self.assertEqual(iso_cfg["log10_mej_wind"], fixed_cfg["log10_mej_wind"])

    def test_gw170817_metzger_parameters(self):
        """Verify Metzger models match literature-accepted values."""
        blue_cfg = GW170817_PARAMETERS["GW170817_Metzger_Blue"]
        self.assertEqual(blue_cfg["model_family"], "Metzger")
        self.assertAlmostEqual(blue_cfg["mej"], 0.020)
        self.assertAlmostEqual(blue_cfg["vej"], 0.25)
        self.assertAlmostEqual(blue_cfg["kappa"], 0.50)

        mean_cfg = GW170817_PARAMETERS["GW170817_Metzger_Mean"]
        self.assertEqual(mean_cfg["model_family"], "Metzger")
        self.assertAlmostEqual(mean_cfg["mej"], 0.040)
        self.assertAlmostEqual(mean_cfg["vej"], 0.15)
        self.assertAlmostEqual(mean_cfg["kappa"], 1.00)

    def test_model_name_canonicalization(self):
        """Test alias and case insensitivity handling."""
        self.assertEqual(canonicalize_model_name("GW170817_Bu2026_FixedView"), "GW170817_Bu2026_FixedView")
        self.assertEqual(canonicalize_model_name("bu2026fixed"), "GW170817_Bu2026_FixedView")
        self.assertEqual(canonicalize_model_name("bu2026vary"), "GW170817_Bu2026_Isotropic")
        self.assertEqual(canonicalize_model_name("metzger_blue"), "GW170817_Metzger_Blue")
        self.assertEqual(canonicalize_model_name("metzgermean"), "GW170817_Metzger_Mean")
        with self.assertRaises(ValueError):
            canonicalize_model_name("invalid_model_xyz")

    def test_population_instantiation(self):
        """Test population class instantiation and exact constructor parameters for each model."""
        import survey_sim
        from unittest import mock

        with (
            mock.patch("survey_sim.FixedMetzgerKilonovaPopulation", wraps=survey_sim.FixedMetzgerKilonovaPopulation) as spy_metz,
            mock.patch("survey_sim.FixedBu2026KilonovaPopulation", wraps=survey_sim.FixedBu2026KilonovaPopulation) as spy_bu,
        ):
            pop_blue = build_gw170817_population("GW170817_Metzger_Blue", rate=1000.0, z_max=0.15)
            self.assertEqual(type(pop_blue).__name__, "FixedMetzgerKilonovaPopulation")
            pop_mean = build_gw170817_population("GW170817_Metzger_Mean", rate=1200.0, z_max=0.20)
            self.assertEqual(type(pop_mean).__name__, "FixedMetzgerKilonovaPopulation")
            pop_fixed = build_gw170817_population("GW170817_Bu2026_FixedView", rate=1000.0, z_max=0.15)
            self.assertEqual(type(pop_fixed).__name__, "FixedBu2026KilonovaPopulation")
            pop_iso = build_gw170817_population("GW170817_Bu2026_Isotropic", rate=1000.0, z_max=0.15)
            self.assertEqual(type(pop_iso).__name__, "FixedBu2026KilonovaPopulation")

            self.assertEqual(spy_metz.call_args_list[0].kwargs, dict(mej=0.020, vej=0.25, kappa=0.50, rate=1000.0, z_max=0.15))
            self.assertEqual(spy_metz.call_args_list[1].kwargs, dict(mej=0.040, vej=0.15, kappa=1.00, rate=1200.0, z_max=0.20))
            self.assertFalse(spy_bu.call_args_list[0].kwargs["vary_inclination"])
            self.assertAlmostEqual(spy_bu.call_args_list[0].kwargs["inclination_em"], 0.45)
            self.assertTrue(spy_bu.call_args_list[1].kwargs["vary_inclination"])

    def test_metzger_lightcurve_model_instantiation(self):
        """Test non-jax Metzger lightcurve model solver builder."""
        m_metz = build_gw170817_lightcurve_model("GW170817_Metzger_Blue")
        self.assertEqual(type(m_metz).__name__, "MetzgerKNModel")

    @_jax_mark
    def test_bu2026_lightcurve_model_instantiation(self):
        """Test FiestaKNModel lightcurve solver builder (requires jax)."""
        _skip_unless_jax()
        m_bu = build_gw170817_lightcurve_model("GW170817_Bu2026_FixedView")
        self.assertEqual(type(m_bu).__name__, "FiestaKNModel")

    def test_create_detection_criteria_fade_only_parity(self):
        """Ensure min_rise_rate <= 0.0 normalizes to 99.0 when fast-transient cut is active."""
        import survey_sim
        from unittest import mock

        base = dict(
            snr_threshold=5.0,
            snr_threshold_secondary=3.0,
            min_detections=2,
            min_detections_primary=1,
            max_timespan_days=14.0,
            min_time_separation_hours=3.0,
            min_fade_rate=0.3,
            min_galactic_lat=15.0,
            require_fast_transient=True,
        )
        with mock.patch("survey_sim.DetectionCriteria", wraps=survey_sim.DetectionCriteria) as spy_det:
            det_default = create_detection_criteria(types.SimpleNamespace(**base))
            det_zero = create_detection_criteria(types.SimpleNamespace(**base, min_rise_rate=0.0))
            det_pos = create_detection_criteria(types.SimpleNamespace(**base, min_rise_rate=0.5))
            det_off = create_detection_criteria(
                types.SimpleNamespace(**{**base, "require_fast_transient": False, "min_rise_rate": 0.0})
            )
            self.assertEqual(type(det_default).__name__, "DetectionCriteria")
            self.assertEqual(type(det_zero).__name__, "DetectionCriteria")
            self.assertEqual(type(det_pos).__name__, "DetectionCriteria")
            self.assertEqual(type(det_off).__name__, "DetectionCriteria")
            self.assertAlmostEqual(spy_det.call_args_list[0].kwargs["min_rise_rate"], 99.0)
            self.assertAlmostEqual(spy_det.call_args_list[1].kwargs["min_rise_rate"], 99.0)
            self.assertAlmostEqual(spy_det.call_args_list[2].kwargs["min_rise_rate"], 0.5)
            self.assertAlmostEqual(spy_det.call_args_list[3].kwargs["min_rise_rate"], 0.0)


class TestSuite07AggregationAndComparison(unittest.TestCase):
    """Test suite for aggregation, Poisson rate limits, and Suite 01 comparisons."""

    def test_process_suite07_file_serialization_and_error_cases(self):
        """Test parsing serialized JSON, metadata skipping, corrupt JSON, and non-positive VT."""
        with tempfile.TemporaryDirectory() as tmpdir:
            d = Path(tmpdir)
            sample_file = d / "ztf_GW170817_Metzger_Blue_1000k_task_0_run_0.json"
            sample_data = {
                "n_simulated": 1000000,
                "n_detected": 13175,
                "rate_summaries": [
                    {
                        "transient_type": "Kilonova",
                        "survey_duration_years": 8.0057,
                        "effective_vt_gpc3_yr": 0.11085,
                        "overall_efficiency": 0.013175,
                    }
                ],
            }
            sample_file.write_text(json.dumps(sample_data))

            rows = process_suite07_file(sample_file)
            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertEqual(row["model"], "GW170817_Metzger_Blue")
            self.assertAlmostEqual(row["effective_vt_gpc3_yr"], 0.11085)
            expected_r95 = -math.log(0.05) / 0.11085
            self.assertAlmostEqual(row["rate_95_upper_limit"], expected_r95, places=3)
            self.assertAlmostEqual(row["rate_95_zero_events"], expected_r95, places=3)

            meta_file = d / "ztf_GW170817_Metzger_Blue_1000k_task_0_run_0.json.metadata.json"
            meta_file.write_text("{}")
            self.assertEqual(process_suite07_file(meta_file), [])

            corrupt = d / "corrupt_GW170817_Metzger_Mean.json"
            corrupt.write_text("{truncated")
            self.assertEqual(process_suite07_file(corrupt), [])

            nonpos = d / "nonpos_GW170817_Metzger_Mean.json"
            nonpos.write_text(json.dumps({"rate_summaries": [{"effective_vt_gpc3_yr": 0.0}, {"effective_vt_gpc3_yr": float("nan")}]}))
            self.assertEqual(process_suite07_file(nonpos), [])

    def test_load_suite01_data_primary_fallback_and_aliases(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            d = Path(tmpdir)
            primary = d / "primary.csv"
            fallback = d / "fallback.csv"
            self.assertTrue(load_suite01_data(primary, fallback).empty)

            pd.DataFrame([
                {"file": "results/ztf_fixed_0.json", "effective_vt_gpc3_yr": 0.015, "rate_95_zero_events": 199.7}
            ]).to_csv(fallback, index=False)
            df_fb = load_suite01_data(primary, fallback)
            self.assertEqual(df_fb["model"].tolist(), ["Bu2026Fixed"])
            self.assertIn("rate_95_upper_limit", df_fb.columns)
            self.assertAlmostEqual(df_fb.loc[0, "rate_95_upper_limit"], 199.7)

            pd.DataFrame([
                {"model": "Bu2026Vary", "effective_vt_gpc3_yr": 0.0045, "rate_95_upper_limit": 664.0}
            ]).to_csv(primary, index=False)
            df_pr = load_suite01_data(primary, fallback)
            self.assertEqual(df_pr["model"].tolist(), ["Bu2026Vary"])
            self.assertIn("rate_95_zero_events", df_pr.columns)

    def test_perform_comparison_math_and_edge_cases(self):
        """Verify mathematical consistency of comparison calculations, stds, and empty inputs."""
        empty_cmp = perform_comparison(pd.DataFrame(), pd.DataFrame())
        self.assertEqual(empty_cmp["pairwise_comparisons"], [])
        self.assertEqual(empty_cmp["viewing_angle_suppression"], {})

        df07 = pd.DataFrame([
            {
                "model": "GW170817_Bu2026_FixedView",
                "effective_vt_gpc3_yr": 0.0170,
                "rate_95_upper_limit": -math.log(0.05) / 0.0170,
                "overall_efficiency": 0.0021,
                "duration_scaled_95": 730.0,
            },
            {
                "model": "GW170817_Bu2026_FixedView",
                "effective_vt_gpc3_yr": 0.0190,
                "rate_95_upper_limit": -math.log(0.05) / 0.0190,
                "overall_efficiency": 0.0023,
                "duration_scaled_95": 670.0,
            },
            {
                "model": "GW170817_Bu2026_Isotropic",
                "effective_vt_gpc3_yr": 0.0030,
                "rate_95_upper_limit": -math.log(0.05) / 0.0030,
                "overall_efficiency": 0.00036,
                "duration_scaled_95": 4200.0,
            },
            {
                "model": "GW170817_Metzger_Blue",
                "effective_vt_gpc3_yr": 0.1100,
                "rate_95_upper_limit": -math.log(0.05) / 0.1100,
                "overall_efficiency": 0.0130,
                "duration_scaled_95": 115.0,
            },
            {
                "model": "GW170817_Metzger_Mean",
                "effective_vt_gpc3_yr": 0.0550,
                "rate_95_upper_limit": -math.log(0.05) / 0.0550,
                "overall_efficiency": 0.0065,
                "duration_scaled_95": 230.0,
            },
        ])

        df01 = pd.DataFrame([
            {
                "model": "Bu2026Fixed",
                "effective_vt_gpc3_yr": 0.0150,
                "rate_95_upper_limit": -math.log(0.05) / 0.0150,
                "overall_efficiency": 0.0018,
            },
            {
                "model": "Bu2026Vary",
                "effective_vt_gpc3_yr": 0.0025,
                "rate_95_upper_limit": -math.log(0.05) / 0.0025,
                "overall_efficiency": 0.0003,
            },
            {
                "model": "Metzger",
                "effective_vt_gpc3_yr": 0.0100,
                "rate_95_upper_limit": -math.log(0.05) / 0.0100,
                "overall_efficiency": 0.0012,
            },
        ])

        metrics = perform_comparison(df07, df01)
        self.assertGreater(metrics["suite07_summary"]["GW170817_Bu2026_FixedView"]["vt_std"], 0.0)
        vas = metrics["viewing_angle_suppression"]
        self.assertAlmostEqual(vas["vt_suppression_factor"], 6.0, places=2)

        pairs = {p["suite07_model"]: p for p in metrics["pairwise_comparisons"]}
        self.assertIn("GW170817_Bu2026_FixedView", pairs)
        self.assertAlmostEqual(pairs["GW170817_Bu2026_FixedView"]["vt_ratio_07_to_01"], 0.0180 / 0.0150, places=3)
        self.assertIn("GW170817_Metzger_Blue", pairs)
        self.assertAlmostEqual(pairs["GW170817_Metzger_Blue"]["vt_ratio_07_to_01"], 0.1100 / 0.0100, places=3)
        self.assertIn("GW170817_Metzger_Mean", pairs)
        self.assertAlmostEqual(pairs["GW170817_Metzger_Mean"]["vt_ratio_07_to_01"], 0.0550 / 0.0100, places=3)

    def test_markdown_report_generation(self):
        """Verify markdown report generation produces valid output."""
        metrics = {
            "suite07_summary": {},
            "suite01_summary": {},
            "pairwise_comparisons": [
                {
                    "suite07_model": "GW170817_Bu2026_FixedView",
                    "suite01_model": "Bu2026Fixed",
                    "description": "Fixed polar viewing comparison",
                    "suite07_vt_gpc3_yr": 0.018,
                    "suite01_vt_gpc3_yr": 0.015,
                    "vt_ratio_07_to_01": 1.2,
                    "suite07_r95": 166.4,
                    "suite01_r95": 199.7,
                    "r95_ratio_07_to_01": 0.833,
                    "r95_percent_diff": -16.7,
                }
            ],
            "viewing_angle_suppression": {
                "fixed_vt": 0.018,
                "isotropic_vt": 0.003,
                "vt_suppression_factor": 6.0,
                "fixed_r95": 166.4,
                "isotropic_r95": 998.6,
                "r95_increase_factor": 6.0,
            },
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            report_file = Path(tmpdir) / "REPORT.md"
            generate_markdown_report(metrics, report_file)
            self.assertTrue(report_file.exists())
            text = report_file.read_text()
            self.assertIn("Suite 07 (GW170817 Fixed)", text)
            self.assertIn("GW170817_Bu2026_FixedView", text)
            self.assertIn("Viewing-Angle Suppression", text)


if __name__ == "__main__":
    unittest.main()
