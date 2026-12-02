"""Unit tests for rate limit aggregation and Andreoni (2020) comparison logic."""

import importlib
import importlib.util
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

agg_module = importlib.import_module("analysis_suites.01_large_scale_rate_limits.aggregate_rate_limits")
# Suite 04's script was retired to defunct/superseded_suites/ (its comparison is now done in notebook 04);
# keep testing its helper from there.
_spec = importlib.util.spec_from_file_location(
    "compare_with_andreoni2020",
    Path(__file__).resolve().parents[1] / "defunct" / "superseded_suites" / "04_historical_andreoni_comparison"
    / "compare_with_andreoni2020.py",
)
comp_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(comp_module)
import rate_limit_benchmark


class TestAggregationAndComparison(unittest.TestCase):
    """Test rate limit column harmonization, aggregation, and error handling."""

    def test_extract_model_from_path(self):
        self.assertEqual(agg_module.extract_model_from_path("results/01_large_scale_rate_limits/Metzger/run_0.json"), "Metzger")
        self.assertEqual(agg_module.extract_model_from_path("results/01_large_scale_rate_limits/Bu2026Fixed/run_0.json"), "Bu2026Fixed")
        self.assertEqual(agg_module.extract_model_from_path("results/01_large_scale_rate_limits/Bu2026Vary/run_0.json"), "Bu2026Vary")
        self.assertEqual(agg_module.extract_model_from_path("results/ztf_fixed/run_1.json"), "Bu2026Fixed")
        self.assertEqual(agg_module.extract_model_from_path("results/bu2026_vary/run_1.json"), "Bu2026Vary")
        self.assertEqual(agg_module.extract_model_from_path("results/other/run_1.json"), "Unknown")

    def test_process_file_includes_both_column_aliases(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            sample_file = Path(tmpdir) / "Bu2026Fixed_test.json"
            sample_data = {
                "n_simulated": 1000000,
                "n_detected": 42,
                "rate_summaries": [
                    {
                        "transient_type": "Kilonova",
                        "survey_duration_years": 8.0057,
                        "effective_vt_gpc3_yr": 0.002,
                        "overall_efficiency": 0.00042,
                    }
                ],
            }
            sample_file.write_text(json.dumps(sample_data))

            rows = agg_module.process_file(sample_file)
            self.assertEqual(len(rows), 1)
            row = rows[0]

            expected_r95 = -math.log(0.05) / 0.002
            expected_r90 = -math.log(0.10) / 0.002
            expected_r99 = -math.log(0.01) / 0.002

            self.assertEqual(row["model"], "Bu2026Fixed")
            self.assertAlmostEqual(row["rate_95_upper_limit"], expected_r95, places=4)
            self.assertAlmostEqual(row["rate_95_zero_events"], expected_r95, places=4)
            self.assertAlmostEqual(row["rate_90_upper_limit"], expected_r90, places=4)
            self.assertAlmostEqual(row["rate_90_zero_events"], expected_r90, places=4)
            self.assertAlmostEqual(row["rate_99_upper_limit"], expected_r99, places=4)
            self.assertAlmostEqual(row["rate_99_zero_events"], expected_r99, places=4)
            self.assertEqual(row["duration_scaled_95"], row["rate_95_duration_scaled_1_92yr"])

    def test_process_file_edge_and_error_cases(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            d = Path(tmpdir)
            meta_file = d / "run.json.metadata.json"
            meta_file.write_text("{}")
            self.assertEqual(agg_module.process_file(meta_file), [])

            corrupt = d / "corrupt.json"
            corrupt.write_text("{bad json")
            self.assertEqual(agg_module.process_file(corrupt), [])

            invalid_vt = d / "Bu2026Vary_invalid.json"
            invalid_vt.write_text(json.dumps({
                "n_simulated": 1000,
                "n_detected": 0,
                "rate_summaries": [
                    {"effective_vt_gpc3_yr": 0.0},
                    {"effective_vt_gpc3_yr": -0.1},
                    {"effective_vt_gpc3_yr": float("nan")},
                    {"effective_vt_gpc3_yr": float("inf")},
                ],
            }))
            self.assertEqual(agg_module.process_file(invalid_vt), [])

            list_payload = d / "Metzger_list.json"
            list_payload.write_text(json.dumps([
                {"effective_vt_gpc3_yr": 0.01, "survey_duration_years": 8.0, "n_simulated": 1000, "n_detected": 10}
            ]))
            rows = agg_module.process_file(list_payload)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["model"], "Metzger")

    def test_rate_limit_benchmark_summarize_result_aliases_and_errors(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            d = Path(tmpdir)
            sample_file = d / "test_benchmark.json"
            sample_data = {
                "n_simulated": 1000000,
                "n_detected": 50,
                "rate_summaries": [
                    {
                        "transient_type": "Kilonova",
                        "survey_duration_years": 8.0,
                        "effective_vt_gpc3_yr": 0.005,
                        "overall_efficiency": 0.0005,
                    }
                ],
            }
            sample_file.write_text(json.dumps(sample_data))

            rows = rate_limit_benchmark.summarize_result(sample_file)
            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertEqual(row["rate_95_zero_events"], row["rate_95_upper_limit"])
            self.assertEqual(row["rate_90_zero_events"], row["rate_90_upper_limit"])
            self.assertEqual(row["duration_scaled_95"], row["rate_95_duration_scaled_1_92yr"])

            bad_type = d / "bad_type.json"
            bad_type.write_text(json.dumps(42))
            with self.assertRaises(TypeError):
                rate_limit_benchmark.summarize_result(bad_type)

            bad_vt = d / "bad_vt.json"
            bad_vt.write_text(json.dumps({"rate_summaries": [{"effective_vt_gpc3_yr": 0.0}, {"effective_vt_gpc3_yr": -1.0}]}))
            self.assertEqual(rate_limit_benchmark.summarize_result(bad_vt), [])

    def test_extract_rate_95_with_real_dataframes(self):
        # Case 1: rate_95_upper_limit present (with NaN handling)
        df1 = pd.DataFrame({"rate_95_upper_limit": [1200.0, 1269.0, np.nan]})
        self.assertAlmostEqual(comp_module._extract_rate_95(df1), 1234.5)

        # Case 2: rate_95_zero_events present (precedence over rate_95_upper_limit)
        df2 = pd.DataFrame({"rate_95_zero_events": [500.0, 635.6], "rate_95_upper_limit": [9999.0, 9999.0]})
        self.assertAlmostEqual(comp_module._extract_rate_95(df2), 567.8)

        # Case 3: R_95 and r95 aliases
        df3 = pd.DataFrame({"R_95": [999.0, 1001.0]})
        self.assertAlmostEqual(comp_module._extract_rate_95(df3), 1000.0)
        df3b = pd.DataFrame({"r95": [250.0, 350.0]})
        self.assertAlmostEqual(comp_module._extract_rate_95(df3b), 300.0)

        # Case 4: only effective_vt_gpc3_yr present -> falls back to -ln(0.05)/VT
        vts = np.array([0.002, 0.004])
        df4 = pd.DataFrame({"effective_vt_gpc3_yr": vts})
        expected_vt_r95 = float((-np.log(0.05) / vts).mean())
        self.assertAlmostEqual(comp_module._extract_rate_95(df4), expected_vt_r95)

        # Error cases: empty DF, all-NaN, and zero/non-positive VT
        with self.assertRaises(KeyError):
            comp_module._extract_rate_95(pd.DataFrame())
        with self.assertRaises(KeyError):
            comp_module._extract_rate_95(pd.DataFrame({"rate_95_upper_limit": [np.nan, np.nan]}))
        with self.assertRaises(KeyError):
            comp_module._extract_rate_95(pd.DataFrame({"effective_vt_gpc3_yr": [0.0, 0.002]}))

    def test_load_our_results_and_quantitative_comparison(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            d = Path(tmpdir)
            self.assertTrue(comp_module.load_our_results(d / "missing.csv").empty)

            csv_path = d / "bench.csv"
            pd.DataFrame([
                {"file": "results/ztf_fixed_0.json", "effective_vt_gpc3_yr": 0.015},
                {"file": "results/bu2026_vary_0.json", "effective_vt_gpc3_yr": 0.0045},
            ]).to_csv(csv_path, index=False)

            loaded = comp_module.load_our_results(csv_path)
            self.assertEqual(loaded["model"].tolist(), ["Bu2026Fixed", "Bu2026Vary"])
            self.assertIn("rate_95_zero_events", loaded.columns)
            self.assertIn("rate_95_upper_limit", loaded.columns)
            self.assertAlmostEqual(loaded.loc[0, "rate_95_upper_limit"], -math.log(0.05) / 0.015)

            comp_df = comp_module.generate_quantitative_comparison(loaded)
            self.assertEqual(len(comp_df), 2)
            self.assertAlmostEqual(comp_df.iloc[0]["Our_Raw_R95_Gpc3_yr"], -math.log(0.05) / 0.015)
            self.assertAlmostEqual(comp_df.iloc[1]["Our_Raw_R95_Gpc3_yr"], -math.log(0.05) / 0.0045)


if __name__ == "__main__":
    unittest.main()
