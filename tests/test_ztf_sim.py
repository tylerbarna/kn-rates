"""Importability and regression tests for top-level ZTF_sim.py runner."""
from __future__ import annotations

import argparse
import importlib
import importlib.util
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

try:
    import pytest
except ImportError:
    pytest = None

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _require_jax_or_skip():
    if pytest is not None:
        pytest.importorskip("jax")
    elif importlib.util.find_spec("jax") is None:
        raise unittest.SkipTest("requires jax")


class TestZTFSim(unittest.TestCase):
    def test_import_has_zero_cli_fs_env_or_survey_side_effects(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            code = (
                "import os, sys; "
                f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
                "sys.argv = ['pytest', '-k', 'nonexistent_flag']; "
                "import ZTF_sim; "
                "assert not os.path.exists('results'); "
                "assert 'DEBUG_CADENCE' not in os.environ; "
                "assert 'jax' not in sys.modules; "
                "print('OK')"
            )
            proc = subprocess.run(
                [sys.executable, "-c", code],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"stdout={proc.stdout}\nstderr={proc.stderr}")
            self.assertIn("OK", proc.stdout)

    def test_parse_args_and_detection_criteria_rise_rate_normalization(self):
        import survey_sim
        from unittest import mock
        import ZTF_sim

        args = ZTF_sim.parse_args([])
        self.assertEqual(args.model, "Bu2026Fixed")
        self.assertTrue(args.require_fast_transient)
        self.assertEqual(args.min_rise_rate, 0.0)

        cfg = ZTF_sim._detection_criteria_config(args)
        self.assertEqual(cfg["min_rise_rate"], 99.0)

        with mock.patch("survey_sim.DetectionCriteria", wraps=survey_sim.DetectionCriteria) as spy_det:
            det_default = ZTF_sim._make_detection_criteria(**cfg)
            det_zero = ZTF_sim._make_detection_criteria(min_rise_rate=0.0, require_fast_transient=True)
            det_explicit = ZTF_sim._make_detection_criteria(min_rise_rate=0.5, require_fast_transient=True)
            det_disabled = ZTF_sim._make_detection_criteria(min_rise_rate=0.0, require_fast_transient=False)
            self.assertEqual(type(det_default).__name__, "DetectionCriteria")
            self.assertEqual(type(det_zero).__name__, "DetectionCriteria")
            self.assertEqual(type(det_explicit).__name__, "DetectionCriteria")
            self.assertEqual(type(det_disabled).__name__, "DetectionCriteria")
            self.assertAlmostEqual(spy_det.call_args_list[0].kwargs["min_rise_rate"], 99.0)
            self.assertAlmostEqual(spy_det.call_args_list[1].kwargs["min_rise_rate"], 99.0)
            self.assertAlmostEqual(spy_det.call_args_list[2].kwargs["min_rise_rate"], 0.5)
            self.assertAlmostEqual(spy_det.call_args_list[3].kwargs["min_rise_rate"], 0.0)

    def test_parameter_bounds_and_randomization(self):
        import ZTF_sim

        for model_name in ("Bu2026Fixed", "Bu2026Vary", "Metzger"):
            bounds = ZTF_sim._parameter_bounds_for_model(model_name)
            rng = np.random.default_rng(123)
            kw = ZTF_sim._randomize_population_kwargs(model_name, rate=500.0, rng=rng)
            self.assertEqual(kw["rate"], 500.0)
            for k, (lo, hi) in bounds.items():
                self.assertGreaterEqual(kw[k], lo)
                self.assertLessEqual(kw[k], hi)
            if model_name in {"Bu2026Fixed", "Bu2026Vary"}:
                self.assertEqual(kw["vary_inclination"], model_name == "Bu2026Vary")

        with self.assertRaises(ValueError):
            ZTF_sim._parameter_bounds_for_model("InvalidModel")

    def test_build_population_and_metzger_model_without_jax(self):
        import survey_sim
        from unittest import mock
        import ZTF_sim

        with mock.patch("survey_sim.FixedBu2026KilonovaPopulation", wraps=survey_sim.FixedBu2026KilonovaPopulation) as spy_bu:
            pop_fixed = ZTF_sim._build_population("Bu2026Fixed", rate=1000.0)
            pop_dbg = ZTF_sim._build_population("Bu2026Fixed", rate=1000.0, debug_cadence=True)
            self.assertEqual(type(pop_fixed).__name__, "FixedBu2026KilonovaPopulation")
            self.assertEqual(type(pop_dbg).__name__, "FixedBu2026KilonovaPopulation")
            self.assertFalse(spy_bu.call_args_list[0].kwargs["vary_inclination"])
            self.assertAlmostEqual(spy_bu.call_args_list[0].kwargs["z_max"], 0.15)
            self.assertAlmostEqual(spy_bu.call_args_list[1].kwargs["z_max"], 0.05)

        m_metz = ZTF_sim._build_model("Metzger")
        self.assertEqual(type(m_metz).__name__, "MetzgerKNModel")

        with self.assertRaises(ValueError):
            ZTF_sim._build_model("UnknownModel")

    def test_build_bu2026_model_with_jax(self):
        _require_jax_or_skip()
        import ZTF_sim

        m_bu = ZTF_sim._build_model("Bu2026Fixed")
        self.assertEqual(type(m_bu).__name__, "FiestaKNModel")


import tempfile  # noqa: E402

if __name__ == "__main__":
    unittest.main()
