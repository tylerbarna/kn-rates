"""Unit tests for Companion Paper II imposter contamination, color metrics, Pareto frontier, and literature rates."""
from __future__ import annotations

import math
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from knrates import imposters as IMP
from knrates import literature as L


def test_imposter_rates_table_all_verified_with_ordered_intervals():
    df = L.imposter_rates_table()
    assert len(df) >= 8
    assert set(df["transient_class"]) >= {
        "SNIa", "SNII", "SNIIb", "SNIax", "CSMInteraction", "ShockedCocoon", "FBOT", "TDE"
    }
    for r in df.itertuples(index=False):
        assert r.verified is True
        assert 0.0 < r.low <= r.rate <= r.high
        assert len(str(r.arxiv)) >= 9


def test_lightcurve_color_metrics_distinguishes_reddening_kilonova_from_blue_fbot_and_edge_cases():
    # Kilonova: at t=0, g=19.0, r=19.0 (g-r = 0.0); at t=2.0 d, g=21.2, r=20.4 (g-r = +0.8) -> +0.40 mag/d!
    kn = IMP.lightcurve_color_metrics(
        times=[60000.0, 60000.05, 60002.0, 60002.05],
        mags=[19.0, 19.0, 21.2, 20.4],
        errs=[0.05, 0.05, 0.10, 0.08],
        bands=["ztfg", "ztfr", "g", "r"],
    )
    assert kn["n_gr_pairs"] == 2
    assert kn["initial_g_minus_r"] == pytest.approx(0.0, abs=1e-6)
    assert kn["late_g_minus_r"] == pytest.approx(0.8, abs=1e-6)
    assert kn["color_slope_gr_per_day"] == pytest.approx(0.4, rel=1e-2)

    # FBOT: stays blue (g - r = -0.25 at both epochs) -> slope ~ 0.0 mag/d
    fbot = IMP.lightcurve_color_metrics(
        times=[60000.0, 60000.02, 60002.0, 60002.02],
        mags=[18.5, 18.75, 20.0, 20.25],
        errs=[0.05, 0.05, 0.08, 0.08],
        bands=["g", "r", "g", "r"],
    )
    assert fbot["n_gr_pairs"] == 2
    assert fbot["initial_g_minus_r"] == pytest.approx(-0.25, abs=1e-6)
    assert fbot["color_slope_gr_per_day"] == pytest.approx(0.0, abs=1e-6)

    # Single-band or >0.5 d unpaired detections must return NaN slope cleanly
    unpaired = IMP.lightcurve_color_metrics(
        times=[60000.0, 60003.0],
        mags=[19.0, 20.5],
        errs=[0.05, 0.08],
        bands=["g", "r"],
    )
    assert unpaired["n_gr_pairs"] == 0
    assert math.isnan(unpaired["color_slope_gr_per_day"])

    # Edge cases: empty band string, non-finite values, err<=0, snr<snr_min, baseline < min_baseline_days, greedy 1-to-1 pairing
    edge = IMP.lightcurve_color_metrics(
        times=[60000.0, 60000.01, 60000.02, 60000.1, 60000.12, 60000.2],
        mags=[19.0, np.nan, 19.2, 19.5, 19.3, 19.4],
        errs=[0.05, 0.05, -0.1, 0.5, 0.05, 0.05],
        bands=["", "g", "g", "r", "g", "r"],
        snr_min=3.0,
        min_baseline_days=0.4,
    )
    assert edge["n_gr_pairs"] == 1
    assert math.isnan(edge["color_slope_gr_per_day"])


def test_pareto_optimal_mask_identifies_exact_frontier():
    comp = np.array([1.0, 0.8, 0.5, 0.7, 0.8, np.nan])
    pur = np.array([0.2, 0.6, 0.9, 0.5, 0.2, 0.99])
    mask = IMP.pareto_optimal_mask(comp, pur)
    assert mask.tolist() == [True, True, True, False, False, False]

    # Empty, all-NaN, and duplicate points
    assert IMP.pareto_optimal_mask(np.array([]), np.array([])).tolist() == []
    assert IMP.pareto_optimal_mask(np.array([np.nan, np.inf]), np.array([0.5, 0.5])).tolist() == [False, False]
    assert IMP.pareto_optimal_mask(np.array([0.8, 0.8]), np.array([0.6, 0.6])).tolist() == [True, True]


def test_evaluate_contamination_table_propagates_rates_and_purity_bounds():
    vt = pd.DataFrame([
        {"regime": "Fiducial", "transient_class": "Bu2026Vary", "model_variant": "fiesta", "color_gate": "none", "vt_gpc3_yr": 0.004},
        {"regime": "Fiducial", "transient_class": "SNIIb", "model_variant": "fiesta", "color_gate": "none", "vt_gpc3_yr": 0.001},
        {"regime": "Fiducial", "transient_class": "FBOT", "model_variant": "fiesta", "color_gate": "none", "vt_gpc3_yr": 0.005},
        {"regime": "Fiducial", "transient_class": "UnknownExotic", "model_variant": "fiesta", "color_gate": "none", "vt_gpc3_yr": 99.0},
        {"regime": "Strict", "transient_class": "Bu2026Vary", "model_variant": "fiesta", "color_gate": "red", "vt_gpc3_yr": 0.003},
        {"regime": "Strict", "transient_class": "SNIIb", "model_variant": "fiesta", "color_gate": "red", "vt_gpc3_yr": 0.00005},
        {"regime": "Strict", "transient_class": "FBOT", "model_variant": "fiesta", "color_gate": "red", "vt_gpc3_yr": 0.0001},
    ])
    out = IMP.evaluate_contamination_table(vt, signal_model="Bu2026Vary", signal_rate_gpc3_yr=100.0)
    assert len(out) == 2

    fid = out.iloc[0]
    assert fid["n_signal_expected"] == pytest.approx(0.4)
    assert fid["n_imposters_expected"] == pytest.approx(7.2)
    assert fid["dominant_imposter"] == "SNIIb"
    assert fid["purity"] == pytest.approx(0.4 / 7.6)
    assert fid["purity_lo"] < fid["purity"] < fid["purity_hi"]
    assert bool(fid["pareto_optimal"]) is True
    assert bool(out.iloc[1]["pareto_optimal"]) is True

    # Edge cases: empty signal_model -> empty DF; signal_rate=0 -> inf ratio; missing color_gate defaults to "none"
    assert IMP.evaluate_contamination_table(vt, signal_model="MissingSignal").empty
    vt_nogate = pd.DataFrame([
        {"regime": "Loose", "transient_class": "Bu2026Vary", "model_variant": "fiesta", "vt_gpc3_yr": 0.0},
        {"regime": "Loose", "transient_class": "SNIIb", "model_variant": "fiesta", "vt_gpc3_yr": 0.001},
    ])
    zout = IMP.evaluate_contamination_table(vt_nogate, signal_model="Bu2026Vary", signal_rate_gpc3_yr=0.0).iloc[0]
    assert zout["color_gate"] == "none"
    assert math.isinf(zout["imposter_to_signal_ratio"])
    assert math.isnan(zout["completeness_vs_fiducial"])


def test_paper2_macros_and_suite09_figures_render_with_deterministic_fixture(tmp_path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from knrates import figures as F
    from knrates import macros as M

    s09_dir = tmp_path / "suite09"
    s09_dir.mkdir()
    df9a = pd.DataFrame([
        {"model": "Bu2026Fixed", "regime": "No_Fade", "noisy_over_noiseless_ratio": 1.01, "engine_direct_noiseless_n": 100, "n_pass_noiseless": 100, "n_pass_noisy": 101, "noisy_minus_noiseless_pct": 1.0},
        {"model": "Bu2026Fixed", "regime": "Fiducial_PureFade", "noisy_over_noiseless_ratio": 0.99, "engine_direct_noiseless_n": 100, "n_pass_noiseless": 100, "n_pass_noisy": 99, "noisy_minus_noiseless_pct": -1.0},
        {"model": "Bu2026Fixed", "regime": "Fiducial_Rise0_Suite01", "noisy_over_noiseless_ratio": 1.02, "engine_direct_noiseless_n": 103, "n_pass_noiseless": 100, "n_pass_noisy": 102, "noisy_minus_noiseless_pct": 2.0},
        {"model": "Bu2026Vary", "regime": "No_Fade", "noisy_over_noiseless_ratio": 1.00, "engine_direct_noiseless_n": 50, "n_pass_noiseless": 50, "n_pass_noisy": 50, "noisy_minus_noiseless_pct": 0.0},
        {"model": "Bu2026Vary", "regime": "Fiducial_PureFade", "noisy_over_noiseless_ratio": 0.98, "engine_direct_noiseless_n": 50, "n_pass_noiseless": 50, "n_pass_noisy": 49, "noisy_minus_noiseless_pct": -2.0},
        {"model": "Bu2026Vary", "regime": "Fiducial_Rise0_Suite01", "noisy_over_noiseless_ratio": 1.01, "engine_direct_noiseless_n": 51, "n_pass_noiseless": 50, "n_pass_noisy": 51, "noisy_minus_noiseless_pct": 1.0},
    ])
    fr = pd.DataFrame([
        {"signal_model": "Bu2026Vary", "model_variant": "hybrid_fiesta", "regime": "Loose_NoFade", "color_gate": "none", "n_signal_expected": 0.6, "n_imposters_expected": 5000.0, "n_imposters_lo": 3000.0, "n_imposters_hi": 8000.0, "n_SNIIb": 3000.0, "n_FBOT": 200.0, "dominant_imposter": "SNIIb", "purity": 0.00012, "completeness_vs_fiducial": 1.2, "pareto_optimal": False},
        {"signal_model": "Bu2026Vary", "model_variant": "hybrid_fiesta", "regime": "Fiducial", "color_gate": "none", "n_signal_expected": 0.45, "n_imposters_expected": 1000.0, "n_imposters_lo": 600.0, "n_imposters_hi": 1600.0, "n_SNIIb": 700.0, "n_FBOT": 50.0, "dominant_imposter": "SNIIb", "purity": 0.00045, "completeness_vs_fiducial": 1.0, "pareto_optimal": True},
        {"signal_model": "Bu2026Vary", "model_variant": "hybrid_fiesta", "regime": "Fiducial", "color_gate": "require_reddening_015", "n_signal_expected": 0.40, "n_imposters_expected": 100.0, "n_imposters_lo": 60.0, "n_imposters_hi": 160.0, "n_SNIIb": 60.0, "n_FBOT": 5.0, "dominant_imposter": "SNIIb", "purity": 0.0040, "completeness_vs_fiducial": 0.89, "pareto_optimal": True},
        {"signal_model": "Bu2026Vary", "model_variant": "hybrid_fiesta", "regime": "Strict_Fade05", "color_gate": "require_reddening_025", "n_signal_expected": 0.25, "n_imposters_expected": 20.0, "n_imposters_lo": 10.0, "n_imposters_hi": 35.0, "n_SNIIb": 10.0, "n_FBOT": 1.0, "dominant_imposter": "SNIIb", "purity": 0.0123, "completeness_vs_fiducial": 0.56, "pareto_optimal": True},
    ])
    co = pd.DataFrame([
        {"transient_class": "Bu2026Fixed", "engine": "fiesta", "n_with_gr_slope": 50, "median_dgr_dt": 0.35, "p16_dgr_dt": 0.22, "p84_dgr_dt": 0.48},
        {"transient_class": "Bu2026Vary", "engine": "fiesta", "n_with_gr_slope": 40, "median_dgr_dt": 0.31, "p16_dgr_dt": 0.19, "p84_dgr_dt": 0.44},
        {"transient_class": "SNIIb", "engine": "parametric", "n_with_gr_slope": 30, "median_dgr_dt": 0.04, "p16_dgr_dt": 0.01, "p84_dgr_dt": 0.08},
    ])
    df9a.to_csv(s09_dir / "wls_slope_and_rise_systematic.csv", index=False)
    fr.to_csv(s09_dir / "suite09_contamination_frontier.csv", index=False)
    co.to_csv(s09_dir / "suite09_color_summary.csv", index=False)

    out_tex = tmp_path / "numbers_paper2.tex"
    p = M.write_paper2_macros(out_path=out_tex, suite09_dir=s09_dir)
    content = p.read_text(encoding="utf-8")
    assert "\\newcommand{\\GridPointsTotal}{427\\,692}" in content
    assert "\\newcommand{\\SuiteTwoSamplesPerModel}{100}" in content
    assert "\\newcommand{\\RiseZeroLeakPolarPct}{+3.0}" in content
    assert "\\newcommand{\\ImpRedGateReductionPct}{90}" in content
    assert "\\newcommand{\\KNColorSlopePolar}{+0.35}" in content
    assert "\\newcommand{\\ParetoPointCount}{3}" in content

    fig7 = F.wls_slope_systematic(df9a)
    ax7_1, ax7_2 = fig7.axes
    assert len(ax7_1.lines) >= 2
    assert len(ax7_2.patches) == 6
    assert [pt.get_height() for pt in ax7_2.patches] == pytest.approx([1.0, 1.0, 1.03, 1.02, 0.99, 0.98])

    fig8 = F.imposter_frontier_and_colors(fr, co)
    ax8_1, ax8_2, ax8_3 = fig8.axes
    assert ax8_1.get_yscale() == "log"
    assert len(ax8_1.lines) == 4
    np.testing.assert_allclose(np.asarray(ax8_1.lines[0].get_xdata(), dtype=float), [0.0, 1.0])
    np.testing.assert_allclose(np.asarray(ax8_1.lines[0].get_ydata(), dtype=float), [5000.0, 1000.0])
    np.testing.assert_allclose(np.asarray(ax8_1.lines[1].get_ydata(), dtype=float), [3000.0, 600.0])
    np.testing.assert_allclose(np.asarray(ax8_1.lines[2].get_ydata(), dtype=float), [8000.0, 1600.0])
    np.testing.assert_allclose(np.asarray(ax8_1.lines[3].get_xdata(), dtype=float), [0.0, 1.0])
    np.testing.assert_allclose(np.asarray(ax8_1.lines[3].get_ydata(), dtype=float), [0.6, 0.45])

    assert len(ax8_2.lines) == 10
    np.testing.assert_allclose(np.asarray(ax8_2.lines[0].get_xdata(), dtype=float), [0.04])
    np.testing.assert_allclose(np.asarray(ax8_2.lines[0].get_ydata(), dtype=float), [0.0])
    np.testing.assert_allclose(np.asarray(ax8_2.lines[1].get_xdata(), dtype=float), [0.01])
    np.testing.assert_allclose(np.asarray(ax8_2.lines[2].get_xdata(), dtype=float), [0.08])
    np.testing.assert_allclose(np.asarray(ax8_2.lines[3].get_xdata(), dtype=float), [0.31])
    np.testing.assert_allclose(np.asarray(ax8_2.lines[3].get_ydata(), dtype=float), [1.0])
    np.testing.assert_allclose(np.asarray(ax8_2.lines[4].get_xdata(), dtype=float), [0.19])
    np.testing.assert_allclose(np.asarray(ax8_2.lines[5].get_xdata(), dtype=float), [0.44])
    np.testing.assert_allclose(np.asarray(ax8_2.lines[6].get_xdata(), dtype=float), [0.35])
    np.testing.assert_allclose(np.asarray(ax8_2.lines[6].get_ydata(), dtype=float), [2.0])
    np.testing.assert_allclose(np.asarray(ax8_2.lines[7].get_xdata(), dtype=float), [0.22])
    np.testing.assert_allclose(np.asarray(ax8_2.lines[8].get_xdata(), dtype=float), [0.48])
    np.testing.assert_allclose(np.asarray(ax8_2.lines[9].get_xdata(), dtype=float), [0.15, 0.15])

    assert ax8_3.get_yscale() == "log"
    assert len(ax8_3.lines) == 2
    np.testing.assert_allclose(np.asarray(ax8_3.lines[0].get_xdata(), dtype=float), [0.56, 0.89, 1.0])
    np.testing.assert_allclose(np.asarray(ax8_3.lines[0].get_ydata(), dtype=float), [1.23, 0.4, 0.045])
    np.testing.assert_allclose(np.asarray(ax8_3.lines[1].get_xdata(), dtype=float), [1.0, 1.0])
    assert len(ax8_3.collections) == 3
    np.testing.assert_allclose(ax8_3.collections[0].get_offsets(), [[1.2, 0.012], [1.0, 0.045]])
    np.testing.assert_allclose(ax8_3.collections[1].get_offsets(), [[0.89, 0.4]])
    np.testing.assert_allclose(ax8_3.collections[2].get_offsets(), [[0.56, 1.23]])
    plt.close(fig7)
    plt.close(fig8)
