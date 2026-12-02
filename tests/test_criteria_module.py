"""Unit tests for canonical knrates.criteria module and Suite 02 parity."""
import inspect
import sys
import textwrap
from pathlib import Path

import pytest

from knrates import criteria as krc

REPO_ROOT = Path(__file__).resolve().parents[1]
FILTER_DIR = REPO_ROOT / "analysis_suites" / "02_granular_criteria_sweep"


def test_fast_criteria_filter_reexports_canonical_band_wls_rates():
    sys.path.insert(0, str(FILTER_DIR))
    try:
        import fast_criteria_filter as fcf
    finally:
        sys.path.remove(str(FILTER_DIR))
    assert fcf.band_wls_rates is krc.band_wls_rates
    assert textwrap.dedent(inspect.getsource(fcf.band_wls_rates)) == textwrap.dedent(inspect.getsource(krc.band_wls_rates))


def test_evaluate_known_fading_kilonova():
    pts = [
        (60000.0, 8.0, 19.0, "g"),
        (60001.0, 5.2, 19.8, "g"),
        (60002.0, 3.5, 20.5, "g"),
    ]
    res = krc.evaluate(pts, krc.SUITE02_FIDUCIAL)
    assert res["passes"] is True
    assert res["n_qualifying"] == 3
    assert res["n_primary"] == 2
    assert res["max_fade_rate"] > 0.6


def test_evaluate_rejects_flat_variable():
    pts = [
        (60000.0, 8.0, 19.0, "r"),
        (60002.0, 7.5, 19.05, "r"),
    ]
    res = krc.evaluate(pts, krc.SUITE02_FIDUCIAL)
    assert res["pass_fast"] is False
    assert res["passes"] is False


def test_band_wls_rates_dedup_min_span_multiband_and_ipk_split():
    # Two points within dedup_days=2/24 d flux-average and combine SNR in quadrature
    pts_dedup = [
        (60000.0, 3.0, 20.0, "g"),
        (60000.04, 4.0, 20.0, "g"),  # dt=0.04 d <= 0.0833 d -> single bin (SNR=5.0), span=0 -> rate 0
    ]
    assert krc.band_wls_rates(pts_dedup) == (0.0, 0.0)

    # Same-timestamp points -> den <= 0 -> 0.0
    assert krc.band_wls_rates([(60000.0, 5.0, 19.0, "g"), (60000.0, 5.0, 20.0, "g")]) == (0.0, 0.0)

    # Two points with dt <= min_seg_span (0.01 d) after dedup
    assert krc.band_wls_rates([(60000.0, 5.0, 19.0, "g"), (60000.005, 5.0, 19.5, "g")], dedup_days=0.001) == (0.0, 0.0)

    # Multi-band peak split: g rises at 1.2 mag/d pre-peak and fades at 0.4 mag/d; r fades at 0.9 mag/d
    pts_multi = [
        (60000.0, 10.0, 20.2, "g"),
        (60001.0, 10.0, 19.0, "g"),
        (60002.0, 10.0, 19.4, "g"),
        (60001.0, 10.0, 19.0, "r"),
        (60002.0, 10.0, 19.9, "r"),
    ]
    fade, rise = krc.band_wls_rates(pts_multi)
    assert fade == pytest.approx(0.9, abs=1e-6)
    assert rise == pytest.approx(1.2, abs=1e-6)


def test_evaluate_edge_cases_and_eps_boundaries():
    # n_q == 0
    r0 = krc.evaluate([], krc.SUITE02_FIDUCIAL)
    assert r0["n_qualifying"] == 0 and r0["passes"] is False

    # n_q == 1: passes only when min_detections == 1
    one_pt = [(60000.0, 6.0, 19.5, "g")]
    assert krc.evaluate(one_pt, krc.SUITE02_FIDUCIAL)["passes"] is False
    cfg_one = dict(krc.SUITE02_FIDUCIAL, min_detections=1, min_time_separation_hours=0.0, min_fade_rate=0.0, require_fast_transient=False)
    assert krc.evaluate(one_pt, cfg_one)["passes"] is True

    # EPS = 1e-4 boundary on secondary/primary SNR and span
    eps_pts = [
        (60000.0, 5.0 - 0.5 * krc.EPS, 19.0, "g"),
        (60014.0 + 0.5 * krc.EPS, 3.0 - 0.5 * krc.EPS, 24.0, "g"),
    ]
    res_eps = krc.evaluate(eps_pts, krc.SUITE02_FIDUCIAL)
    assert res_eps["pass_n_primary"] is True
    assert res_eps["pass_n_detections"] is True
    assert res_eps["pass_span"] is True

    # Pure-rising curve passes with min_rise_rate=0.5, fails with 99.0, passes with require_fast_transient=False
    rising = [(60000.0, 6.0, 20.5, "r"), (60001.0, 8.0, 19.5, "r")]
    assert krc.passes(rising, dict(krc.SUITE02_FIDUCIAL, min_rise_rate=0.5)) is True
    assert krc.passes(rising, dict(krc.SUITE02_FIDUCIAL, min_rise_rate=99.0)) is False
    assert krc.passes(rising, dict(krc.SUITE02_FIDUCIAL, require_fast_transient=False)) is True

    assert krc.snr_from_mag_err(0.0) == 0.0
    assert krc.snr_from_mag_err(-0.1) == 0.0
    assert krc.snr_from_mag_err(0.1) == pytest.approx(10.8574)


def test_deterministic_on_random_curves():
    import random
    rng = random.Random(42)
    for _ in range(200):
        pts = [(rng.uniform(0, 10), rng.uniform(2, 20), rng.uniform(18, 22), rng.choice("gri"))
               for _ in range(rng.randint(1, 8))]
        r1 = krc.evaluate(pts, krc.SUITE02_FIDUCIAL)
        r2 = krc.evaluate(list(reversed(pts)), krc.SUITE02_FIDUCIAL)
        assert r1 == r2
