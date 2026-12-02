"""Analytical unit tests for knrates.stats, knrates.analysis, and knrates.literature."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from knrates import analysis as A
from knrates import literature as L
from knrates import stats as S


def _poisson_cdf(n_obs: int, mu: float) -> float:
    return math.exp(-mu) * sum((mu ** k) / math.factorial(k) for k in range(n_obs + 1))


def test_poisson_factor_and_rate_upper_limit_exact_identities() -> None:
    with pytest.raises(ValueError, match="cl"):
        S.poisson_factor(0.0)
    with pytest.raises(ValueError, match="cl"):
        S.poisson_factor(1.0)
    with pytest.raises(ValueError, match="cl"):
        S.poisson_factor(float("nan"))
    for bad_n in (-1, 1.5, True, False, np.bool_(True), np.bool_(False), np.array(True, dtype=object)):
        with pytest.raises(ValueError, match="n_obs"):
            S.poisson_factor(0.95, n_obs=bad_n)
    for bad_cl in (True, False, np.bool_(True), np.bool_(False), np.array(True, dtype=object), np.array(False, dtype=object)):
        with pytest.raises(ValueError, match="cl"):
            S.poisson_factor(bad_cl, n_obs=0)
    for bad_eps in (
        0.0, -0.2, 1.01, float("nan"), float("inf"),
        True, False, np.bool_(True), np.bool_(False),
        np.array(True, dtype=object), np.array(False, dtype=object),
    ):
        with pytest.raises(ValueError, match="eps_pipe"):
            S.validate_eps_pipe(bad_eps)
    for bad_err in (
        -0.1, float("nan"), float("inf"),
        True, False, np.bool_(True), np.bool_(False),
        np.array(True, dtype=object), np.array(False, dtype=object),
    ):
        with pytest.raises(ValueError, match="eps_pipe_err"):
            S.validate_eps_pipe_err(bad_err)
    with pytest.raises(ValueError, match="eps_pipe"):
        S.rate_upper_limit(0.01, eps_pipe=np.array(True, dtype=object))

    for cl in (0.90, 0.95, 0.99):
        prev_mu = 0.0
        for n_obs in (0, 1, 3, 7):
            mu = S.poisson_factor(cl=cl, n_obs=n_obs)
            assert mu > prev_mu
            prev_mu = mu
            assert _poisson_cdf(n_obs, mu) == pytest.approx(1.0 - cl, abs=1e-11)

    arr = S.rate_upper_limit([0.0, -1.0, float("nan"), float("inf"), 2.0], cl=0.95, n_obs=0, eps_pipe=0.5)
    assert np.all(np.isnan(arr[:4]))
    assert arr[4] == pytest.approx(-math.log(0.05) / (2.0 * 0.5), rel=1e-12)
    assert math.isnan(S.rate_upper_limit(0.0))
    assert math.isnan(S.rate_upper_limit(float("inf")))
    assert S.rate_upper_limit(2.0, n_obs=2, eps_pipe=0.8) == pytest.approx(
        S.poisson_factor(0.95, n_obs=2) / (2.0 * 0.8), rel=1e-12
    )


def test_clopper_pearson_binned_efficiency_and_hypergeom_subsampling() -> None:
    lo0, hi0 = S.clopper_pearson(0, 10, cl=0.6827)
    assert lo0 == 0.0
    assert (1.0 - hi0) ** 10 == pytest.approx((1.0 - 0.6827) / 2.0, abs=1e-11)

    lon, hin = S.clopper_pearson(10, 10, cl=0.6827)
    assert hin == 1.0
    assert lon ** 10 == pytest.approx((1.0 - 0.6827) / 2.0, abs=1e-11)

    lo2, hi2 = S.clopper_pearson(2, 5, cl=0.90)
    tail_lo = sum(math.comb(5, j) * (lo2 ** j) * ((1.0 - lo2) ** (5 - j)) for j in range(2, 6))
    tail_hi = sum(math.comb(5, j) * (hi2 ** j) * ((1.0 - hi2) ** (5 - j)) for j in range(0, 3))
    assert tail_lo == pytest.approx(0.05, abs=1e-11)
    assert tail_hi == pytest.approx(0.05, abs=1e-11)

    df_eff = S.binned_efficiency([0.1, 0.2, 0.8], np.array([0.0, 0.5, 1.0]), np.array([10, 5]))
    assert list(df_eff["n_detected"]) == [2, 1]
    assert list(df_eff["efficiency"]) == pytest.approx([0.2, 0.2])

    with pytest.raises(ValueError, match="n_sub"):
        S.hypergeom_subsample_counts(3, 10, 11, size=5)
    draws = S.hypergeom_subsample_counts(40, 100, 25, size=5000, rng=np.random.default_rng(42))
    assert draws.min() >= 0 and draws.max() <= 25
    assert draws.mean() == pytest.approx(10.0, abs=0.15)


def test_pooled_vt_weights_by_n_simulated_and_matches_running_limit() -> None:
    runs = pd.DataFrame({
        "model": ["M1", "M1", "M2"],
        "task_id": ["000", "001", "000"],
        "n_simulated": [1000, 3000, 2000],
        "n_detected": [10, 90, 20],
        "vt_gpc3_yr": [0.01, 0.03, 0.02],
        "z_max": [0.2, 0.2, 0.2],
        "survey_duration_years": [7.5, 7.5, 7.5],
        "survey_omega_sr": [7.0, 7.0, 7.0],
    })
    p = S.pooled_vt(runs[runs["model"] == "M1"])
    # Injection-weighted mean: (1000*0.01 + 3000*0.03) / 4000 = 0.025 (unweighted would be 0.020)
    assert p["vt"] == pytest.approx(0.025, rel=1e-12)
    assert p["efficiency"] == pytest.approx(100 / 4000, rel=1e-12)

    hl = A.headline_limits(runs, models=["M2", "M1"])
    assert list(hl["model"]) == ["M2", "M1"]
    m1_hl = hl[hl["model"] == "M1"].iloc[0]
    assert m1_hl["vt_gpc3_yr"] == pytest.approx(0.025, rel=1e-12)

    rpl = A.running_pooled_limit(runs, "M1")
    assert rpl.iloc[-1]["vt"] == pytest.approx(m1_hl["vt_gpc3_yr"], rel=1e-12)
    assert rpl.iloc[-1]["r95"] == pytest.approx(m1_hl["r95"], rel=1e-12)


def test_cosmology_distances_and_inclination_bin_conservation() -> None:
    assert A.comoving_distance_mpc(0.0)[0] == pytest.approx(0.0, abs=1e-12)
    # Hubble law at z = 1e-4: d_C -> c * z / H0
    z_small = 1e-4
    dc_small = A.comoving_distance_mpc(z_small)[0]
    assert dc_small == pytest.approx(299792.458 * z_small / A.H0_SURVEY_SIM, rel=2e-4)

    zs = np.array([0.05, 0.10, 0.25])
    dc = A.comoving_distance_mpc(zs)
    dl = A.luminosity_distance_mpc(zs)
    vc = A.comoving_volume_gpc3(zs)
    np.testing.assert_allclose(dl, (1.0 + zs) * dc, rtol=1e-12)
    assert np.all(np.diff(vc) > 0)

    # Conservation identity: integral_0^1 VT(cos iota) d(cos iota) == VT_iso
    rng = np.random.default_rng(7)
    cos_det = rng.beta(2.5, 1.0, size=200)  # polar-enhanced detections in [0, 1]
    sources = pd.DataFrame({
        "model": ["Iso"] * 200,
        "task_id": ["000"] * 100 + ["001"] * 100,
        "inclination_rad": np.arccos(cos_det),
    })
    runs = pd.DataFrame({
        "model": ["Iso", "Iso", "Fixed"],
        "task_id": ["000", "001", "000"],
        "n_simulated": [5000, 5000, 5000],
        "n_detected": [100, 100, 145],
        "vt_gpc3_yr": [0.020, 0.020, 0.029],
        "z_max": [0.2, 0.2, 0.2],
        "survey_duration_years": [7.5, 7.5, 7.5],
        "survey_omega_sr": [7.0, 7.0, 7.0],
    })
    inc = A.inclination_efficiency(sources, runs, "Iso", n_bins=5)
    lim = A.headline_limits(runs).set_index("model")
    chk = A.inclination_crosscheck(inc, lim, "Iso", "Fixed", iota_rad=0.45)
    assert chk["vt_iso_from_bins"] == pytest.approx(chk["vt_iso_pooled"], rel=1e-11)

    # Monthly VT partition sums exactly to total VT
    tm = pd.DataFrame({
        "model": ["Iso", "Iso", "Iso"],
        "month": ["2019-01", "2019-06", "2021-03"],
        "n_detected": [50, 70, 80],
    })
    by_ep = A.vt_by_epoch(tm, runs, "Iso")
    assert by_ep["vt_cumulative"].iloc[-1] == pytest.approx(0.020, rel=1e-12)
    win = A.vt_in_window(tm, runs, "Iso", "2019-01", "2019-12")
    assert win["vt"] == pytest.approx(0.020 * (120 / 200), rel=1e-12)


def test_literature_lookup_aliases_and_validation() -> None:
    r_new = L.lookup("andreoni2020_gw170817")
    r_old = L.lookup("andreoni20_gw170817")
    assert r_new == r_old
    assert r_new["limit"] == 1775.0

    sel = L.select(["gwtc4", "gwtc3_bns_rate"], kind="gw_rates")
    assert [x["key"] for x in sel] == ["gwtc4_bns_rate", "gwtc3_bns_rate"]
    assert "Gpc^-3 yr^-1" in L.describe("andreoni2020_gw170817")
    assert "BNS merger rate" in L.describe("gwtc4_bns_rate")

    with pytest.raises(KeyError):
        L.lookup("nonexistent_paper_2099")
    with pytest.raises(KeyError):
        L.select(["andreoni2020_gw170817"], kind="gw_rates")


def test_stats_and_analysis_edge_cases_and_eps_pipe_threading() -> None:
    # Clopper-Pearson validation (including np.bool_ rejection)
    for bad_args in (
        (-1, 10), (11, 10), (0, 0), (True, 10), (1, 10, 1.5),
        (np.bool_(True), 10), (1, np.bool_(True)), (1, 10, np.bool_(True)), (1, 10, np.bool_(False)),
        (np.array(True, dtype=object), 10), (1, np.array(True, dtype=object)), (1, 10, np.array(True, dtype=object)),
    ):
        with pytest.raises(ValueError):
            S.clopper_pearson(*bad_args)

    # binned_efficiency with empty n=0 bin
    df_eff = S.binned_efficiency([0.1], np.array([0.0, 0.5, 1.0]), np.array([10, 0]))
    assert df_eff.loc[1, "n_injected"] == 0
    assert math.isnan(df_eff.loc[1, "efficiency"])
    assert math.isnan(df_eff.loc[1, "eff_lo"])

    # hypergeom edge cases: k=0, k=n, n_sub=n
    assert np.all(S.hypergeom_subsample_counts(0, 10, 5, size=10) == 0)
    assert np.all(S.hypergeom_subsample_counts(10, 10, 5, size=10) == 5)
    assert np.all(S.hypergeom_subsample_counts(7, 10, 10, size=10) == 7)

    # pooled_vt empty / m=1 / n_det=0 / non-finite rows
    empty_p = S.pooled_vt(pd.DataFrame())
    assert empty_p["n_runs"] == 0 and math.isnan(empty_p["vt"])
    one_p = S.pooled_vt(pd.DataFrame({"vt_gpc3_yr": [0.02, np.inf], "n_simulated": [1000, 1000], "n_detected": [0, 5]}))
    assert one_p["n_runs"] == 1
    assert math.isnan(one_p["vt_err_empirical"])
    assert math.isinf(one_p["vt_err_binomial"])

    # summarize_runs empty, single-run binomial fallback, and eps_pipe/n_obs scaling without double multiplication
    empty_s = S.summarize_runs(pd.DataFrame(columns=["model", "vt_gpc3_yr", "n_simulated", "n_detected"]))
    assert empty_s.empty and {"model", "vt_gpc3_yr", "vt_eff_gpc3_yr", "r95"} <= set(empty_s.columns)

    runs = pd.DataFrame({
        "model": ["M1", "M1"],
        "task_id": ["000", "001"],
        "n_simulated": [1000, 1000],
        "n_detected": [10, 30],
        "vt_gpc3_yr": [0.01, 0.03],
        "z_max": [0.15, 0.15],
        "survey_duration_years": [8.0, 8.0],
        "survey_omega_sr": [7.0, 7.0],
    })
    s_obs = S.summarize_runs(runs, eps_pipe=0.5, eps_pipe_err=0.05, n_obs=1).iloc[0]
    assert s_obs["vt_gpc3_yr"] == pytest.approx(0.02)
    assert s_obs["vt_eff_gpc3_yr"] == pytest.approx(0.01)
    assert s_obs["r95"] == pytest.approx(S.poisson_factor(0.95, 1) / 0.01)
    assert s_obs["median_of_run_r95"] >= s_obs["r95"]
    for bad_b in (True, False, np.bool_(True), np.bool_(False), np.array(True, dtype=object), np.array(False, dtype=object)):
        with pytest.raises(ValueError):
            S.summarize_runs(runs, eps_pipe=bad_b)
        with pytest.raises(ValueError):
            S.summarize_runs(runs, eps_pipe_err=bad_b)
        with pytest.raises(ValueError):
            S.summarize_runs(runs, n_obs=bad_b)
        with pytest.raises(ValueError):
            S.summarize_runs(runs, cl=bad_b)

    # Analysis functions: redshift efficiency, cumulative VT, subsampling, distance quantiles, criteria response
    zh = pd.DataFrame({
        "model": ["M1", "M1", "M1"],
        "z_lo": [0.00, 0.05, 0.10],
        "z_hi": [0.05, 0.10, 0.15],
        "n_detected": [10, 20, 10],
    })
    ez = A.efficiency_vs_redshift(zh, runs, "M1")
    assert len(ez) == 3 and ez["n_injected"].sum() == pytest.approx(2000.0, rel=1e-6)
    cv = A.cumulative_vt_vs_redshift(zh, runs, "M1")
    assert cv["vt_fraction_below"].iloc[-1] == pytest.approx(1.0)
    dq = A.distance_quantiles(zh, "M1", q=(0.5, 0.99))
    assert 0.0 < dq["dL50"] < dq["dL99"]
    sc = A.subsampling_convergence(runs, "M1", [200, 2000], n_draws=20)
    assert list(sc["n_injected"]) == [200, 2000]

    # Empty / eps_pipe checks on vt_by_epoch, vt_in_window, andreoni_comparison, criteria_response
    assert A.vt_by_epoch(pd.DataFrame(), runs, "M1").empty
    win_empty = A.vt_in_window(pd.DataFrame(), runs, "M1", "2018-03", "2020-01")
    assert win_empty["n_months"] == 0 and math.isnan(win_empty["r95"])

    s1 = pd.DataFrame({
        "model": ["M1"] * 3,
        "varied": ["min_fade_rate"] * 3,
        "min_fade_rate": [0.1, 0.3, 0.5],
        "effective_vt_gpc3_yr": [0.02, 0.01, 0.005],
    })
    fid = pd.DataFrame({"model": ["M1"], "effective_vt_gpc3_yr": [0.01]})
    resp = A.criteria_response(s1, fid, fiducial={"min_fade_rate": 0.3})
    assert resp.iloc[0]["vt_max_over_min"] == pytest.approx(4.0)
    assert resp.iloc[0]["elasticity"] < 0.0
