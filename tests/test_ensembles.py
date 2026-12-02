"""Unit tests for WP-5 matched-exposure kilonova ensembles (knrates.ensembles + collect_suite08)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from knrates import collect as C
from knrates import plotting as P
from knrates import snapshot as S
from knrates.ensembles import (
    BU2026_SURROGATE_BOUNDS,
    EJECTA_KEYS,
    FADE_ONLY_MIN_RISE_RATE,
    MATCHED_FIDUCIAL_CRITERIA,
    SUITE08_TIERS,
    _inv_norm_cdf,
    draw_tier_parameters,
    latin_hypercube_unit,
    load_posterior_samples,
    resolve_local_boom_hdf5_paths,
    summarize_ensemble_tiers,
)
from knrates.stats import poisson_factor


def test_fade_only_parity_constant():
    assert FADE_ONLY_MIN_RISE_RATE == 99.0
    assert MATCHED_FIDUCIAL_CRITERIA["min_rise_rate"] == 99.0
    assert MATCHED_FIDUCIAL_CRITERIA["min_fade_rate"] == pytest.approx(0.30)


def test_latin_hypercube_stratification():
    n_samples, dim = 50, 6
    u1 = latin_hypercube_unit(n_samples, dim, seed=42)
    u2 = latin_hypercube_unit(n_samples, dim, seed=42)
    assert np.array_equal(u1, u2)
    assert u1.shape == (n_samples, dim)
    assert np.all((u1 > 0.0) & (u1 < 1.0))
    # Every 1/N stratum in every coordinate must contain exactly 1 sample
    for j in range(dim):
        strata = np.floor(u1[:, j] * n_samples).astype(int)
        assert sorted(strata.tolist()) == list(range(n_samples))


@pytest.mark.parametrize("tier", SUITE08_TIERS)
def test_draw_tier_parameters_stay_inside_surrogate_box(tier: str):
    draws = [draw_tier_parameters(tier, task_index=i, n_tasks=40, ensemble_seed=12345) for i in range(40)]
    for d in draws:
        for k in EJECTA_KEYS:
            lo, hi = BU2026_SURROGATE_BOUNDS[k]
            assert lo <= d[k] <= hi, f"{tier} {k}={d[k]} outside [{lo}, {hi}]"
        assert 0.0 <= d["inclination_em"] <= math.pi / 2.0
        assert d["z_max"] == pytest.approx(0.15)
        assert d["rate"] == pytest.approx(1000.0)

    if tier in ("Bu2026_Polar", "Bu2026_Isotropic"):
        # Point archetypes are identical across tasks
        assert all(d["log10_mej_dyn"] == draws[0]["log10_mej_dyn"] for d in draws)
        assert draws[0]["vary_inclination"] is (tier == "Bu2026_Isotropic")
    else:
        # Sampled tiers vary smoothly across tasks
        vals = {round(d["log10_mej_dyn"], 6) for d in draws}
        assert len(vals) > 30


def test_external_posterior_chain_loading_and_clipping(tmp_path: Path):
    csv_path = tmp_path / "at2017gfo_chain.csv"
    pd.DataFrame({
        "log10_mej_dyn": [-4.5, -1.75, -0.5],  # out-of-box extremes should clip cleanly
        "v_ej_dyn": [0.05, 0.21, 0.50],
        "ye_dyn": [0.05, 0.18, 0.45],
        "log10_mej_wind": [-3.5, -1.10, -0.1],
        "v_ej_wind": [0.01, 0.10, 0.30],
        "ye_wind": [0.10, 0.34, 0.50],
        "inclination_em": [-0.2, 0.45, 2.0],
    }).to_csv(csv_path, index=False)

    post = load_posterior_samples(csv_path)
    assert len(post) == 3
    for k, (lo, hi) in BU2026_SURROGATE_BOUNDS.items():
        assert post[k].min() >= lo
        assert post[k].max() <= hi
    p = draw_tier_parameters("AT2017gfo_Posterior_Polar", task_index=1, n_tasks=10, posterior_samples=post)
    assert not p["vary_inclination"]
    assert 0.0 <= p["inclination_em"] <= math.pi / 2.0


def test_resolve_local_boom_hdf5_paths(tmp_path: Path):
    for ym in ("201802", "201803", "202012", "202603", "202604"):
        (tmp_path / f"ztf_{ym}.h5").write_bytes(b"stub")
    paths = resolve_local_boom_hdf5_paths(tmp_path, start="201803", end="202603")
    assert [Path(p).name for p in paths] == ["ztf_201803.h5", "ztf_202012.h5", "ztf_202603.h5"]


def test_inv_norm_cdf_matches_erf_in_tails_and_center():
    probs = np.array([1e-8, 1e-4, 0.01, 0.02425, 0.16, 0.5, 0.84, 0.97575, 0.99, 1.0 - 1e-4, 1.0 - 1e-8])
    zs = _inv_norm_cdf(probs)
    recovered = np.array([0.5 * (1.0 + math.erf(float(z) / math.sqrt(2.0))) for z in zs])
    np.testing.assert_allclose(recovered, probs, rtol=1e-8, atol=1e-11)


def test_summarize_ensemble_tiers_marginal_and_quantiles(tmp_path: Path):
    vt_vals = np.linspace(0.002, 0.006, 21)
    df = pd.DataFrame({
        "model": ["AT2017gfo_Posterior_Isotropic"] * len(vt_vals),
        "n_simulated": [500_000] * len(vt_vals),
        "n_detected": [int(round(v * 500_000)) for v in vt_vals],
        "vt_gpc3_yr": vt_vals,
    })
    summ = summarize_ensemble_tiers(df, epsilon_pipe=0.80, n_obs=0)
    assert len(summ) == 1
    row = summ.iloc[0]
    assert row["vt_marginal_gpc3_yr"] == pytest.approx(0.80 * 0.004)
    assert row["vt_p50_gpc3_yr"] == pytest.approx(0.80 * 0.004)
    assert row["vt_p16_gpc3_yr"] < row["vt_p50_gpc3_yr"] < row["vt_p84_gpc3_yr"]
    assert row["r95_p16"] < row["r95_p50"] < row["r95_p84"]
    assert row["r95_marginal"] == pytest.approx(-math.log(0.05) / (0.80 * 0.004), rel=1e-4)

    # Unequal n_simulated weights + n_obs > 0 must weight by n_simulated (NOT unweighted mean 0.006!)
    df_w = pd.DataFrame({
        "model": ["BNS_NR_Population", "BNS_NR_Population"],
        "n_simulated": [100_000, 900_000],
        "n_detected": [100, 180],
        "vt_gpc3_yr": [0.010, 0.002],
    })
    sw = summarize_ensemble_tiers(df_w, epsilon_pipe=0.50, n_obs=2).iloc[0]
    expected_vt = 0.50 * (0.1 * 0.010 + 0.9 * 0.002)  # 0.0014
    assert sw["vt_marginal_gpc3_yr"] == pytest.approx(expected_vt, rel=1e-9)
    assert sw["r95_marginal"] == pytest.approx(poisson_factor(0.95, n_obs=2) / expected_vt, rel=1e-6)

    # Error guards on invalid inputs + boundary/edge coverage (including np.bool_ and 0-d object ndarray)
    for bad_eps in (
        0.0, -0.1, 1.2, float("nan"), float("inf"),
        True, False, np.bool_(True), np.bool_(False),
        np.array(True, dtype=object), np.array(False, dtype=object),
    ):
        with pytest.raises(ValueError):
            summarize_ensemble_tiers(df, epsilon_pipe=bad_eps)
    with pytest.raises(ValueError):
        summarize_ensemble_tiers(df, epsilon_pipe=1.0, n_obs=-1)
    for bad_n in (True, False, np.bool_(True), np.bool_(False), np.array(True, dtype=object)):
        with pytest.raises(ValueError):
            summarize_ensemble_tiers(df, epsilon_pipe=1.0, n_obs=bad_n)
    with pytest.raises(ValueError):
        draw_tier_parameters("UnknownTier")
    with pytest.raises(ValueError):
        draw_tier_parameters("Bu2026_Polar", task_index=5, n_tasks=5)
    with pytest.raises(ValueError):
        latin_hypercube_unit(0, 3, seed=1)
    with pytest.raises(ValueError):
        latin_hypercube_unit(3, 0, seed=1)

    # Boundary epsilon_pipe=1.0, single-run SE fallback, n_detected=0, and empty DataFrame
    summ_one = summarize_ensemble_tiers(df.iloc[:1], epsilon_pipe=1.0, n_obs=0).iloc[0]
    assert summ_one["vt_marginal_gpc3_yr"] == pytest.approx(df.iloc[0]["vt_gpc3_yr"])
    assert summ_one["vt_marginal_se"] == pytest.approx(df.iloc[0]["vt_gpc3_yr"] / math.sqrt(df.iloc[0]["n_detected"]))

    df_zero = pd.DataFrame({"model": ["T0"], "n_simulated": [0], "n_detected": [0], "vt_gpc3_yr": [0.0]})
    sz = summarize_ensemble_tiers(df_zero, epsilon_pipe=1.0).iloc[0]
    assert math.isnan(sz["vt_marginal_gpc3_yr"]) and math.isnan(sz["r95_marginal"])
    assert summarize_ensemble_tiers(pd.DataFrame()).empty

    # BNS_NR_Population obeys tighter NR bounds inside surrogate box
    from knrates.ensembles import BNS_NR_PRIOR_BOUNDS, resolve_survey_sim_min_rise_rate, survey_sim_detection_criteria_kwargs
    nr_draws = [draw_tier_parameters("BNS_NR_Population", task_index=i, n_tasks=15) for i in range(15)]
    for d in nr_draws:
        assert d["ye_dyn"] <= BNS_NR_PRIOR_BOUNDS["ye_dyn"][1] + 1e-12
        assert d["ye_wind"] >= BNS_NR_PRIOR_BOUNDS["ye_wind"][0] - 1e-12

    # resolve_survey_sim_min_rise_rate + survey_sim_detection_criteria_kwargs
    assert resolve_survey_sim_min_rise_rate(0.0, True) == 99.0
    assert resolve_survey_sim_min_rise_rate(-0.5, True) == 99.0
    assert resolve_survey_sim_min_rise_rate(0.5, True) == 0.5
    assert resolve_survey_sim_min_rise_rate(0.0, False) == 0.0
    for bad_rise in (
        True, False, np.bool_(True), np.bool_(False),
        np.array(True, dtype=object), np.array(False, dtype=object),
        float("nan"), float("inf"), -float("inf"),
    ):
        with pytest.raises(ValueError, match="min_rise_rate"):
            resolve_survey_sim_min_rise_rate(bad_rise)
        with pytest.raises(ValueError, match="min_rise_rate"):
            survey_sim_detection_criteria_kwargs({"min_rise_rate": bad_rise}, fade_only=True)
        with pytest.raises(ValueError, match="min_rise_rate"):
            survey_sim_detection_criteria_kwargs({"min_rise_rate": bad_rise}, fade_only=False)
    for bad_sentinel in (
        True, False, np.bool_(True), np.bool_(False),
        np.array(True, dtype=object), float("nan"), float("inf"), -float("inf"),
    ):
        with pytest.raises(ValueError, match="pure_fade_sentinel"):
            resolve_survey_sim_min_rise_rate(0.0, True, pure_fade_sentinel=bad_sentinel)
    kw = survey_sim_detection_criteria_kwargs({"min_rise_rate": 0.0, "require_fast_transient": True})
    assert kw["min_rise_rate"] == 99.0

    # JSON posterior chain formats + missing column error
    json_list = tmp_path / "chain_list.json"
    json_list.write_text(json.dumps([{k: -1.5 if "log10" in k else 0.25 for k in EJECTA_KEYS}]))
    assert len(load_posterior_samples(json_list)) == 1
    json_dict = tmp_path / "chain_dict.json"
    json_dict.write_text(json.dumps({"samples": [{k: -1.5 if "log10" in k else 0.25 for k in EJECTA_KEYS}]}))
    assert len(load_posterior_samples(json_dict)) == 1
    bad_chain = tmp_path / "bad_chain.csv"
    pd.DataFrame({"log10_mej_dyn": [-1.5]}).to_csv(bad_chain, index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        load_posterior_samples(bad_chain)

    # HDF5 prefix ztf_searched_YYYYMM.h5 and error cases
    searched_dir = tmp_path / "searched_h5"
    searched_dir.mkdir()
    (searched_dir / "ztf_searched_201905.h5").write_bytes(b"stub")
    assert [Path(p).name for p in resolve_local_boom_hdf5_paths(searched_dir)] == ["ztf_searched_201905.h5"]
    with pytest.raises(FileNotFoundError):
        resolve_local_boom_hdf5_paths(tmp_path / "does_not_exist")
    with pytest.raises(FileNotFoundError):
        resolve_local_boom_hdf5_paths(searched_dir, start="202501", end="202512")


def test_collect_suite08_and_plotting_styles(tmp_path: Path):
    # Verify plotting styles exist for all 5 Suite 08 tiers
    for tier in SUITE08_TIERS:
        st = P.style(tier)
        assert "color" in st and "label" in st
        assert tier in P.SHORT_LABEL

    # Synthesize two Suite 08 task JSONs + metadata and run collect_suite08
    s08_dir = tmp_path / "08_matched_ensembles" / "Bu2026_Polar"
    s08_dir.mkdir(parents=True)
    for k in range(2):
        fpath = s08_dir / f"ztf_Bu2026_Polar_500k_task_{k:03d}_run_0_2026-11-25_22:00:0{k}.json"
        payload = {
            "n_simulated": 500_000,
            "n_detected": 250 + k * 10,
            "rate_summaries": [{
                "transient_type": "Kilonova",
                "volumetric_rate": 1000.0,
                "n_simulated": 500_000,
                "n_detected": 250 + k * 10,
                "overall_efficiency": round((250 + k * 10) / 500_000, 6),
                "effective_vt_gpc3_yr": 0.0080 * (250 + k * 10) / 250.0,
                "z_max": 0.15,
                "survey_omega_sr": 4.5,
                "survey_duration_years": 7.98,
            }],
            "detected_sources": [
                {
                    "z": 0.035,
                    "t_exp": 59000.0 + k,
                    "photometry_times": [59000.5, 59001.5],
                    "photometry_mags": [19.2, 20.1],
                    "photometry_bands": ["ztfr", "ztfr"],
                    "true_params": {"inclination_em": 0.45},
                }
            ] * (250 + k * 10),
        }
        fpath.write_text(json.dumps(payload), encoding="utf-8")
        meta = {
            "suite": "08",
            "model": "Bu2026_Polar",
            "task_id": f"{k:03d}",
            "run_index": 0,
            "seed": 1000 + k,
            "z_max": 0.15,
            "rate": 1000.0,
            "randomize_params": False,
            "elapsed_seconds": 12.3,
            "parameters": draw_tier_parameters("Bu2026_Polar", task_index=k, n_tasks=2),
            "detection_criteria": MATCHED_FIDUCIAL_CRITERIA,
        }
        Path(f"{fpath}.metadata.json").write_text(json.dumps(meta), encoding="utf-8")

    tables, manifest, errors = C.build(tmp_path, previous=None, force=True, only=["suite08"])
    assert errors == []
    assert "suite08_runs" in tables
    assert len(tables["suite08_runs"]) == 2
    assert (tables["suite08_runs"]["crit_min_rise_rate"] == 99.0).all()

    # Round-trip through ZIP archive to verify zero-padded string task_id ("000", "001") survives reload intact
    zpath = C.write_snapshot(tables, manifest, tmp_path / "s08_snap.zip")
    reloaded = S.load_snapshot(zpath)
    assert reloaded["suite08_runs"]["task_id"].tolist() == ["000", "001"]
