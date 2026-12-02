"""Tests for Two-Snapshot search integration and paper/numbers.tex macro generation."""
from __future__ import annotations

import io
import json
import math
from pathlib import Path
import re
import zipfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from knrates import analysis as A, figures as F, macros as M, notebook as NB  # noqa: E402
from knrates.stats import poisson_factor  # noqa: E402


def _make_search_zip(dest: Path, tables: dict[str, pd.DataFrame], manifest: dict | None = None) -> Path:
    man = dict(manifest or {"created_utc": "20261201T000000Z", "git": {"commit": "deadbeef"}})
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, df in tables.items():
            buf = io.StringIO()
            df.to_csv(buf, index=False)
            zf.writestr(f"{name}.csv", buf.getvalue().encode("utf-8"))
        zf.writestr("manifest.json", json.dumps(man))
    return dest


def test_compute_and_write_paper1_macros_matches_analysis_and_ms_tex(tmp_path: Path) -> None:
    ctx = NB.setup("latest", search_snapshot="none", quiet=True)
    vals = M.compute_paper1_macros(ctx=ctx)
    assert all(k.isalpha() for k in vals)

    # Verify macros match live computed quantities rather than stale string literals
    polar = ctx.lim.loc["Bu2026Fixed"]
    iso = ctx.lim.loc["Bu2026Vary"]
    cmp = A.andreoni_comparison(ctx.tm, ctx.runs, ["Bu2026Fixed", "Bu2026Vary"]).set_index("model")
    assert vals["RlimPolarIdeal"] == f"{float(polar['r95']):.0f}"
    assert vals["RlimIsotropicIdeal"] == f"{float(iso['r95']):.0f}"
    assert vals["VTPolar"] == f"{float(polar['vt_gpc3_yr']):.4f}"
    assert vals["VTIsotropic"] == f"{float(iso['vt_gpc3_yr']):.4f}"
    assert vals["VTGainFullOverWindow"] == f"{float(cmp.loc['Bu2026Fixed', 'vt_gain_full_over_window']):.1f}"
    assert vals["EpsPipe"] == "1.0000"
    assert vals["NObs"] == "0"
    assert vals["RlimPolarObs"] == vals["RlimPolarIdeal"]
    assert vals["RlimIsotropicObs"] == vals["RlimIsotropicIdeal"]

    out = M.write_paper1_macros(tmp_path / "numbers.tex", ctx=ctx)
    txt = out.read_text(encoding="utf-8")
    for k, v in vals.items():
        assert f"\\newcommand{{\\{k}}}{{{v}}}" in txt

    # Every macro defined in committed paper/numbers.tex and referenced in paper/ms.tex must exist in vals
    committed_numbers = (NB.REPO_ROOT / "paper" / "numbers.tex").read_text(encoding="utf-8")
    committed_keys = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", committed_numbers))
    assert committed_keys == set(vals.keys())
    ms_tex = (NB.REPO_ROOT / "paper" / "ms.tex").read_text(encoding="utf-8")
    used_macros = {m for m in re.findall(r"\\([A-Za-z]+)", ms_tex) if m in committed_keys}
    assert {"RlimPolarIdeal", "RlimIsotropicIdeal", "VTPolar", "VTIsotropic"} <= used_macros
    assert len(used_macros) >= 10


def test_search_snapshot_efficiency_eps_pipe_integration_and_figures(tmp_path: Path, monkeypatch) -> None:
    assert NB.load_search_snapshot(None) is None
    assert NB.load_search_snapshot("none") is None
    with pytest.raises(FileNotFoundError):
        NB.load_search_snapshot(tmp_path / "nonexistent_knsearch.zip")

    cutflow_df = pd.DataFrame({
        "run_id": ["msi/full_p123"] * 4,
        "step_index": [0, 1, 2, 3],
        "cut": ["all objects", "pass_n_alerts_span", "pass_gal_lat", "pass_no_old_history"],
        "n_remaining": [208_378_323, 15_231_006, 11_323_748, 180_976],
    })
    rb_df = pd.DataFrame({
        "model": ["drb", "t8_f5_c3", "t15_f5_c3"],
        "reference_model": ["drb>=0.5", "drb", "drb"],
        "threshold": [0.500, 0.474, 0.293],
        "interval_lo": [np.nan, 0.450, 0.270],
        "interval_hi": [np.nan, 0.495, 0.315],
    })
    eff_df = pd.DataFrame({
        "name": ["pipeline_efficiency"],
        "eps_pipe": [0.75],
        "eps_pipe_err": [0.03],
    })
    se_df = pd.DataFrame({
        "name": ["vetting_summary"],
        "complete": [True],
        "n_real_queued": [10],
        "n_obs": [1],
    })
    szip = _make_search_zip(
        tmp_path / "knsearch_results_latest.zip",
        {
            "stage_a_cutflow": cutflow_df,
            "rb_calibration": rb_df,
            "synthesis_efficiency": eff_df,
            "synthesis_stage_e": se_df,
        },
    )
    monkeypatch.setenv("KNRATES_SEARCH_SNAPSHOT", str(szip))
    via_env = NB.load_search_snapshot("auto")
    assert via_env is not None and via_env.path == szip

    ctx = NB.setup("latest", search_snapshot="auto", quiet=True)
    assert ctx.eps_pipe == pytest.approx(0.75)
    assert ctx.eps_pipe_err == pytest.approx(0.03)
    assert ctx.n_obs == 1

    # ctx.lim stays idealized while ctx.lim_obs applies eps_pipe and n_obs once
    polar_ideal = ctx.lim.loc["Bu2026Fixed"]
    polar_obs = ctx.lim_obs.loc["Bu2026Fixed"]
    assert polar_obs["vt_gpc3_yr"] == pytest.approx(polar_ideal["vt_gpc3_yr"])
    assert polar_obs["vt_eff_gpc3_yr"] == pytest.approx(0.75 * polar_ideal["vt_gpc3_yr"])
    expected_r95_obs = poisson_factor(0.95, n_obs=1) / (0.75 * polar_ideal["vt_gpc3_yr"])
    assert polar_obs["r95"] == pytest.approx(expected_r95_obs)

    macros_obs = M.compute_paper1_macros(ctx=ctx)
    assert macros_obs["EpsPipe"] == "0.7500"
    assert macros_obs["EpsPipeErr"] == "0.0300"
    assert macros_obs["NObs"] == "1"
    assert macros_obs["VTPolarEff"] == f"{float(polar_obs['vt_eff_gpc3_yr']):.4f}"
    assert macros_obs["RlimPolarObs"] == f"{expected_r95_obs:.0f}"
    assert macros_obs["RlimPolarIdeal"] == f"{float(polar_ideal['r95']):.0f}"

    # Verify figures render actual numerical coordinates from search snapshot tables
    fig1 = F.stage_a_cutflow(ctx.search_snap["stage_a_cutflow"])
    assert np.allclose(fig1.axes[0].lines[0].get_ydata(), cutflow_df["n_remaining"].to_numpy())
    fig2 = F.rb_calibration_summary(ctx.search_snap["rb_calibration"])
    xs = {round(float(np.asarray(ln.get_xdata())[0]), 3) for ln in fig2.axes[0].lines if len(ln.get_xdata()) == 1}
    assert set(rb_df["threshold"].round(3).tolist()) <= xs
    plt.close("all")


def test_search_efficiency_validation_and_privacy_guards(tmp_path: Path) -> None:
    # Missing synthesis_efficiency -> backward-compatible default (1.0, 0.0, 0)
    z_empty = _make_search_zip(tmp_path / "empty_eff.zip", {"stage_a_runs": pd.DataFrame({"run_id": ["r1"]})})
    s_empty = NB.load_search_snapshot(z_empty)
    info = NB.extract_search_efficiency(s_empty)
    assert info == {"eps_pipe": 1.0, "eps_pipe_err": 0.0, "n_obs": 0, "present": False, "name": None}

    # Multiple rows without name -> ValueError; with name -> exact match
    z_multi = _make_search_zip(
        tmp_path / "multi_eff.zip",
        {
            "synthesis_efficiency": pd.DataFrame({"name": ["a", "b"], "eps_pipe": [0.8, 0.6], "eps_pipe_err": [0.01, 0.02]}),
            "synthesis_stage_e": pd.DataFrame({"name": ["a", "b"], "n_obs": [0, 2]}),
        },
    )
    s_multi = NB.load_search_snapshot(z_multi)
    with pytest.raises(ValueError, match="Multiple rows"):
        NB.extract_search_efficiency(s_multi)
    got_b = NB.extract_search_efficiency(s_multi, name="b")
    assert got_b["eps_pipe"] == pytest.approx(0.6) and got_b["n_obs"] == 2

    # Invalid eps_pipe (0, >1, NaN) and negative n_obs must raise ValueError
    for bad_eps in (0.0, 1.2, float("nan")):
        z_bad = _make_search_zip(tmp_path / f"bad_eps_{bad_eps}.zip", {
            "synthesis_efficiency": pd.DataFrame({"name": ["p"], "eps_pipe": [bad_eps]}),
        })
        with pytest.raises(ValueError):
            NB.extract_search_efficiency(NB.load_search_snapshot(z_bad))

    z_bad_n = _make_search_zip(tmp_path / "bad_nobs.zip", {
        "synthesis_efficiency": pd.DataFrame({"name": ["p"], "eps_pipe": [0.9]}),
        "synthesis_stage_e": pd.DataFrame({"name": ["p"], "n_obs": [-1]}),
    })
    with pytest.raises(ValueError):
        NB.extract_search_efficiency(NB.load_search_snapshot(z_bad_n))

    # Privacy guard in load_search_snapshot rejects forbidden private columns
    z_priv = _make_search_zip(tmp_path / "priv.zip", {"leaked": pd.DataFrame({"forcediffimflux": [10.0]})})
    with pytest.raises(ValueError, match="forbidden"):
        NB.load_search_snapshot(z_priv)


def test_search_snapshot_rejects_csv_and_scalar_numpy_bools(tmp_path: Path) -> None:
    # pd.read_csv parses "True"/"False" CSV cells into numpy.bool_, which does not inherit from bool
    csv_cases = [
        (
            "eps_pipe_true",
            {"synthesis_efficiency": pd.DataFrame({"name": ["p"], "eps_pipe": [True], "eps_pipe_err": [0.0]})},
            bool,
        ),
        (
            "eps_pipe_false",
            {"synthesis_efficiency": pd.DataFrame({"name": ["p"], "eps_pipe": [False], "eps_pipe_err": [0.0]})},
            bool,
        ),
        (
            "eps_pipe_err_true",
            {"synthesis_efficiency": pd.DataFrame({"name": ["p"], "eps_pipe": [0.5], "eps_pipe_err": [True]})},
            bool,
        ),
        (
            "eps_pipe_err_false",
            {"synthesis_efficiency": pd.DataFrame({"name": ["p"], "eps_pipe": [0.5], "eps_pipe_err": [False]})},
            bool,
        ),
        (
            "n_obs_true",
            {
                "synthesis_efficiency": pd.DataFrame({"name": ["p"], "eps_pipe": [0.5]}),
                "synthesis_stage_e": pd.DataFrame({"name": ["p"], "n_obs": [True]}),
            },
            bool,
        ),
        (
            "n_obs_false",
            {
                "synthesis_efficiency": pd.DataFrame({"name": ["p"], "eps_pipe": [0.5]}),
                "synthesis_stage_e": pd.DataFrame({"name": ["p"], "n_obs": [False]}),
            },
            bool,
        ),
    ]
    for label, tables, _ in csv_cases:
        zpath = _make_search_zip(tmp_path / f"np_bool_{label}.zip", tables)
        snap = NB.load_search_snapshot(zpath)
        # Confirm pd.read_csv actually produced np.bool_ (regression check on fixture behavior)
        if label.startswith("eps_pipe_err"):
            assert isinstance(snap["synthesis_efficiency"].iloc[0]["eps_pipe_err"], np.bool_)
        elif label.startswith("eps_pipe"):
            assert isinstance(snap["synthesis_efficiency"].iloc[0]["eps_pipe"], np.bool_)
        else:
            assert isinstance(snap["synthesis_stage_e"].iloc[0]["n_obs"], np.bool_)
        with pytest.raises(ValueError):
            NB.extract_search_efficiency(snap)
        with pytest.raises(ValueError):
            NB.setup("latest", search_snapshot=zpath, quiet=True)

    # Direct scalar np.bool_ overrides to compute_paper1_macros must also raise ValueError
    ctx = NB.setup("latest", search_snapshot="none", quiet=True)
    for bad_bool in (np.bool_(True), np.bool_(False)):
        with pytest.raises(ValueError):
            M.compute_paper1_macros(ctx=ctx, eps_pipe=bad_bool)
        with pytest.raises(ValueError):
            M.compute_paper1_macros(ctx=ctx, eps_pipe_err=bad_bool)
        with pytest.raises(ValueError):
            M.compute_paper1_macros(ctx=ctx, n_obs=bad_bool)
