"""Numerical and scientific verification tests for knrates.figures and table1."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from knrates import analysis as A, figures as F, literature as L, notebook as NB  # noqa: E402
from knrates.stats import summarize_runs  # noqa: E402


@pytest.fixture(scope="module")
def ctx():
    return NB.setup("latest", quiet=True)


def test_setup_keeps_only_suite01_possis(ctx):
    assert ctx.models == ["Bu2026Fixed", "Bu2026Vary"]
    assert not any("Metzger" in m or m.startswith("GW170817_") for m in ctx.runs.model.unique())


def _assert_rendered_figure(fig) -> None:
    """Verify a figure actually drew data artists with finite axis bounds (not an empty canvas)."""
    assert fig is not None
    visible_axes = [ax for ax in fig.axes if ax.get_visible()]
    assert len(visible_axes) >= 1
    total_artists = sum(
        len(ax.lines) + len(ax.patches) + len(ax.collections) + len(ax.images)
        for ax in visible_axes
    )
    assert total_artists > 0, "Figure contains zero plotted lines, patches, collections, or images"
    for ax in visible_axes:
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        assert np.isfinite(x0) and np.isfinite(x1) and x0 != x1
        assert np.isfinite(y0) and np.isfinite(y1) and y0 != y1


def test_rate_limits_and_timeline_numerical_values(ctx):
    lim, M = ctx.lim, ctx.models

    fig_rl = F.rate_limits(lim, M)
    _assert_rendered_figure(fig_rl)
    ax_rl = fig_rl.axes[0]
    assert ax_rl.get_xscale() == "log"
    line_xs = [np.asarray(ln.get_xdata(), dtype=float) for ln in ax_rl.lines]
    # Errorbar center markers and [r90, r99] horizontal segments match ctx.lim
    for m in M:
        r = lim.loc[m]
        assert any(arr.size == 1 and np.isclose(arr[0], r.r95) for arr in line_xs)
        assert any(arr.size == 2 and np.allclose(arr, [r.r90, r.r99]) for arr in line_xs)
    # Literature vertical lines match lookup limits
    for key in ("andreoni2020_gw170817", "andreoni2020_possis_isotropic", "kasliwal2017_iptf"):
        val = L.lookup(key)["limit"]
        assert any(arr.size == 2 and np.allclose(arr, [val, val]) for arr in line_xs)

    fig_tl = F.sensitivity_timeline(ctx.tm, ctx.runs, M)
    _assert_rendered_figure(fig_tl)
    _, ax2 = fig_tl.axes
    assert ax2.get_yscale() == "log"
    # First len(M) lines on ax2 are cumulative R95 curves for each model
    for idx, m in enumerate(M):
        ydata = np.asarray(ax2.lines[idx].get_ydata(), dtype=float)
        assert np.all(np.isfinite(ydata))
        assert np.all(np.diff(ydata) <= 1e-12)
        assert ydata[-1] == pytest.approx(lim.loc[m, "r95"], rel=1e-6)

    plt.close("all")


def test_distance_viewing_angle_convergence_and_zmax_invariants(ctx):
    runs, lim, M, snap = ctx.runs, ctx.lim, ctx.models, ctx.snap

    fig_dr = F.distance_reach(ctx.zh, runs, M)
    _assert_rendered_figure(fig_dr)
    ax1, ax2 = fig_dr.axes
    assert ax1.get_yscale() == "log"
    for ln in ax1.lines:
        y = np.asarray(ln.get_ydata(), dtype=float)
        assert np.all((y > 0.0) & (y <= 1.0))
    for ln in ax2.lines:
        y = np.asarray(ln.get_ydata(), dtype=float)
        assert np.all((y >= 0.0) & (y <= 1.0 + 1e-12))
        assert np.all(np.diff(y) >= -1e-12)
        assert y[-1] == pytest.approx(1.0, abs=1e-9)

    fig_va = F.viewing_angle(ctx.src, runs, lim, snap.get("models_lightcurves"))
    _assert_rendered_figure(fig_va)
    axa, axb, axc, axd = fig_va.axes
    assert len(axa.lines) >= 2
    assert axb.get_yscale() == "log"
    fixed_deg = np.degrees(0.45)
    assert any(
        np.asarray(ln.get_xdata(), dtype=float).size == 1
        and np.isclose(ln.get_xdata()[0], fixed_deg)
        and np.isclose(ln.get_ydata()[0], lim.loc["Bu2026Fixed", "r95"])
        for ln in axb.lines
    )
    # Stairs patch in panel (c) integrates to 1.0 over [0, 90] deg
    step_patches = [p for p in axc.patches if hasattr(p, "get_data")]
    assert len(step_patches) >= 1
    data = step_patches[0].get_data()
    assert float(np.sum(np.asarray(data.values) * np.diff(np.asarray(data.edges)))) == pytest.approx(1.0, rel=1e-6)
    for ln in axd.lines:
        y = np.asarray(ln.get_ydata(), dtype=float)
        assert np.all(np.diff(y) > 0.0)
        assert y[-1] == pytest.approx(1.0, abs=1e-9)

    conv = pd.concat([A.subsampling_convergence(runs, m, [10_000, 1_000_000], 50) for m in M])
    fig_cv = F.convergence(conv, lim, M)
    _assert_rendered_figure(fig_cv)
    ax_sc, ax_pz = fig_cv.axes
    assert ax_sc.get_xscale() == "log" and ax_sc.get_yscale() == "log"
    assert ax_pz.get_xscale() == "log" and ax_pz.get_yscale() == "log"

    fig_zm = F.zmax_check(ctx.zh, runs, M)
    _assert_rendered_figure(fig_zm)
    ax_z1, ax_z2 = fig_zm.axes
    assert ax_z2.get_yscale() == "log"
    # First len(M) lines on ax_z1 are cumulative VT fractions
    for idx in range(len(M)):
        y = np.asarray(ax_z1.lines[idx].get_ydata(), dtype=float)
        assert np.all(np.diff(y) >= -1e-12)
        assert y[-1] == pytest.approx(1.0, abs=1e-9)

    plt.close("all")


def test_andreoni_at2017gfo_criteria_and_regimes_figures(ctx):
    runs, M, snap = ctx.runs, ctx.models, ctx.snap

    cmp = A.andreoni_comparison(ctx.tm, runs, M)
    fig_aw = F.andreoni_window(cmp)
    _assert_rendered_figure(fig_aw)
    ax1, ax2 = fig_aw.axes
    h1 = [p.get_height() for p in ax1.patches]
    h2 = [p.get_height() for p in ax2.patches]
    assert h1[:len(cmp)] == pytest.approx(cmp["r95_window"].tolist())
    assert h1[len(cmp):2 * len(cmp)] == pytest.approx(cmp["published"].tolist())
    assert h2[:len(cmp)] == pytest.approx(cmp["r95_full"].tolist())
    assert h2[len(cmp):2 * len(cmp)] == pytest.approx(cmp["published_projected_full"].tolist())

    fig_lc, res_tab = F.at2017gfo_lightcurves(snap["models_lightcurves"], include_metzger=True)
    _assert_rendered_figure(fig_lc)
    assert not res_tab.empty
    assert list(res_tab.columns) == ["0-2 d", "2-4 d", "4-7.5 d"]
    assert np.isfinite(res_tab.to_numpy(dtype=float)).all()

    s1, fid = snap["suite02_slices_1d"], snap["suite02_fiducial"]
    fig_oat = F.criteria_one_at_a_time(s1, fid)
    _assert_rendered_figure(fig_oat)
    vis_oat = [ax for ax in fig_oat.axes if ax.get_visible()]
    for ax, crit in zip(vis_oat, [c for c in F.FIG6_CRITERIA if s1.loc[s1.varied == c, c].nunique() > 1]):
        x0 = A.FIDUCIAL_CRITERIA[crit]
        for ln in ax.lines[:len(M)]:
            xs = np.asarray(ln.get_xdata(), dtype=float)
            ys = np.asarray(ln.get_ydata(), dtype=float)
            if xs.size >= 2:
                idx = int(np.argmin(np.abs(xs - x0)))
                if np.isclose(xs[idx], x0):
                    assert ys[idx] == pytest.approx(1.0, rel=1e-6)

    resp = A.criteria_response(s1, fid)
    fig_rk = F.criteria_ranking(resp)
    _assert_rendered_figure(fig_rk)
    tab = resp.pivot(index="criterion", columns="model", values="vt_max_over_min")
    tab = tab.loc[tab.mean(axis=1).sort_values().index]
    widths = [p.get_width() for p in fig_rk.axes[0].patches]
    expected_widths = [float(v - 1.0) for m in tab.columns for v in tab[m]]
    assert widths == pytest.approx(expected_widths)

    fig_pr = F.criteria_pairs(snap["suite02_slices_2d"], fid, "Bu2026Fixed")
    _assert_rendered_figure(fig_pr)

    nc = snap["suite02_named_configs"]
    fig_nr = F.named_regimes(nc)
    _assert_rendered_figure(fig_nr)
    order = [r for r in ("Ultra-relaxed", "Relaxed (S03-like)", "Fiducial", "N_min = 3", "Strict (S03-like)", "Ultra-strict") if r in set(nc.regime)]
    nc_piv = nc.pivot(index="regime", columns="model", values="rate_upper_95").loc[order]
    expected_nr = [float(v) for m in nc_piv.columns for v in nc_piv[m]]
    assert [p.get_height() for p in fig_nr.axes[0].patches] == pytest.approx(expected_nr)

    s3 = snap["suite03_runs"].rename(columns={"population_type": "model"})
    l3 = summarize_runs(s3, by=("criteria_regime", "model")).rename(columns={"model": "population_type"})
    regs = sorted(set(l3.criteria_regime))
    pops = sorted(set(l3.population_type))
    fig_pop = F.population_regimes(l3, regs, pops)
    _assert_rendered_figure(fig_pop)
    ax_p1, ax_p2 = fig_pop.axes
    exp_vt = [float(v * 1e3) for p in pops for v in l3[l3.population_type == p].set_index("criteria_regime").reindex(regs).vt_gpc3_yr]
    exp_r95 = [float(v) for p in pops for v in l3[l3.population_type == p].set_index("criteria_regime").reindex(regs).r95]
    assert [p.get_height() for p in ax_p1.patches] == pytest.approx(exp_vt)
    assert [p.get_height() for p in ax_p2.patches] == pytest.approx(exp_r95)

    plt.close("all")


def test_table1_matches_limits(ctx):
    tab, tex, colfmt = F.table1(ctx.lim, ctx.runs, ctx.models)
    assert colfmt == "llrrrrr"
    assert list(tab.model) == ctx.models
    for col in ("n_simulated", "n_detected", "vt_gpc3_yr", "vt_err_empirical", "r90", "r95", "r99"):
        assert tab.set_index("model")[col].tolist() == pytest.approx(ctx.lim.loc[ctx.models, col].tolist())
    assert len(tex) == len(ctx.models)
    assert len(tex.columns) == 7


def test_andreoni_window_is_23_months(ctx):
    cmp = A.andreoni_comparison(ctx.tm, ctx.runs, ctx.models).set_index("model")
    win = A.vt_in_window(ctx.tm, ctx.runs, "Bu2026Fixed", *A.ANDREONI_WINDOW)
    assert win["n_months"] == 23
    assert cmp.loc["Bu2026Fixed", "r95_window"] == pytest.approx(win["r95"])


def test_quiet_metzger_save_and_host_dust_figure(ctx, tmp_path, capsys):
    # save_quiet_metzger must write PDF+PNG under fig_dir/with_metzger with zero stdout output
    old_dir = ctx.fig_dir
    try:
        ctx.fig_dir = tmp_path
        ctx.save_quiet_metzger("rate_limits", lambda cm: F.rate_limits(cm.lim, cm.models))
        captured = capsys.readouterr()
        assert captured.out == ""
        assert (tmp_path / "with_metzger" / "rate_limits.pdf").is_file()
        assert (tmp_path / "with_metzger" / "rate_limits.png").is_file()
    finally:
        ctx.fig_dir = old_dir

    # viewing_angle renders cleanly with Metzger included in lim
    cm = ctx.with_metzger()
    fig_va_m = F.viewing_angle(cm.src, cm.runs, cm.lim, cm.snap.get("models_lightcurves"))
    _assert_rendered_figure(fig_va_m)
    assert any("Metzger" in (ln.get_label() or "") for ln in fig_va_m.axes[1].lines)

    # host_dust_impact figure renders cleanly on synthetic Suite 10 summary
    dust_df = pd.DataFrame([
        dict(base_model="Bu2026Fixed", dust_tier="NoHostDust", vt_ratio_vs_nodust=1.0, r95=180.0, r95_err_mc=2.0),
        dict(base_model="Bu2026Fixed", dust_tier="sGRB_Fong2022", vt_ratio_vs_nodust=0.92, r95=195.0, r95_err_mc=2.2),
        dict(base_model="Bu2026Fixed", dust_tier="sGRB_DustyTail_Nugent2022", vt_ratio_vs_nodust=0.78, r95=230.0, r95_err_mc=2.8),
        dict(base_model="Bu2026Fixed", dust_tier="StarFormingDisk_HighDust", vt_ratio_vs_nodust=0.55, r95=327.0, r95_err_mc=4.0),
        dict(base_model="Bu2026Vary", dust_tier="NoHostDust", vt_ratio_vs_nodust=1.0, r95=620.0, r95_err_mc=10.0),
        dict(base_model="Bu2026Vary", dust_tier="sGRB_Fong2022", vt_ratio_vs_nodust=0.91, r95=680.0, r95_err_mc=11.0),
        dict(base_model="Bu2026Vary", dust_tier="sGRB_DustyTail_Nugent2022", vt_ratio_vs_nodust=0.76, r95=815.0, r95_err_mc=14.0),
        dict(base_model="Bu2026Vary", dust_tier="StarFormingDisk_HighDust", vt_ratio_vs_nodust=0.52, r95=1190.0, r95_err_mc=21.0),
    ])
    fig_hd = F.host_dust_impact(dust_df)
    _assert_rendered_figure(fig_hd)
    plt.close("all")
