"""Dynamic pre-fix vs. post-fix ``survey-sim`` comparison utilities.

Compares the November 2026 pre-fix baseline snapshot/Suite 09 outputs against
the December 2026 fixed ``survey-sim`` (PRs #19-#30) preflight ablation,
model lightcurves, and live/finalized MSI ensemble outputs. All metrics,
ratios, and LaTeX macro diffs are computed dynamically from the loaded artifacts
with zero hardcoded result literals.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import analysis as A
from .ensembles import summarize_ensemble_tiers
from .macros import compute_paper1_macros, compute_paper2_macros
from .notebook import setup as nb_setup
from .snapshot import REPO_ROOT, Snapshot, load_snapshot


@dataclass
class ComparisonContext:
    """Container holding pre-fix baseline and post-fix rerun artifacts."""

    old_snap: Snapshot
    new_snap: Optional[Snapshot]
    post_source_label: str
    suite_run_counts: pd.DataFrame
    ablation_df: pd.DataFrame
    ext_diag_df: pd.DataFrame
    preflight_metrics: Dict[str, Any]
    old_s09_dir: Optional[Path]
    new_s09_dir: Optional[Path]
    old_lightcurves_df: pd.DataFrame
    new_lightcurves_df: pd.DataFrame
    completion_report: Dict[str, Any] = field(default_factory=dict)


def _safe_read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.is_file() else pd.DataFrame()


def _safe_read_json(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _load_model_lightcurves_dir(lc_dir: Path) -> pd.DataFrame:
    """Load lightcurve CSVs matching ``knrates.collect.collect_models`` schema."""
    if not lc_dir.is_dir():
        return pd.DataFrame()
    frames = []
    for p in sorted(lc_dir.glob("*.csv")):
        df = pd.read_csv(p)
        df["source_file"] = p.name
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _suite_runs_table(snap: Optional[Snapshot], suite_key: str) -> pd.DataFrame:
    if snap is None:
        return pd.DataFrame()
    df = snap.get(suite_key)
    return df.copy() if df is not None else pd.DataFrame()


def _combine_s01_s07_runs(snap: Optional[Snapshot]) -> pd.DataFrame:
    if snap is None:
        return pd.DataFrame()
    parts = [d for d in (snap.get("suite01_runs"), snap.get("suite07_runs")) if d is not None and len(d)]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _is_post_fix_suite09_dir(candidate_dir: Path, old_manifest: Dict[str, Any]) -> bool:
    man_path = candidate_dir / "suite09_manifest.json"
    req = ("wls_slope_and_rise_systematic.csv", "suite09_vt_by_regime.csv", "suite09_contamination_frontier.csv")
    if not all((candidate_dir / f).is_file() for f in req) or not man_path.is_file():
        return False
    man = _safe_read_json(man_path)
    if not man:
        return False
    # Post-fix MSI run either uses msi_searched exposure_source or differs in both elapsed and source
    if man.get("exposure_source") != old_manifest.get("exposure_source"):
        return True
    return man != old_manifest


def summarize_suite_run_counts(old_snap: Snapshot, new_snap: Optional[Snapshot]) -> pd.DataFrame:
    """Compare available run counts across suites between old and post-fix snapshots."""
    specs = [
        ("suite01_runs", "Suite 01 (Fiducial Ensemble)", 300),
        ("suite07_runs", "Suite 07 (GW170817 Ensemble)", 400),
        ("suite08_runs", "Suite 08 (5-Tier Searched Matched)", 1000),
        ("suite03_runs", "Suite 03 (Priors vs AT2017gfo)", 27),
        ("suite02_candidate_runs", "Suite 02 (Candidate Pool Runs)", 303),
        ("suite10_runs", "Suite 10 (Host Dust Systematics)", 160),
    ]
    rows = []
    for key, label, target_n in specs:
        old_df = _suite_runs_table(old_snap, key)
        new_df = _suite_runs_table(new_snap, key)
        rows.append({
            "table_key": key,
            "suite_label": label,
            "target_runs": target_n,
            "old_runs": int(len(old_df)),
            "new_runs": int(len(new_df)),
            "new_completion_pct": round(100.0 * len(new_df) / target_n, 1) if target_n > 0 else np.nan,
        })
    return pd.DataFrame(rows)


def load_comparison_context(
    *,
    repo_root: Path = REPO_ROOT,
    old_snapshot_path: Optional[Path] = None,
    new_snapshot_path: Optional[Path] = None,
    preflight_dir: Optional[Path] = None,
    lightcurves_dir: Optional[Path] = None,
    old_s09_dir: Optional[Path] = None,
    new_s09_dir: Optional[Path] = None,
) -> ComparisonContext:
    """Discover and load pre-fix baseline and post-fix rerun artifacts."""
    root = Path(repo_root)
    old_p = Path(old_snapshot_path) if old_snapshot_path else (root / "snapshots" / "knrates_results_pre_surveysim_fix_20261111.zip")
    if not old_p.is_file():
        old_p = root / "snapshots" / "knrates_results_latest.zip"
    old_snap = load_snapshot(old_p)
    old_created = str(old_snap.manifest.get("created_utc", ""))

    new_snap: Optional[Snapshot] = None
    post_label = "pending_initial_jobs"
    if new_snapshot_path is not None and Path(new_snapshot_path).is_file():
        new_snap = load_snapshot(Path(new_snapshot_path))
        post_label = "explicit_post_snapshot"
    else:
        latest_p = root / "snapshots" / "knrates_results_latest.zip"
        live_p = root / "snapshots" / "knrates_results_post_live.zip"
        if latest_p.is_file():
            cand_latest = load_snapshot(latest_p)
            if str(cand_latest.manifest.get("created_utc", "")) != old_created:
                new_snap = cand_latest
                post_label = "finalized_latest"
        if new_snap is None and live_p.is_file():
            cand_live = load_snapshot(live_p)
            if str(cand_live.manifest.get("created_utc", "")) != old_created:
                new_snap = cand_live
                post_label = "live_msi_sync"

    pre_dir = Path(preflight_dir) if preflight_dir else (root / "data" / "comparison_baselines" / "preflight_benchmark_20261208")
    if not pre_dir.is_dir():
        pre_dir = root / "results" / "preflight_benchmark_20261208"

    lc_dir = Path(lightcurves_dir) if lightcurves_dir else (root / "data" / "comparison_baselines" / "model_lightcurves_post_fix")
    if not lc_dir.is_dir():
        lc_dir = root / "results" / "model_lightcurves"

    old_s09 = Path(old_s09_dir) if old_s09_dir else (root / "data" / "comparison_baselines" / "suite09_pre_surveysim_fix")
    if not old_s09.is_dir():
        old_s09 = None
    old_s09_man = _safe_read_json(old_s09 / "suite09_manifest.json") if old_s09 else {}

    resolved_new_s09: Optional[Path] = None
    s09_candidates = (
        [Path(new_s09_dir)] if new_s09_dir is not None
        else [
            root / "data" / "comparison_baselines" / "suite09_post_surveysim_fix",
            root / "results" / "09_imposter_contamination",
        ]
    )
    for cand in s09_candidates:
        if _is_post_fix_suite09_dir(cand, old_s09_man):
            resolved_new_s09 = cand
            break

    rep_p = root / "data" / "comparison_baselines" / "rerun_completion_report.json"
    if not rep_p.is_file():
        rep_p = root / "results" / "rerun_completion_report.json"

    old_lc = old_snap.get("models_lightcurves")
    old_lc_df = old_lc.copy() if old_lc is not None else pd.DataFrame()
    new_lc_df = _load_model_lightcurves_dir(lc_dir)

    return ComparisonContext(
        old_snap=old_snap,
        new_snap=new_snap,
        post_source_label=post_label,
        suite_run_counts=summarize_suite_run_counts(old_snap, new_snap),
        ablation_df=_safe_read_csv(pre_dir / "factor_ablation_summary.csv"),
        ext_diag_df=_safe_read_csv(pre_dir / "extinction_and_noise_diagnostics.csv"),
        preflight_metrics=_safe_read_json(pre_dir / "preflight_metrics.json"),
        old_s09_dir=old_s09,
        new_s09_dir=resolved_new_s09,
        old_lightcurves_df=old_lc_df,
        new_lightcurves_df=new_lc_df,
        completion_report=_safe_read_json(rep_p),
    )


def _pair_delta_metrics(old_df: pd.DataFrame, new_df: pd.DataFrame, join_col: str = "model") -> pd.DataFrame:
    merged = old_df.merge(new_df, on=join_col, how="inner", suffixes=("_old", "_new"))
    if merged.empty:
        return merged
    merged["vt_ratio"] = merged["vt_gpc3_yr_new"] / merged["vt_gpc3_yr_old"].replace(0.0, np.nan)
    merged["vt_pct_change"] = 100.0 * (merged["vt_ratio"] - 1.0)
    merged["r95_ratio"] = merged["r95_new"] / merged["r95_old"].replace(0.0, np.nan)
    merged["r95_pct_change"] = 100.0 * (merged["r95_ratio"] - 1.0)
    return merged


def compare_headline_limits(
    old_snap: Snapshot,
    new_snap: Optional[Snapshot],
    *,
    include_metzger: bool = True,
) -> pd.DataFrame:
    """Compare Suite 01 and Suite 07 pooled ``<VT>`` and ``R95`` pre-fix vs. post-fix."""
    old_runs = _combine_s01_s07_runs(old_snap)
    if old_runs.empty:
        return pd.DataFrame()
    old_lim = A.headline_limits(old_runs)
    if not include_metzger:
        old_lim = old_lim[~old_lim["model"].str.contains("Metzger", case=False, na=False)]

    new_runs = _combine_s01_s07_runs(new_snap)
    if new_runs.empty:
        out = old_lim.rename(columns={c: f"{c}_old" for c in old_lim.columns if c != "model"})
        for col in ("n_runs_new", "n_simulated_new", "n_detected_new", "vt_gpc3_yr_new", "vt_err_empirical_new", "r95_new",
                    "vt_ratio", "vt_pct_change", "r95_ratio", "r95_pct_change"):
            out[col] = np.nan
        return out.reset_index(drop=True)

    new_lim = A.headline_limits(new_runs)
    return _pair_delta_metrics(old_lim, new_lim, join_col="model")


def compare_suite08_vs_preflight(
    old_snap: Snapshot,
    new_snap: Optional[Snapshot],
    ablation_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Compare Suite 08 matched-exposure 5-tier results (or preflight Stage 4) against pre-fix Suite 01."""
    old_runs = _suite_runs_table(old_snap, "suite01_runs")
    if old_runs.empty:
        return pd.DataFrame()
    old_lim = A.headline_limits(old_runs).set_index("model")

    tier_to_old = {
        "Bu2026_Polar": "Bu2026Fixed",
        "Bu2026_Isotropic": "Bu2026Vary",
        "AT2017gfo_Posterior_Polar": "Bu2026Fixed",
        "AT2017gfo_Posterior_Isotropic": "Bu2026Vary",
        "BNS_NR_Population": "Bu2026Vary",
    }

    s08_runs = _suite_runs_table(new_snap, "suite08_runs")
    if not s08_runs.empty:
        s08_sum = summarize_ensemble_tiers(s08_runs, epsilon_pipe=1.0, n_obs=0, by="model")
        rows = []
        for _, r in s08_sum.iterrows():
            tier = str(r["model"])
            ref_m = tier_to_old.get(tier, "Bu2026Vary")
            ref_row = old_lim.loc[ref_m] if ref_m in old_lim.index else None
            vt_old = float(ref_row["vt_gpc3_yr"]) if ref_row is not None else np.nan
            r95_old = float(ref_row["r95"]) if ref_row is not None else np.nan
            vt_new = float(r["vt_marginal_gpc3_yr"])
            r95_new = float(r["r95_marginal"])
            rows.append({
                "tier": tier,
                "reference_old_model": ref_m,
                "source": "suite08_live_or_final",
                "n_runs_new": int(r["n_runs"]),
                "n_simulated_new": int(r["n_simulated"]),
                "n_detected_new": int(r["n_detected"]),
                "vt_old": vt_old,
                "vt_new": vt_new,
                "vt_p16_new": float(r["vt_p16_gpc3_yr"]),
                "vt_p50_new": float(r["vt_p50_gpc3_yr"]),
                "vt_p84_new": float(r["vt_p84_gpc3_yr"]),
                "r95_old": r95_old,
                "r95_new": r95_new,
                "r95_p16_new": float(r["r95_p16"]),
                "r95_p84_new": float(r["r95_p84"]),
                "vt_ratio": vt_new / vt_old if vt_old > 0 else np.nan,
                "vt_pct_change": 100.0 * (vt_new / vt_old - 1.0) if vt_old > 0 else np.nan,
                "r95_ratio": r95_new / r95_old if r95_old > 0 else np.nan,
            })
        return pd.DataFrame(rows)

    if ablation_df is not None and not ablation_df.empty:
        s4 = ablation_df[ablation_df["stage"] == "4_searched_noisy_purefade"]
        rows = []
        for _, r in s4.iterrows():
            m = str(r["model"])
            ref_row = old_lim.loc[m] if m in old_lim.index else None
            vt_old = float(ref_row["vt_gpc3_yr"]) if ref_row is not None else np.nan
            r95_old = float(ref_row["r95"]) if ref_row is not None else np.nan
            vt_new = float(r["vt_gpc3_yr"])
            r95_new = float(r["r95_gpc3_yr"])
            rows.append({
                "tier": "Bu2026_Polar" if m == "Bu2026Fixed" else "Bu2026_Isotropic",
                "reference_old_model": m,
                "source": "preflight_stage4_200k",
                "n_runs_new": 1,
                "n_simulated_new": int(r["n_simulated"]),
                "n_detected_new": int(r["n_detected"]),
                "vt_old": vt_old,
                "vt_new": vt_new,
                "vt_p16_new": np.nan,
                "vt_p50_new": vt_new,
                "vt_p84_new": np.nan,
                "r95_old": r95_old,
                "r95_new": r95_new,
                "r95_p16_new": np.nan,
                "r95_p84_new": np.nan,
                "vt_ratio": vt_new / vt_old if vt_old > 0 else np.nan,
                "vt_pct_change": 100.0 * (vt_new / vt_old - 1.0) if vt_old > 0 else np.nan,
                "r95_ratio": r95_new / r95_old if r95_old > 0 else np.nan,
            })
        return pd.DataFrame(rows)
    return pd.DataFrame()


def compare_distance_horizons(
    old_snap: Snapshot,
    new_snap: Optional[Snapshot],
    *,
    models: Sequence[str] = ("Bu2026Fixed", "Bu2026Vary"),
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compare luminosity-distance recovery quantiles and efficiency curves ``epsilon(z)``."""
    summary_rows: List[Dict[str, Any]] = []
    curve_frames: List[pd.DataFrame] = []

    for tag, snap in (("pre_fix", old_snap), ("post_fix", new_snap)):
        if snap is None:
            continue
        zh_parts = [d for d in (snap.get("suite01_z_hist"), snap.get("suite07_z_hist")) if d is not None and len(d)]
        runs = _combine_s01_s07_runs(snap)
        if not zh_parts or runs.empty:
            continue
        zh = pd.concat(zh_parts, ignore_index=True)
        for m in models:
            if m not in set(zh["model"]) or m not in set(runs["model"]):
                continue
            dq = A.distance_quantiles(zh, m, q=(0.5, 0.9, 0.99))
            cvt = A.cumulative_vt_vs_redshift(zh, runs, m)
            if not cvt.empty and "vt_fraction_below" in cvt.columns and cvt["vt_fraction_below"].notna().any():
                z50 = float(np.interp(0.5, cvt["vt_fraction_below"], cvt["z_hi"]))
                z90 = float(np.interp(0.9, cvt["vt_fraction_below"], cvt["z_hi"]))
                z99 = float(np.interp(0.99, cvt["vt_fraction_below"], cvt["z_hi"]))
            else:
                z50 = z90 = z99 = float("nan")
            summary_rows.append({
                "epoch_tag": tag,
                "model": m,
                "dL50_Mpc": dq["dL50"],
                "dL90_Mpc": dq["dL90"],
                "dL99_Mpc": dq["dL99"],
                "z50": z50,
                "z90": z90,
                "z99": z99,
            })
            ev = A.efficiency_vs_redshift(zh, runs, m).assign(epoch_tag=tag, model=m)
            curve_frames.append(ev)

    summary_df = pd.DataFrame(summary_rows)
    if not summary_df.empty and {"pre_fix", "post_fix"} <= set(summary_df["epoch_tag"]):
        pre = summary_df[summary_df["epoch_tag"] == "pre_fix"].drop(columns=["epoch_tag"])
        post = summary_df[summary_df["epoch_tag"] == "post_fix"].drop(columns=["epoch_tag"])
        summary_df = pre.merge(post, on="model", suffixes=("_old", "_new"))
        for col in ("dL50_Mpc", "dL90_Mpc", "dL99_Mpc"):
            summary_df[f"{col}_pct_change"] = 100.0 * (summary_df[f"{col}_new"] / summary_df[f"{col}_old"] - 1.0)

    curves_df = pd.concat(curve_frames, ignore_index=True) if curve_frames else pd.DataFrame()
    return summary_df, curves_df


def compare_timeline_and_inclination(
    old_snap: Snapshot,
    new_snap: Optional[Snapshot],
    *,
    models: Sequence[str] = ("Bu2026Fixed", "Bu2026Vary"),
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compare cumulative ``<VT>(t)`` timelines, 23-month Andreoni window, and ``<VT>(iota)``."""
    tm_frames, cmp_frames, inc_frames = [], [], []
    for tag, snap in (("pre_fix", old_snap), ("post_fix", new_snap)):
        if snap is None:
            continue
        runs = _combine_s01_s07_runs(snap)
        tm_parts = [d for d in (snap.get("suite01_texp_month"), snap.get("suite07_texp_month")) if d is not None and len(d)]
        src_parts = [d for d in (snap.get("suite01_sources"), snap.get("suite07_sources")) if d is not None and len(d)]
        if tm_parts and not runs.empty:
            tm_all = pd.concat(tm_parts, ignore_index=True)
            avail = [m for m in models if m in set(runs["model"]) and m in set(tm_all["model"])]
            for m in avail:
                tm_frames.append(A.vt_by_epoch(tm_all, runs, m).assign(epoch_tag=tag))
            if avail:
                cmp_frames.append(A.andreoni_comparison(tm_all, runs, avail).assign(epoch_tag=tag))
        if src_parts and not runs.empty:
            src_all = pd.concat(src_parts, ignore_index=True)
            if "Bu2026Vary" in set(runs["model"]) and "Bu2026Vary" in set(src_all["model"]):
                inc_df = A.inclination_efficiency(src_all, runs, "Bu2026Vary", n_bins=10)
                if not inc_df.empty:
                    inc_frames.append(inc_df.assign(epoch_tag=tag))

    return (
        pd.concat(tm_frames, ignore_index=True) if tm_frames else pd.DataFrame(),
        pd.concat(cmp_frames, ignore_index=True) if cmp_frames else pd.DataFrame(),
        pd.concat(inc_frames, ignore_index=True) if inc_frames else pd.DataFrame(),
    )


def compare_suite02_parity_and_elasticity(
    old_snap: Snapshot,
    new_snap: Optional[Snapshot],
) -> Dict[str, pd.DataFrame]:
    """Compare Suite 02 fiducial vs. Suite 01 parity, named regimes, and 1D criteria elasticities."""
    out: Dict[str, pd.DataFrame] = {}

    def _extract_bundle(snap: Optional[Snapshot], tag: str) -> Dict[str, pd.DataFrame]:
        if snap is None:
            return {}
        fid = snap.get("suite02_fiducial")
        s1 = snap.get("suite02_slices_1d")
        nc = snap.get("suite02_named_configs")
        s01_runs = _suite_runs_table(snap, "suite01_runs")
        if fid is None or fid.empty or s1 is None or s1.empty or nc is None or nc.empty:
            return {}
        resp = A.criteria_response(s1, fid.set_index("model")).assign(epoch_tag=tag)
        fid_out = fid.copy().assign(epoch_tag=tag)
        if not s01_runs.empty:
            s01_lim = A.headline_limits(s01_runs).set_index("model")
            fid_out["suite01_vt_gpc3_yr"] = fid_out["model"].map(
                lambda m: float(s01_lim.loc[m, "vt_gpc3_yr"]) if m in s01_lim.index else np.nan
            )
            fid_out["suite02_over_suite01_pct"] = 100.0 * (
                fid_out["effective_vt_gpc3_yr"] / fid_out["suite01_vt_gpc3_yr"]
            )
        return {"fiducial": fid_out, "elasticity": resp, "named_configs": nc.copy().assign(epoch_tag=tag)}

    old_b = _extract_bundle(old_snap, "pre_fix")
    new_b = _extract_bundle(new_snap, "post_fix")
    for k in ("fiducial", "elasticity", "named_configs"):
        parts = [b[k] for b in (old_b, new_b) if k in b]
        out[k] = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    return out


def compare_suite09_imposters(
    old_s09_dir: Optional[Path],
    new_s09_dir: Optional[Path],
) -> Dict[str, pd.DataFrame]:
    """Compare Suite 09 Study 9A (WLS slope systematic) and Study 9B (imposter yields/Pareto)."""
    out: Dict[str, pd.DataFrame] = {}
    if old_s09_dir is None:
        return out

    pairs = [
        ("study9a", "wls_slope_and_rise_systematic.csv", ["model", "regime"],
         ["n_pass_noiseless", "n_pass_noisy", "vt_noiseless_gpc3_yr", "vt_noisy_gpc3_yr",
          "noisy_over_noiseless_ratio", "noisy_minus_noiseless_pct"]),
        ("color_summary", "suite09_color_summary.csv", ["transient_class", "engine"],
         ["n_loose", "n_fiducial", "median_dgr_dt", "median_late_gr"]),
        ("vt_by_regime", "suite09_vt_by_regime.csv", ["regime", "color_gate", "transient_class", "model_variant"],
         ["n_detected", "efficiency", "vt_gpc3_yr"]),
        ("frontier", "suite09_contamination_frontier.csv", ["signal_model", "model_variant", "regime", "color_gate"],
         ["n_imposters_expected", "signal_vt_gpc3_yr", "purity", "completeness_vs_fiducial", "pareto_optimal"]),
    ]

    for key, fname, join_cols, val_cols in pairs:
        old_df = _safe_read_csv(old_s09_dir / fname)
        new_df = _safe_read_csv(new_s09_dir / fname) if new_s09_dir is not None else pd.DataFrame()
        out[f"{key}_old"] = old_df
        out[f"{key}_new"] = new_df
        if not old_df.empty and not new_df.empty:
            m = old_df.merge(new_df, on=join_cols, how="inner", suffixes=("_old", "_new"))
            for vc in val_cols:
                co, cn = f"{vc}_old", f"{vc}_new"
                if (
                    co in m.columns
                    and cn in m.columns
                    and pd.api.types.is_numeric_dtype(m[co])
                    and not pd.api.types.is_bool_dtype(m[co])
                ):
                    m[f"{vc}_ratio"] = m[cn] / m[co].replace(0.0, np.nan)
            out[f"{key}_diff"] = m
        else:
            out[f"{key}_diff"] = pd.DataFrame()
    return out


def _numeric_macro_value(s: str) -> float:
    clean = str(s).replace("\\,", "").replace("+", "").strip()
    try:
        return float(clean)
    except ValueError:
        return float("nan")


def _safe_paper1_macros(snap_path: Optional[Path]) -> Dict[str, str]:
    if snap_path is None or not Path(snap_path).is_file():
        return {}
    try:
        ctx = nb_setup(str(snap_path), search_snapshot="auto", quiet=True)
        return compute_paper1_macros(ctx=ctx)
    except Exception:
        return {}


def _safe_paper2_macros(snap_path: Optional[Path], s09_dir: Optional[Path]) -> Dict[str, str]:
    if snap_path is None or not Path(snap_path).is_file() or s09_dir is None:
        return {}
    try:
        ctx = nb_setup(str(snap_path), search_snapshot="auto", quiet=True)
        return compute_paper2_macros(ctx=ctx, suite09_dir=s09_dir)
    except Exception:
        return {}


def compare_paper_macros(ctx: ComparisonContext) -> pd.DataFrame:
    """Build a side-by-side table of Paper I and Paper II LaTeX macros before vs. after."""
    rows: List[Dict[str, Any]] = []
    old_p1 = _safe_paper1_macros(ctx.old_snap.path)
    new_p1 = _safe_paper1_macros(ctx.new_snap.path if ctx.new_snap is not None else None)
    for k in sorted(set(old_p1) | set(new_p1)):
        vo = old_p1.get(k, "")
        vn = new_p1.get(k, "")
        fo, fn = _numeric_macro_value(vo), _numeric_macro_value(vn)
        pct = 100.0 * (fn / fo - 1.0) if (math.isfinite(fo) and math.isfinite(fn) and fo != 0.0) else np.nan
        rows.append({"paper": "Paper I", "macro": k, "old_value": vo, "new_value": vn or "pending", "pct_change": pct})

    old_p2 = _safe_paper2_macros(ctx.old_snap.path, ctx.old_s09_dir)
    new_p2 = _safe_paper2_macros(ctx.new_snap.path if ctx.new_snap is not None else None, ctx.new_s09_dir)
    for k in sorted(set(old_p2) | set(new_p2)):
        vo = old_p2.get(k, "")
        vn = new_p2.get(k, "")
        fo, fn = _numeric_macro_value(vo), _numeric_macro_value(vn)
        pct = 100.0 * (fn / fo - 1.0) if (math.isfinite(fo) and math.isfinite(fn) and fo != 0.0) else np.nan
        rows.append({"paper": "Paper II", "macro": k, "old_value": vo, "new_value": vn or "pending", "pct_change": pct})

    return pd.DataFrame(rows)


def compare_suite10_host_dust(new_snap: Optional[Snapshot]) -> pd.DataFrame:
    """Summarize post-fix Suite 10 host-galaxy dust systematics when available."""
    cols = [
        "model",
        "base_model",
        "dust_tier",
        "host_av_mean",
        "host_av_std",
        "host_av_max",
        "n_runs",
        "n_simulated",
        "n_detected",
        "vt_gpc3_yr",
        "vt_err_empirical",
        "r95",
        "r95_err_mc",
        "vt_ratio_vs_nodust",
        "r95_inflation_pct",
    ]
    if new_snap is None:
        return pd.DataFrame(columns=cols)
    s10 = new_snap.get("suite10_runs")
    if s10 is None or len(s10) == 0:
        return pd.DataFrame(columns=cols)
    return A.host_dust_sensitivity(s10)
