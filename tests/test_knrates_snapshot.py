"""Tests for the results snapshot compiler/loader (knrates.collect / knrates.snapshot)."""

import json
import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from knrates import collect, snapshot  # noqa: E402
from knrates.stats import LN20, pooled_vt, rate_upper_limit  # noqa: E402


def _write_run(base: Path, model: str, task: int, n_det: int, n_sim: int = 1000, vt_per_eff: float = 8.4,
               corrupt: bool = False):
    d = base / "01_large_scale_rate_limits" / model
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"ztf_{model}_1k_task_{task}_run_0_2026-10-28_21:{task:02d}:00.json"
    eff = n_det / n_sim
    srcs = [{"z": 0.02 + 0.001 * i, "t_exp": 58200.0 + 10 * i, "true_params": {"mej": 0.01, "inclination_EM": 0.45},
             "photometry_times": [58200.5 + 10 * i, 58201.0 + 10 * i], "photometry_mags": [19.5, 19.9],
             "photometry_bands": ["g", "r"]} for i in range(n_det)]
    payload = {"type": "SimulationResult", "n_simulated": n_sim, "n_detected": n_det,
               "rate_summaries": [{"transient_type": "Kilonova", "volumetric_rate": 1000.0,
                                   "overall_efficiency": round(eff, 5), "n_simulated": n_sim, "n_detected": n_det,
                                   "z_max": 0.15, "survey_omega_sr": 8.2, "survey_duration_years": 8.00571,
                                   "effective_vt_gpc3_yr": eff * vt_per_eff}],
               "detected_sources": srcs}
    text = json.dumps(payload)
    f.write_text(text[: len(text) // 2] if corrupt else text)
    meta = {"model": model, "n_transients": n_sim, "run_index": 0, "task_id": str(task), "seed": 1000 + task,
            "z_max": 0.15, "detection_criteria": {"snr_threshold": 5.0, "min_detections": 2}}
    Path(f"{f}.metadata.json").write_text(json.dumps(meta))
    return f


def _results(tmp_path, n_runs=3):
    res = tmp_path / "results"
    for t in range(n_runs):
        _write_run(res, "Bu2026Fixed", t, n_det=20 + t)
    return res


def test_stats_pooling_and_limit():
    import pandas as pd
    df = pd.DataFrame({"vt_gpc3_yr": [0.01, 0.03], "n_simulated": [100, 100], "n_detected": [1, 3]})
    p = pooled_vt(df)
    assert p["vt"] == pytest.approx(0.02)
    assert rate_upper_limit(p["vt"]) == pytest.approx(LN20 / 0.02)
    assert LN20 == pytest.approx(2.995732, rel=1e-6)


def test_build_write_and_load(tmp_path):
    res = _results(tmp_path)
    tables, manifest, errors = collect.build(res)
    assert errors == []
    assert len(tables["suite01_runs"]) == 3
    assert tables["suite01_texp_month"]["n_detected"].sum() == 20 + 21 + 22
    out = tmp_path / "snap.zip"
    collect.write_snapshot(tables, manifest, out)
    with zipfile.ZipFile(out) as zf:
        assert "manifest.json" in zf.namelist()
    snap = snapshot.load_snapshot(out)
    assert len(snap["suite01_runs"]) == 3
    assert snap.manifest["tables"]["suite01_runs"]["rows"] == 3


def test_cli_latest_timestamped_and_selection(tmp_path, monkeypatch):
    res = _results(tmp_path)
    out = tmp_path / "snapshots"
    monkeypatch.setattr(snapshot, "SNAPSHOT_DIR", out)
    assert collect.main(["--results-dir", str(res), "--out-dir", str(out)]) == 0
    assert (out / collect.LATEST_NAME).exists()
    assert collect.main(["--results-dir", str(res), "--out-dir", str(out), "--timestamped"]) == 0
    stamped = [p for p in out.glob("knrates_results_*.zip") if p.name != collect.LATEST_NAME]
    assert len(stamped) == 1
    stamp = stamped[0].stem.replace("knrates_results_", "")
    assert snapshot.load_snapshot(stamp[:8]).path == stamped[0]
    assert snapshot.load_snapshot("newest").path == stamped[0]
    assert snapshot.load_snapshot("latest").path == out / collect.LATEST_NAME
    # second run re-uses unchanged suites from the cache
    assert collect.main(["--results-dir", str(res), "--out-dir", str(out)]) == 0
    assert "suite01" in snapshot.load_snapshot("latest").manifest["reused_from_previous"]


def test_refuses_to_shrink_and_skips_corrupt_files(tmp_path):
    res = _results(tmp_path)
    out = tmp_path / "snapshots"
    assert collect.main(["--results-dir", str(res), "--out-dir", str(out)]) == 0
    before = (out / collect.LATEST_NAME).read_bytes()
    # a job dies mid-write: one result file is truncated
    _write_run(res, "Bu2026Fixed", 2, n_det=22, corrupt=True)
    assert collect.main(["--results-dir", str(res), "--out-dir", str(out), "--force"]) == 1
    assert (out / collect.LATEST_NAME).read_bytes() == before  # previous snapshot untouched
    tables, manifest, errors = collect.build(res, snapshot.load_snapshot(out / collect.LATEST_NAME), force=True)
    assert any("truncated" in s or "JSONDecodeError" in s for s in manifest["skipped_files"])
    assert any("refusing" in e for e in errors)


def test_rejects_impossible_counts(tmp_path):
    res = tmp_path / "results"
    _write_run(res, "Bu2026Fixed", 0, n_det=5)
    f = next((res / "01_large_scale_rate_limits" / "Bu2026Fixed").glob("*0_2026*.json"))
    d = json.loads(f.read_text())
    d["rate_summaries"][0]["n_detected"] = 5000  # > n_simulated
    f.write_text(json.dumps(d))
    _, _, errors = collect.build(res)
    assert any("n_detected > n_simulated" in e for e in errors)


def test_retired_population_may_disappear_but_others_may_not():
    from types import SimpleNamespace
    import pandas as pd

    def s3(pops):
        return pd.DataFrame([dict(population_type=p, criteria_regime="Baseline_ZTFReST", run_idx=i)
                             for p, n in pops.items() for i in range(n)])

    prev = SimpleNamespace(tables={"suite03_runs": s3({"BroadPrior_Isotropic": 3, "AT2017gfo_FixedView": 3})})
    _, errors, warnings = collect.validate_tables({"suite03_runs": s3({"AT2017gfo_FixedView": 3,
                                                                         "BroadPopulation_Isotropic": 3})}, prev)
    assert not [e for e in errors if "refusing" in e]
    assert any("retired population BroadPrior_Isotropic" in w for w in warnings)
    _, errors, _ = collect.validate_tables({"suite03_runs": s3({"AT2017gfo_FixedView": 2})}, prev)
    assert any("AT2017gfo_FixedView has 2 runs" in e for e in errors)


def test_snapshot_api_and_collect_validation_branches(tmp_path: Path):
    import pandas as pd

    snap = snapshot.Snapshot(
        tables={
            "suite01_runs": pd.DataFrame({"model": ["Bu2026Fixed", "Metzger"], "vt_gpc3_yr": [0.01, 0.02]}),
            "meta_only": pd.DataFrame({"x": [1]}),
        },
        manifest={"created_utc": "20261201T000000Z", "git": {"commit": "abcdef1234"}, "warnings": ["w1"], "skipped_files": ["s1"]},
        path=tmp_path / "snap.zip",
    )
    assert "suite01_runs" in snap
    assert snap.get("missing") is None
    with pytest.raises(KeyError):
        _ = snap["missing"]
    sub_list = snap.exclude_models(["Metzger"])
    assert sub_list["suite01_runs"]["model"].tolist() == ["Bu2026Fixed"]
    sub_pred = snap.exclude_models(lambda m: "Bu2026" in m)
    assert sub_pred["suite01_runs"]["model"].tolist() == ["Metzger"]
    desc = snap.describe()
    assert "snap.zip" in desc and "build warning" in desc and "skipped" in desc

    # Ambiguous and missing snapshot resolution
    (tmp_path / "knrates_results_20261201T000000Z.zip").write_bytes(b"")
    (tmp_path / "knrates_results_20261201T010000Z.zip").write_bytes(b"")
    old_dir = snapshot.SNAPSHOT_DIR
    try:
        snapshot.SNAPSHOT_DIR = tmp_path
        with pytest.raises(ValueError, match="ambiguous"):
            snapshot.load_snapshot("20261201")
        with pytest.raises(FileNotFoundError):
            snapshot.load_snapshot("20990101")
    finally:
        snapshot.SNAPSHOT_DIR = old_dir

    # Privacy violation check in collect.validate_tables
    _, priv_errors, _ = collect.validate_tables({"bad_tbl": pd.DataFrame({"forcediffimflux": [1.0]})})
    assert any("forbidden" in e for e in priv_errors)

    # _check_runs error/warning branches
    bad_df = pd.DataFrame([
        {
            "model": "Bu2026Fixed", "task_id": "0", "run_index": 0, "seed": 42,
            "file_timestamp": "2026-11-01_00:00:00",
            "n_simulated": 0, "n_detected": 0, "n_detected_sources_listed": 1,
            "efficiency": 0.5, "efficiency_file": 0.1,
            "vt_gpc3_yr": -1.0, "survey_duration_years": 50.0, "z_max": 0.15,
        },
        {
            "model": "Bu2026Fixed", "task_id": "0", "run_index": 0, "seed": 42,
            "file_timestamp": "2026-11-02_00:00:00",
            "n_simulated": 1000, "n_detected": 200, "n_detected_sources_listed": 200,
            "efficiency": 0.2, "efficiency_file": 0.2,
            "vt_gpc3_yr": 0.01, "survey_duration_years": 8.0, "z_max": 0.15,
        },
    ])
    errs, warns = [], []
    deduped = collect._check_runs("suite01_runs", bad_df, errs, warns)
    assert len(deduped) == 1
    assert any("non-positive n_simulated" in e for e in errs)
    assert any("non-finite or negative VT" in e for e in errs)
    assert any("disagree" in e for e in errs)
    assert any("implausible survey durations" in e for e in errs)
    assert any("share a random seed" in w for w in warns)
    assert any("dropped 1 older duplicate" in w for w in warns)

    # Paired seeds shared across distinct models (e.g., Suite 10 dust tiers) must not warn
    paired_df = pd.DataFrame([
        {
            "model": "Bu2026Fixed__NoHostDust", "task_id": "000", "run_index": 0, "seed": 20271217,
            "file_timestamp": "2026-12-09_05:00:00",
            "n_simulated": 1000, "n_detected": 100, "n_detected_sources_listed": 100,
            "efficiency": 0.1, "efficiency_file": 0.1,
            "vt_gpc3_yr": 0.01, "survey_duration_years": 8.0, "z_max": 0.15,
        },
        {
            "model": "Bu2026Fixed__sGRB_Fong2022", "task_id": "000", "run_index": 0, "seed": 20271217,
            "file_timestamp": "2026-12-09_05:00:01",
            "n_simulated": 1000, "n_detected": 80, "n_detected_sources_listed": 80,
            "efficiency": 0.08, "efficiency_file": 0.08,
            "vt_gpc3_yr": 0.008, "survey_duration_years": 8.0, "z_max": 0.15,
        },
    ])
    p_errs, p_warns = [], []
    collect._check_runs("suite10_runs", paired_df, p_errs, p_warns)
    assert not p_errs
    assert not any("share a random seed" in w for w in p_warns)

    # Missing required columns & suite02_fiducial count != 1 & --allow-shrink
    _, req_errs, _ = collect.validate_tables({
        "suite01_runs": pd.DataFrame({"model": ["M"]}),
        "suite02_fiducial": pd.DataFrame([
            {"model": "M", "overall_efficiency": 0.1, "effective_vt_gpc3_yr": 0.1},
            {"model": "M", "overall_efficiency": 0.1, "effective_vt_gpc3_yr": 0.1},
        ]),
    })
    assert any("missing columns" in e for e in req_errs)
    assert any("expected exactly one fiducial row" in e for e in req_errs)

    res = _results(tmp_path, n_runs=2)
    out = tmp_path / "snaps"
    assert collect.main(["--results-dir", str(res), "--out-dir", str(out)]) == 0
    for f in (res / "01_large_scale_rate_limits" / "Bu2026Fixed").glob("*.json"):
        if "task_1" in f.name:
            f.unlink()
    assert collect.main(["--results-dir", str(res), "--out-dir", str(out), "--force", "--allow-shrink"]) == 0


def test_collect_suite10_host_dust_and_analysis(tmp_path: Path):
    from knrates import analysis as A

    res = tmp_path / "results"
    tiers = [
        ("NoHostDust", 0.0, 0.0, 0.0, 100),
        ("sGRB_Fong2022", 0.05, 0.15, 1.5, 92),
        ("sGRB_DustyTail_Nugent2022", 0.20, 0.35, 2.5, 76),
        ("StarFormingDisk_HighDust", 0.50, 0.50, 3.0, 52),
    ]
    for bm in ("Bu2026Fixed", "Bu2026Vary"):
        scale = 1.0 if bm == "Bu2026Fixed" else 0.3
        for tier, mean_av, std_av, max_av, n_det_base in tiers:
            label = f"{bm}__{tier}"
            d = res / "10_host_dust_systematics" / label
            d.mkdir(parents=True, exist_ok=True)
            n_det = int(round(n_det_base * scale))
            n_sim = 1000
            eff = n_det / n_sim
            f = d / f"ztf_{label}_1k_task_000_run_0_2026-12-08_12:00:00.json"
            payload = {
                "type": "SimulationResult",
                "n_simulated": n_sim,
                "n_detected": n_det,
                "rate_summaries": [{
                    "transient_type": "Kilonova",
                    "volumetric_rate": 1000.0,
                    "overall_efficiency": round(eff, 5),
                    "n_simulated": n_sim,
                    "n_detected": n_det,
                    "z_max": 0.15,
                    "survey_omega_sr": 8.2,
                    "survey_duration_years": 8.0,
                    "effective_vt_gpc3_yr": eff * 0.10,
                }],
                "detected_sources": [],
            }
            f.write_text(json.dumps(payload))
            meta = {
                "suite": "10",
                "model": label,
                "base_model": bm,
                "dust_tier": tier,
                "host_av_mean": mean_av,
                "host_av_std": std_av,
                "host_av_max": max_av,
                "detected_host_av_mean": mean_av * 0.8,
                "n_transients": n_sim,
                "run_index": 0,
                "task_id": "000",
                "seed": 123,
                "z_max": 0.15,
            }
            Path(f"{f}.metadata.json").write_text(json.dumps(meta))

    tables, manifest, errors = collect.build(res)
    assert errors == []
    assert "suite10_runs" in tables
    assert len(tables["suite10_runs"]) == 8
    df_dust = A.host_dust_sensitivity(tables["suite10_runs"])
    assert len(df_dust) == 8
    fix_nodust = df_dust[(df_dust["base_model"] == "Bu2026Fixed") & (df_dust["dust_tier"] == "NoHostDust")].iloc[0]
    fix_sf = df_dust[(df_dust["base_model"] == "Bu2026Fixed") & (df_dust["dust_tier"] == "StarFormingDisk_HighDust")].iloc[0]
    assert fix_nodust["vt_ratio_vs_nodust"] == pytest.approx(1.0)
    assert fix_nodust["r95_inflation_pct"] == pytest.approx(0.0)
    assert fix_sf["vt_ratio_vs_nodust"] == pytest.approx(0.52)
    assert fix_sf["r95_inflation_pct"] > 90.0
