"""One-call setup for the analysis notebooks.

Typical first cell::

    import sys; from pathlib import Path
    ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "knrates").is_dir())
    sys.path.insert(0, str(ROOT))
    for m in [m for m in list(sys.modules) if m.split(".")[0] == "knrates"]:
        del sys.modules[m]          # always use the repository copy (a kernel may predate a git pull)
    from knrates import notebook as NB, figures as F, analysis as A, plotting as P, literature as L
    ctx = NB.setup("latest")

``ctx`` carries the snapshot and the Suite 01 (+ optional Suite 07) tables that most sections need, plus
``ctx.save(fig, name)``, which writes PDF+PNG only when ``save_figures`` is on.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import io
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import zipfile

import numpy as np
import pandas as pd

from . import analysis as A
from . import plotting as P
from .snapshot import REPO_ROOT, Snapshot, load_snapshot
from .stats import _is_bool_like, validate_eps_pipe, validate_eps_pipe_err

FORBIDDEN_COLUMNS = frozenset({
    "forcediffimflux", "forcediffimfluxunc", "psfflux", "psffluxerr",
    "magpsf", "sigmapsf", "candid", "prv_candidates", "fp_hists",
})


def load_search_snapshot(which: Optional[Union[str, Path]] = "auto") -> Optional[Snapshot]:
    """Load the companion archival-search snapshot (``knsearch_results_latest.zip``) if available.

    Resolution order when ``which == 'auto'``:
      1. ``$KNRATES_SEARCH_SNAPSHOT`` environment variable (if set);
      2. ``<kn-rates>/snapshots/knsearch_results_latest.zip`` (local copy);
      3. ``<kn-rates>/../real-ztf-search/snapshots/knsearch_results_latest.zip`` (sibling checkout).

    Returns ``None`` cleanly when ``which == 'auto'`` and no search snapshot is present on disk, so
    simulation-only workflows continue to run anywhere.
    """
    if which is None or str(which).lower() == "none":
        return None

    candidates: List[Path] = []
    if str(which) == "auto":
        env_p = os.environ.get("KNRATES_SEARCH_SNAPSHOT")
        if env_p:
            candidates.append(Path(env_p))
        candidates.append(REPO_ROOT / "snapshots" / "knsearch_results_latest.zip")
        candidates.append(REPO_ROOT.parent / "real-ztf-search" / "snapshots" / "knsearch_results_latest.zip")
        path = next((p for p in candidates if p.exists()), None)
        if path is None:
            return None
    else:
        path = Path(which)
        if not path.exists():
            raise FileNotFoundError(f"search snapshot not found at {path}")

    tables: Dict[str, pd.DataFrame] = {}
    with zipfile.ZipFile(path) as zf:
        if zf.testzip() is not None:
            raise RuntimeError(f"search snapshot zip integrity check failed: {path}")
        manifest = json.loads(zf.read("manifest.json"))
        for name in zf.namelist():
            if name.endswith(".csv"):
                data = zf.read(name)
                tname = name[:-4]
                df = (
                    pd.read_csv(io.BytesIO(data), dtype={"run_id": str}, low_memory=False)
                    if data.strip()
                    else pd.DataFrame()
                )
                bad = [c for c in df.columns if str(c).strip().lower() in FORBIDDEN_COLUMNS]
                if bad:
                    raise ValueError(f"search snapshot table {tname!r} contains forbidden private columns: {bad}")
                tables[tname] = df
    return Snapshot(tables=tables, manifest=manifest, path=path)


def _coerce_nonneg_int(val: Any, label: str) -> int:
    if _is_bool_like(val):
        raise ValueError(f"{label} must be a non-negative integer, got bool {val!r}")
    if isinstance(val, (int, np.integer)):
        iv = int(val)
        if iv < 0:
            raise ValueError(f"{label} must be >= 0, got {val!r}")
        return iv
    try:
        fv = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a non-negative integer, got {val!r}") from exc
    if not math.isfinite(fv) or fv < 0 or not fv.is_integer():
        raise ValueError(f"{label} must be a non-negative integer, got {val!r}")
    return int(fv)


def _select_named_row(df: pd.DataFrame, table_name: str, name: Optional[str]) -> pd.Series:
    if name is not None:
        if "name" not in df.columns:
            raise ValueError(f"{table_name} has no 'name' column to match {name!r}")
        sub = df[df["name"].astype(str) == str(name)]
        if sub.empty:
            avail = df["name"].astype(str).tolist()
            raise ValueError(f"No row named {name!r} in {table_name}; available: {avail}")
        if len(sub) > 1:
            raise ValueError(f"Multiple rows named {name!r} in {table_name}")
        return sub.iloc[0]
    if len(df) > 1:
        avail = df["name"].astype(str).tolist() if "name" in df.columns else list(range(len(df)))
        raise ValueError(f"Multiple rows in {table_name} ({avail}); pass name=... explicitly")
    return df.iloc[0]


def extract_search_efficiency(search_snap: Optional[Snapshot], name: Optional[str] = None) -> Dict[str, Any]:
    """Extract ``(eps_pipe, eps_pipe_err, n_obs)`` from a ``knsearch`` snapshot.

    Search order for efficiency:
      1. ``synthesis_efficiency`` table (canonical ``knsearch.collect`` output);
      2. ``efficiency`` table fallback;
      3. ``manifest["efficiency"]`` dict fallback.

    Search order for Stage E observed count ``n_obs``:
      1. ``synthesis_stage_e`` table;
      2. ``stage_e`` table fallback;
      3. ``manifest["stage_e"]`` dict fallback.

    Returns backward-compatible defaults ``eps_pipe=1.0, eps_pipe_err=0.0, n_obs=0, present=False``
    when the snapshot or efficiency entries are absent.
    """
    if search_snap is None:
        return {"eps_pipe": 1.0, "eps_pipe_err": 0.0, "n_obs": 0, "present": False, "name": None}

    eps_pipe = 1.0
    eps_pipe_err = 0.0
    eff_present = False
    resolved_name: Optional[str] = None

    eff_df = None
    for tname in ("synthesis_efficiency", "efficiency"):
        if tname in search_snap and len(search_snap[tname]) > 0:
            eff_df = search_snap[tname]
            eff_table_name = tname
            break

    if eff_df is not None:
        row = _select_named_row(eff_df, eff_table_name, name)
        if "eps_pipe" not in row.index or pd.isna(row["eps_pipe"]):
            raise ValueError(f"{eff_table_name} row is missing 'eps_pipe'")
        eps_pipe = validate_eps_pipe(row["eps_pipe"])
        raw_err = row.get("eps_pipe_err", 0.0)
        if raw_err is None or pd.isna(raw_err):
            eps_pipe_err = 0.0
        else:
            eps_pipe_err = validate_eps_pipe_err(raw_err)
        eff_present = True
        if "name" in row.index and pd.notna(row["name"]):
            resolved_name = str(row["name"])
    elif isinstance(search_snap.manifest.get("efficiency"), dict) and "eps_pipe" in search_snap.manifest["efficiency"]:
        m_eff = search_snap.manifest["efficiency"]
        eps_pipe = validate_eps_pipe(m_eff["eps_pipe"])
        raw_err = m_eff.get("eps_pipe_err", 0.0)
        if raw_err is not None:
            eps_pipe_err = validate_eps_pipe_err(raw_err)
        eff_present = True
        resolved_name = str(m_eff["name"]) if m_eff.get("name") is not None else name

    n_obs = 0
    se_present = False
    se_df = None
    for tname in ("synthesis_stage_e", "stage_e"):
        if tname in search_snap and len(search_snap[tname]) > 0:
            se_df = search_snap[tname]
            se_table_name = tname
            break

    if se_df is not None:
        row_se = _select_named_row(se_df, se_table_name, name)
        if "n_obs" in row_se.index and pd.notna(row_se["n_obs"]):
            n_obs = _coerce_nonneg_int(row_se["n_obs"], "n_obs")
            se_present = True
    elif isinstance(search_snap.manifest.get("stage_e"), dict) and "n_obs" in search_snap.manifest["stage_e"]:
        n_obs = _coerce_nonneg_int(search_snap.manifest["stage_e"]["n_obs"], "n_obs")
        se_present = True

    return {
        "eps_pipe": float(eps_pipe),
        "eps_pipe_err": float(eps_pipe_err),
        "n_obs": int(n_obs),
        "present": bool(eff_present or se_present),
        "name": resolved_name,
    }


@dataclass
class Context:
    snap: Snapshot
    runs: pd.DataFrame          # per-realisation results (Suite 01, plus Suite 07 if requested)
    tm: pd.DataFrame            # recovered injections per explosion month
    zh: pd.DataFrame            # recovered injections per redshift bin
    src: pd.DataFrame           # recovered sources (inclination, distance, light-curve sampling)
    lim: pd.DataFrame           # pooled ideal limits, one row per model (indexed by model)
    models: List[str]
    search_snap: Optional[Snapshot] = None
    save_figures: bool = False
    fig_dir: Path = field(default_factory=lambda: REPO_ROOT / "figures")
    eps_pipe: float = 1.0
    eps_pipe_err: float = 0.0
    n_obs: int = 0
    lim_obs: Optional[pd.DataFrame] = None
    snapshot_spec: Union[str, Path] = "latest"
    style: str = "notebook"
    labels: str = "working"
    include_suite07: bool = False
    include_metzger: bool = False
    _metzger_ctx: Optional["Context"] = field(default=None, init=False, repr=False)

    def save(self, fig, name: str) -> None:
        if self.save_figures:
            for p in P.savefig(fig, name, self.fig_dir):
                print("saved", Path(p).relative_to(REPO_ROOT))

    def with_metzger(self) -> "Context":
        """Return a sibling ``include_metzger=True`` context cached lazily for quiet overlay exports."""
        if self.include_metzger:
            return self
        if self._metzger_ctx is None:
            self._metzger_ctx = setup(
                snapshot=self.snapshot_spec,
                search_snapshot=None,
                style=self.style,
                labels=self.labels,
                include_metzger=True,
                include_suite07=self.include_suite07,
                save_figures=False,
                fig_dir=str(self.fig_dir / "with_metzger"),
                quiet=True,
            )
            self._metzger_ctx.search_snap = self.search_snap
            self._metzger_ctx.eps_pipe = self.eps_pipe
            self._metzger_ctx.eps_pipe_err = self.eps_pipe_err
            self._metzger_ctx.n_obs = self.n_obs
            self._metzger_ctx.lim_obs = A.headline_limits(
                self._metzger_ctx.runs,
                self._metzger_ctx.models,
                eps_pipe=self.eps_pipe,
                eps_pipe_err=self.eps_pipe_err,
                n_obs=self.n_obs,
            ).set_index("model")
        return self._metzger_ctx

    def save_quiet_metzger(self, name: str, builder) -> None:
        """Silently build and save a secondary ``with_metzger`` plot without stdout or inline display."""
        if os.environ.get("KNRATES_SKIP_QUIET_METZGER") == "1":
            return
        import matplotlib.pyplot as plt

        ctx_m = self.with_metzger()
        was_interactive = plt.isinteractive()
        plt.ioff()
        old_mode = P.LABEL_MODE
        old_disambig = P.DISAMBIGUATE
        fig = None
        try:
            P.use_style(self.style)
            P.set_label_mode(self.labels)
            P.DISAMBIGUATE = self.include_suite07
            out = builder(ctx_m)
            fig = out[0] if isinstance(out, tuple) else out
            if fig is not None:
                P.savefig(fig, name, self.fig_dir / "with_metzger")
        finally:
            if fig is not None:
                plt.close(fig)
            P.set_label_mode(old_mode)
            P.DISAMBIGUATE = old_disambig
            if was_interactive:
                plt.ion()


def _cat(snap: Snapshot, name: str, with07: bool) -> pd.DataFrame:
    parts = [snap.get(f"suite01_{name}", pd.DataFrame())]
    if with07:
        parts.append(snap.get(f"suite07_{name}", pd.DataFrame()))
    return pd.concat([p for p in parts if len(p)], ignore_index=True) if any(len(p) for p in parts) else parts[0]


def setup(snapshot: str = "latest", *, search_snapshot: Optional[Union[str, Path]] = "auto",
          style: str = "notebook", labels: str = "working",
          include_metzger: bool = False, include_suite07: bool = False, save_figures: bool = False,
          fig_dir: Optional[str] = None, quiet: bool = False) -> Context:
    """Load simulation (+ optional archival search) snapshots and apply the standard model selection.

    By default only the Suite 01 POSSIS models are kept: the one-zone Metzger models are dropped
    (``include_metzger``) and the Suite 07 GW170817 parameter set, which differs from Suite 01 only by 0.1 dex in
    the dynamical ejecta mass, is dropped (``include_suite07``).
    """
    P.use_style(style)
    P.set_label_mode(labels)
    P.DISAMBIGUATE = include_suite07   # with one parameter set the labels need no suite / M_dyn tag
    pd.set_option("display.width", 160, "display.max_columns", 40, "display.float_format", "{:.4g}".format)
    snap = load_snapshot(snapshot)
    if not include_metzger:
        snap = snap.exclude_models(lambda m: "Metzger" in m)
    if not include_suite07:
        snap = snap.exclude_models(lambda m: m.startswith("GW170817_"))
    runs = _cat(snap, "runs", include_suite07)
    models = [m for m in P.MODEL_STYLE if m in set(runs.get("model", []))]
    s_snap = load_search_snapshot(search_snapshot)
    eff = extract_search_efficiency(s_snap)
    lim_ideal = A.headline_limits(runs, models).set_index("model")
    lim_obs = A.headline_limits(
        runs,
        models,
        eps_pipe=eff["eps_pipe"],
        eps_pipe_err=eff["eps_pipe_err"],
        n_obs=eff["n_obs"],
    ).set_index("model")
    ctx = Context(snap=snap, runs=runs, tm=_cat(snap, "texp_month", include_suite07),
                  zh=_cat(snap, "z_hist", include_suite07), src=_cat(snap, "sources", include_suite07),
                  lim=lim_ideal, models=models,
                  search_snap=s_snap, save_figures=save_figures,
                  fig_dir=REPO_ROOT / (fig_dir or "figures"),
                  eps_pipe=eff["eps_pipe"], eps_pipe_err=eff["eps_pipe_err"], n_obs=eff["n_obs"],
                  lim_obs=lim_obs,
                  snapshot_spec=snapshot, style=style, labels=labels,
                  include_suite07=include_suite07, include_metzger=include_metzger)
    if not quiet:
        print(snap.label)
        if s_snap is not None:
            print(s_snap.label)
        print("models:", ", ".join(models))
    return ctx


def md(text: str) -> None:
    """Render a Markdown string in the notebook (prints it elsewhere)."""
    try:
        from IPython.display import Markdown, display
        display(Markdown(text))
    except ImportError:  # pragma: no cover
        print(text)


def finding(text: str) -> None:
    """Render one computed result line, visually set apart from the code output."""
    md("> **Result.** " + text)


def all_limits(snapshot: str = "latest") -> pd.DataFrame:
    """Pooled limits of every fixed-parameter model (Suites 01 and 07, Metzger included), indexed by model.

    Unlike :func:`setup` this leaves the plotting style and labels untouched.
    """
    snap = load_snapshot(snapshot)
    runs = pd.concat([d for d in (snap.get("suite01_runs"), snap.get("suite07_runs")) if d is not None and len(d)],
                     ignore_index=True)
    return A.headline_limits(runs).set_index("model")
