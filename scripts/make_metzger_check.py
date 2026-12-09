#!/usr/bin/env python3
"""Light-curve check of survey_sim's 300-shell Metzger models against AT2017gfo.

Writes to results/model_lightcurves/ (picked up by ``python -m knrates.collect --suites models``):
  * metzger_lightcurves.csv   -- survey_sim's Metzger light curves (absolute AB mag, g/r/i, no extinction), computed
                                 via ``survey_sim.MetzgerKNModel.evaluate_abs_mags``
  * at2017gfo_photometry.csv  -- PS1 g/r/i photometry of AT2017gfo as absolute magnitudes (data/at2017gfo/)
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "model_lightcurves"
D_L_MPC = 40.7                                   # Cantiello et al. 2018 (knrates.literature.AT2017GFO)
T0 = pd.Timestamp("2017-08-17T12:41:04.4")       # GW170817 merger time (UTC)

METZGER_PARAM_SETS = [
    ("metzger_fiducial_k1", 0.060, 0.15, 1.0),
    ("metzger_blue_k0.5", 0.020, 0.25, 0.5),
    ("metzger_mean_k1", 0.040, 0.15, 1.0),
]


def metzger_curves() -> pd.DataFrame:
    from survey_sim import MetzgerKNModel

    kn = MetzgerKNModel()
    times = np.geomspace(0.1, 25.0, 300).tolist()
    bands = ["g", "r", "i"]
    rows = []
    for name, mej, vej, kappa in METZGER_PARAM_SETS:
        mags = kn.evaluate_abs_mags(mej, vej, kappa, times, bands)
        for band in bands:
            for t, m in zip(times, mags[band]):
                rows.append({
                    "param_set": name,
                    "inclination_deg": np.nan,
                    "band": band,
                    "t_days": round(float(t), 5),
                    "abs_mag": round(float(m), 4),
                })
    return pd.DataFrame(rows)


def at2017gfo_photometry() -> pd.DataFrame:
    ph = pd.read_csv(ROOT / "data" / "at2017gfo" / "AT2017gfo_corrected_nmma.dat", sep=r"\s+",
                     names=["utc", "filter", "mag", "mag_err"])
    ph = ph[ph["filter"].isin(["ps1::g", "ps1::r", "ps1::i"]) & (ph.mag_err < 0.5)].copy()
    ph["band"] = ph["filter"].str[-1]
    ph["t_days"] = (pd.to_datetime(ph.utc) - T0).dt.total_seconds() / 86400
    ph["abs_mag"] = ph.mag - 5 * np.log10(D_L_MPC * 1e6 / 10)
    ph["param_set"] = "AT2017gfo_PS1"
    return ph[["param_set", "band", "t_days", "abs_mag", "mag_err"]].sort_values(["band", "t_days"])


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    m = metzger_curves()
    m.to_csv(OUT / "metzger_lightcurves.csv", index=False)
    print(f"wrote {len(m)} rows -> {OUT / 'metzger_lightcurves.csv'}")
    a = at2017gfo_photometry()
    a.to_csv(OUT / "at2017gfo_photometry.csv", index=False)
    print(f"wrote {len(a)} rows -> {OUT / 'at2017gfo_photometry.csv'}")
