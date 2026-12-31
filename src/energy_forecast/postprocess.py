"""Steps applied to every forecast, in the backtest and live (D-37).

Wind and solar are first averaged with Elia's own 11AM forecast (D-38, `average_with_elia`).
Production is never negative, and solar production is zero while the sun is below the horizon: the models only
learn that approximately and leave a few MW, sometimes tens of MW, in the dark hours.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from energy_forecast.features import SOLAR_FC, WIND_FC

ELIA_FORECAST = {"gen_wind": WIND_FC, "gen_solar": SOLAR_FC}
BASELINES = ("naive_day", "seasonal_naive_week", "tso_forecast", "elia_11am")   # references: never mixed

BELGIUM = (50.5, 4.5)      # latitude, longitude of the middle of the country (degrees)
SUNRISE_ELEVATION = -0.83  # degrees: upper edge of the sun on the horizon, with refraction
STEP_MIN = 5               # the sun is checked every 5 minutes of the delivery hour


def sun_elevation(times: pd.DatetimeIndex, lat: float = BELGIUM[0], lon: float = BELGIUM[1]) -> np.ndarray:
    """Height of the centre of the sun above the horizon, in degrees, without refraction.

    Low-precision formulas of the Astronomical Almanac (error about 0.01 degree between 1950 and 2050).
    """
    days = (times.tz_convert("UTC") - pd.Timestamp("2000-01-01 12:00", tz="UTC")) / pd.Timedelta(days=1)
    n = np.asarray(days, dtype=float)
    anomaly = np.radians(357.528 + 0.9856003 * n)
    ecliptic_lon = np.radians(280.460 + 0.9856474 * n + 1.915 * np.sin(anomaly) + 0.020 * np.sin(2 * anomaly))
    obliquity = np.radians(23.439 - 0.0000004 * n)
    right_ascension = np.arctan2(np.cos(obliquity) * np.sin(ecliptic_lon), np.cos(ecliptic_lon))
    declination = np.arcsin(np.sin(obliquity) * np.sin(ecliptic_lon))
    sidereal = np.radians(15 * (18.697374558 + 24.06570982441908 * n) + lon)
    phi, hour_angle = np.radians(lat), sidereal - right_ascension
    return np.degrees(np.arcsin(np.sin(phi) * np.sin(declination)
                                + np.cos(phi) * np.cos(declination) * np.cos(hour_angle)))


def is_dark(hours: pd.DatetimeIndex) -> np.ndarray:
    """True for each delivery hour (labelled by its start) during which the sun never rises above the horizon."""
    offsets = range(0, 61, STEP_MIN)
    highest = np.max([sun_elevation(hours + pd.Timedelta(minutes=m)) for m in offsets], axis=0)
    return highest < SUNRISE_ELEVATION


def apply_physical_limits(forecast: pd.Series, target: str) -> pd.Series:
    """`forecast` of `target`, indexed by delivery hour, within what is physically possible. Prices are unchanged."""
    if not target.startswith("gen_"):
        return forecast
    out = forecast.clip(lower=0)
    if target == "gen_solar":
        out = out.mask(is_dark(out.index) & out.notna(), 0.0)  # a missing forecast stays visible as missing
    return out


def elia_values(inputs: pd.DataFrame, target: str) -> pd.Series:
    """Elia's 11AM forecast of `target` in the model `inputs`; NaN where there is none (synthetic data has no Elia column).

    A day of solar at 0 throughout is a gap in Elia's data (8 days between Oct 2020 and June 2023), not a forecast.
    """
    column = ELIA_FORECAST[target]
    if column not in inputs:
        return pd.Series(np.nan, index=inputs.index)
    elia = inputs[column]
    if target == "gen_solar":
        day = elia.index.tz_convert("Europe/Brussels").date
        elia = elia.where(elia.groupby(day).transform("max") > 0)
    return elia


def average_with_elia(forecast: pd.Series, inputs: pd.DataFrame, target: str, model: str, weights: Mapping[str, float] | None) -> pd.Series:
    """`forecast` averaged with Elia's 11AM forecast, read in the model `inputs` (D-38). `weights`: Elia's share per target.

    Baselines and targets without a weight are unchanged, and so are hours for which Elia has no value.
    """
    share = (weights or {}).get(target, 0)
    if not share or model in BASELINES or target not in ELIA_FORECAST:
        return forecast
    elia = elia_values(inputs, target).reindex(forecast.index)
    return ((1 - share) * forecast + share * elia).where(elia.notna(), forecast)


def finalise(forecast: pd.Series, inputs: pd.DataFrame, target: str, model: str, weights: Mapping[str, float] | None) -> pd.Series:
    """Model output -> issued forecast, the same in the backtest and live."""
    ours = apply_physical_limits(forecast, target)
    return apply_physical_limits(average_with_elia(ours, inputs, target, model, weights), target)
