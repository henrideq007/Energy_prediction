"""Physical limits applied to every forecast, in the backtest and live (D-37).

Production is never negative, and solar production is zero while the sun is below the horizon: the models only
learn that approximately and leave a few MW, sometimes tens of MW, in the dark hours.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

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
