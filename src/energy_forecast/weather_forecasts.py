"""Archived weather forecasts, as they stood at the issue time: what do the backtests gain from observed weather?

The dataset holds ERA5 (observed) weather, but the live job reads a weather forecast. This module turns the archived
00:00 UTC run of D-1 into the same `w_*` columns. Upload times on the public AWS buckets (nine dates, Nov 2025 - Dec 2026): GFS up to lead 48 h
by 04:03 UTC, ECMWF ensemble by 07:42 UTC. The issue time, 11:00 Brussels, is 09:00 UTC in summer and 10:00 in winter.
Sources and results: reports/weather_forecast_cost/README.md.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from energy_forecast.postprocess import sun_elevation

VARIABLES = ("temperature_2m", "wind_speed_100m", "shortwave_radiation", "cloud_cover")
KMH = 3.6                 # the dataset stores wind in km/h (Open-Meteo default), the archives in m/s
RESET_H = 6               # GFS averages restart every 6 hours of lead time


def hourly_from_running_mean(mean: pd.Series, lead: pd.Series, run: list[pd.Series]) -> pd.Series:
    """Mean of each hour from a mean that runs since the last multiple of RESET_H.

    Rows in ascending lead within each `run` (the keys of one run at one place).
    """
    k = (lead - 1) % RESET_H + 1          # hours covered by the running mean
    before = mean.groupby(run, sort=False).shift(1).where(k > 1, 0.0)
    return k * mean - (k - 1) * before


def for_delivery_day(runs: pd.DataFrame, tz: str = "Europe/Brussels") -> pd.DataFrame:
    """Keep, for each 00 UTC run of day D-1, only the hours of local day D. Adds `time` (UTC)."""
    time = pd.DatetimeIndex(runs["init"] + pd.to_timedelta(runs["lead"], unit="h")).tz_localize("UTC").as_unit("us")
    day = time.tz_convert(tz).tz_localize(None).normalize()
    if not (runs["init"].dt.hour == 0).all():
        raise ValueError("only 00 UTC runs were checked to be out before the 11:00 issue time")
    keep = day == pd.DatetimeIndex(runs["init"]) + pd.Timedelta(days=1)
    return runs.assign(time=time)[keep]


def to_columns(tidy: pd.DataFrame) -> pd.DataFrame:
    """Rows (time, loc) x VARIABLES -> the dataset's `w_<loc>_<variable>` columns on a UTC index."""
    wide = tidy.pivot(index="time", columns="loc", values=[v for v in VARIABLES if v in tidy])
    wide.columns = [f"w_{loc}_{v}" for v, loc in wide.columns]
    return wide.sort_index()


def gfs_weather(raw: pd.DataFrame, tz: str = "Europe/Brussels") -> pd.DataFrame:
    """GFS archive rows (init, lead, loc + GFS names) -> `w_*` forecast columns."""
    d = raw.sort_values(["loc", "init", "lead"]).reset_index(drop=True)
    for src, dst in (("downward_short_wave_radiation_flux_surface", "shortwave_radiation"),
                     ("total_cloud_cover_atmosphere", "cloud_cover")):
        d[dst] = hourly_from_running_mean(d[src], d["lead"], [d["loc"], d["init"]])
        d[dst] = d[dst].clip(0, 100 if dst == "cloud_cover" else None)
    d["wind_speed_100m"] = np.hypot(d["wind_u_100m"], d["wind_v_100m"]) * KMH
    return to_columns(for_delivery_day(d, tz))


def icon_weather(raw: pd.DataFrame, tz: str = "Europe/Brussels") -> pd.DataFrame:
    """ICON-EU archive rows -> `w_*` forecast columns, without wind (the archive has no 100 m wind)."""
    d = raw.copy()
    d["shortwave_radiation"] = (d["downward_direct_short_wave_radiation_flux_surface"]
                                + d["downward_diffuse_short_wave_radiation_flux_surface"])
    d["cloud_cover"] = d["total_cloud_cover_atmosphere"]
    return to_columns(for_delivery_day(d, tz))


def ecmwf_weather(raw: pd.DataFrame, locations: dict[str, list[float]], tz: str = "Europe/Brussels") -> pd.DataFrame:
    """ECMWF ensemble control run, every 3 hours -> hourly `w_*` forecast columns.

    Temperature, wind and cloud are interpolated; each 3-hour mean of sunshine is spread like the height of the sun.
    """
    src = raw.assign(wind_speed_100m=np.hypot(raw["wind_u_100m"], raw["wind_v_100m"]) * KMH,
                     cloud_cover=raw["total_cloud_cover_atmosphere"],
                     shortwave_radiation=raw["downward_short_wave_radiation_flux_surface"])
    leads = pd.RangeIndex(int(raw["lead"].max()) + 1, name="lead")
    parts = []
    for loc, (lat, lon) in locations.items():
        cube = src[src["loc"] == loc].pivot(index="lead", columns="init", values=list(VARIABLES))
        hourly = cube.reindex(leads).interpolate(limit_area="inside")
        # a value at lead h is the mean of the hour before it, as in the dataset
        sun = cube["shortwave_radiation"].reindex(leads).bfill()
        times = [pd.DatetimeIndex(sun.columns).tz_localize("UTC") + pd.Timedelta(hours=h - 0.5) for h in leads]
        height = pd.DataFrame([np.sin(np.radians(sun_elevation(t, lat, lon))).clip(0) for t in times], leads, sun.columns)
        block = (leads - 1) // 3
        mean_height = height.groupby(block).transform("mean")
        spread = (sun * height / mean_height).where(mean_height > 0, sun)
        long = hourly.stack("init", future_stack=True)
        long["shortwave_radiation"] = spread.stack(future_stack=True)
        parts.append(long.reset_index().assign(loc=loc))
    return to_columns(for_delivery_day(pd.concat(parts, ignore_index=True), tz))


def with_weather(df: pd.DataFrame, forecast: pd.DataFrame) -> pd.DataFrame:
    """`df` with the columns of `forecast` in place of the observed ones, only where the forecast has a value."""
    out = df.copy()
    f = forecast.reindex(df.index)
    for c in f.columns.intersection(df.columns):
        out[c] = f[c].where(f[c].notna(), df[c])
    return out


def forecast_quality(df: pd.DataFrame, forecast: pd.DataFrame) -> pd.DataFrame:
    """Error of each forecast column against the observed weather in the dataset."""
    rows = []
    for c in forecast.columns.intersection(df.columns):
        e = (forecast[c].reindex(df.index) - df[c]).dropna()
        rows.append({"column": c, "hours": len(e), "MAE": e.abs().mean(), "bias": e.mean(),
                     "corr": forecast[c].reindex(e.index).corr(df[c].reindex(e.index))})
    return pd.DataFrame(rows)


def average_with(forecast: pd.Series, other: pd.Series) -> pd.Series:
    """Plain mean of two forecasts; `forecast` alone where `other` has no value."""
    return ((forecast + other) / 2).where(other.notna(), forecast)


def week_interval(gain: pd.Series, tz: str, draws: int = 2000) -> tuple[float, float]:
    """95% interval of a mean hourly difference, resampling whole weeks (errors of neighbouring days are related)."""
    week = gain.groupby(gain.index.tz_convert(tz).tz_localize(None).to_period("W")).agg(["sum", "size"]).to_numpy()
    pick = np.random.default_rng(0).integers(0, len(week), (draws, len(week)))
    means = week[pick, 0].sum(axis=1) / week[pick, 1].sum(axis=1)
    return tuple(np.quantile(means, [0.025, 0.975]))
