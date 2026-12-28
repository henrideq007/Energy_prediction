"""Physical limits of the forecasts: no negative production, no solar production in the dark (D-37)."""

import copy

import numpy as np
import pandas as pd
import pytest

from energy_forecast.config import Config, load_config
from energy_forecast.data.synthetic import make_synthetic
from energy_forecast.postprocess import apply_physical_limits, is_dark, sun_elevation

TZ = "Europe/Brussels"


def local_day(day: str) -> pd.DatetimeIndex:
    start = pd.Timestamp(day, tz=TZ)
    return pd.date_range(start, start + pd.DateOffset(days=1), freq="1h", inclusive="left").tz_convert("UTC")


# Brussels sunrise and sunset: 08:45-16:39 in winter, 05:29-22:00 in summer, 07:42-20:00 before the clock change
@pytest.mark.parametrize("day, first, last", [("2026-12-21", 8, 16), ("2026-06-21", 5, 21), ("2026-03-29", 7, 20)])
def test_daylight_hours(day, first, last):
    hours = local_day(day)
    lit = hours[~is_dark(hours)].tz_convert(TZ).hour
    assert (lit.min(), lit.max()) == (first, last) and len(lit) == last - first + 1


def test_noon_elevation_at_the_solstice():
    noon = pd.date_range("2026-06-21 11:00", "2026-06-21 12:30", freq="1min", tz="UTC")
    assert sun_elevation(noon).max() == pytest.approx(90 - 50.5 + 23.44, abs=0.05)


def test_dark_hours_do_not_depend_on_the_time_zone_of_the_index():
    hours = local_day("2026-10-25")                       # 25-h day
    assert len(hours) == 25
    np.testing.assert_array_equal(is_dark(hours), is_dark(hours.tz_convert(TZ)))


def test_solar_is_zero_in_the_dark_only():
    p = pd.Series(60.0, index=local_day("2026-12-28"))
    out = apply_physical_limits(p, "gen_solar")
    dark = is_dark(p.index)
    assert (out[dark] == 0).all() and (out[~dark] == 60).all() and 0 < dark.sum() < 24


def test_other_targets():
    p = pd.Series([-5.0] * 12 + [60.0] * 12, index=local_day("2026-12-28"))
    for target in ("gen_wind", "gen_total"):
        assert apply_physical_limits(p, target).tolist() == [0.0] * 12 + [60.0] * 12   # nights are kept
    pd.testing.assert_series_equal(apply_physical_limits(p, "price_da"), p)             # prices can be negative


def test_missing_forecast_is_not_turned_into_zero():
    p = pd.Series(np.nan, index=local_day("2026-12-28"))
    assert apply_physical_limits(p, "gen_solar").isna().all()


def test_backtest_predictions_are_zero_in_the_dark(tmp_path):
    from energy_forecast.backtest import run_backtest

    raw = copy.deepcopy(load_config().raw)
    raw["paths"]["reports_dir"] = str(tmp_path)
    raw["split"]["backtest"].update(first_test_month="2025-03", n_folds=1)
    run_backtest(Config(raw), make_synthetic("2025-01-01", "2025-04-02"), targets=["gen_solar"], models=["ridge"])
    p = pd.read_parquet(tmp_path / "predictions_gen_solar.parquet")["ridge"].dropna()
    dark = is_dark(p.index)
    assert dark.any() and (p[dark] == 0).all() and p[~dark].max() > 100
