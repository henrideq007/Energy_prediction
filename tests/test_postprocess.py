"""Physical limits of the forecasts: no negative production, no solar production in the dark (D-37)."""

import copy

import numpy as np
import pandas as pd
import pytest

from energy_forecast.config import Config, load_config
from energy_forecast.data.synthetic import make_synthetic
from energy_forecast.features import SOLAR_FC, WIND_FC
from energy_forecast.postprocess import apply_physical_limits, finalise, is_dark, sun_elevation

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


W = {"gen_wind": 0.5, "gen_solar": 0.5}


def test_wind_is_averaged_with_elia_except_where_elia_is_missing():
    p = pd.Series(100.0, index=local_day("2026-12-28"))
    X = pd.DataFrame({WIND_FC: 300.0}, index=p.index)
    X.iloc[3] = np.nan
    out = finalise(p, X, "gen_wind", "lightgbm", W)
    assert out.iloc[3] == 100 and (out.drop(out.index[3]) == 200).all()


@pytest.mark.parametrize("target, model, weights", [("gen_wind", "tso_forecast", W), ("gen_wind", "elia_11am", W), ("gen_wind", "naive_day", W), ("gen_total", "ridge", W),
                                                    ("price_da", "xgboost", W), ("gen_wind", "lightgbm", {}), ("gen_wind", "lightgbm", None)])
def test_what_is_not_averaged(target, model, weights):
    p = pd.Series(100.0, index=local_day("2026-12-28"))
    X = pd.DataFrame({WIND_FC: 300.0, SOLAR_FC: 300.0}, index=p.index)
    pd.testing.assert_series_equal(finalise(p, X, target, model, weights), p)


def test_solar_stays_zero_at_night_after_averaging():
    p = pd.Series(100.0, index=local_day("2026-12-28"))
    out = finalise(p, pd.DataFrame({SOLAR_FC: 300.0}, index=p.index), "gen_solar", "lightgbm", W)
    dark = is_dark(p.index)
    assert (out[dark] == 0).all() and (out[~dark] == 200).all()


def test_a_solar_day_at_zero_from_elia_is_a_gap_not_a_forecast():
    p = pd.Series(100.0, index=local_day("2026-06-21"))
    out = finalise(p, pd.DataFrame({SOLAR_FC: 0.0}, index=p.index), "gen_solar", "lightgbm", W)
    assert out.max() == 100


def test_elia_baseline_copies_elia_and_exists_only_for_wind_and_solar():
    from energy_forecast.backtest import _models_for
    from energy_forecast.models import get_model

    X = pd.DataFrame({WIND_FC: [10.0, np.nan], "gen_wind_lag168": [1.0, 2.0]})
    assert get_model("elia_11am", "gen_wind", X.columns).fit(X, pd.Series([5.0, 5.0])).predict(X).tolist() == [10, 2]
    cfg = load_config()
    assert [("elia_11am" in _models_for(cfg, t, None)) for t in cfg.all_targets] == [False, False, True, True]
