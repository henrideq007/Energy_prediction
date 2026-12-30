"""Archived weather forecasts: known at the issue time, hourly, and put in the right columns."""

import numpy as np
import pandas as pd
import pytest

from energy_forecast import weather_forecasts as wf
from energy_forecast.features import issue_time

TZ = "Europe/Brussels"


def _runs(days, **cols):
    idx = pd.MultiIndex.from_product([pd.DatetimeIndex(days), range(49), ["brussels"]], names=["init", "lead", "loc"])
    return pd.DataFrame({k: np.resize(np.asarray(v, dtype=float), len(idx)) for k, v in cols.items()}, index=idx).reset_index()


def test_hourly_values_are_recovered_from_six_hour_running_means():
    truth = np.random.default_rng(0).uniform(0, 500, 48)
    running = [np.nan] + [truth[6 * ((h - 1) // 6): h].mean() for h in range(1, 49)]
    lead = pd.Series(range(49))
    got = wf.hourly_from_running_mean(pd.Series(running), lead, [pd.Series(["run"] * 49)])
    np.testing.assert_allclose(got[1:], truth)


def test_running_means_do_not_leak_from_one_run_to_the_next():
    mean, lead = pd.Series([1.0, 2.0, 5.0, 6.0]), pd.Series([1, 2, 2, 3])
    got = wf.hourly_from_running_mean(mean, lead, [pd.Series(["a", "a", "b", "b"])])
    assert np.isnan(got[2]) and got[1] == 3.0 and got[3] == 8.0


@pytest.mark.parametrize("eve, hours", [("2026-01-14", 24), ("2026-07-14", 24), ("2026-03-28", 23), ("2026-10-24", 25)])
def test_a_run_covers_exactly_the_next_local_day_and_predates_the_issue_time(eve, hours):
    kept = wf.for_delivery_day(_runs([eve], x=[0.0]), TZ)
    t = pd.DatetimeIndex(kept["time"])
    assert len(t) == hours
    assert set(t.tz_convert(TZ).date) == {(pd.Timestamp(eve) + pd.Timedelta(days=1)).date()}
    published = pd.DatetimeIndex(kept["init"]).tz_localize("UTC") + pd.Timedelta(hours=7, minutes=42)   # latest upload seen (ECMWF)
    assert (published < issue_time(t, TZ)).all()


def test_icon_sunshine_is_direct_plus_diffuse_and_there_is_no_wind():
    raw = _runs(["2026-06-14"], temperature_2m=[5], total_cloud_cover_atmosphere=[50],
                downward_direct_short_wave_radiation_flux_surface=[200], downward_diffuse_short_wave_radiation_flux_surface=[80])
    w = wf.icon_weather(raw, TZ)
    assert (w["w_brussels_shortwave_radiation"] == 280).all() and "w_brussels_wind_speed_100m" not in w


def test_average_keeps_our_forecast_where_elia_has_none():
    assert wf.average_with(pd.Series([100.0, 50]), pd.Series([200.0, np.nan])).tolist() == [150, 50]


def test_week_interval_contains_a_constant_difference():
    idx = pd.date_range("2026-01-01", periods=24 * 30, freq="h", tz="UTC")
    assert wf.week_interval(pd.Series(2.0, index=idx), TZ) == (2.0, 2.0)


def test_later_runs_are_refused():
    with pytest.raises(ValueError, match="00 UTC"):
        wf.for_delivery_day(_runs(["2026-01-14 12:00"], x=[0.0]), TZ)


def test_gfs_units_and_columns():
    raw = _runs(["2026-01-14"], temperature_2m=[5], wind_u_100m=[3], wind_v_100m=[4],
                downward_short_wave_radiation_flux_surface=[100], total_cloud_cover_atmosphere=[50])
    w = wf.gfs_weather(raw, TZ)
    assert set(w) == {f"w_brussels_{v}" for v in wf.VARIABLES}
    assert w["w_brussels_wind_speed_100m"].iloc[0] == pytest.approx(18.0)   # 5 m/s in km/h
    assert w["w_brussels_shortwave_radiation"].to_numpy() == pytest.approx(100)


def test_forecast_replaces_observed_weather_only_where_it_exists():
    idx = pd.date_range("2026-01-01", periods=4, freq="h", tz="UTC")
    df = pd.DataFrame({"w_a_temperature_2m": [1.0, 2, 3, 4], "price_da": [9.0] * 4}, index=idx)
    fc = pd.DataFrame({"w_a_temperature_2m": [20.0, np.nan], "w_b_cloud_cover": [1.0, 1]}, index=idx[1:3])
    out = wf.with_weather(df, fc)
    assert out["w_a_temperature_2m"].tolist() == [1, 20, 3, 4]
    assert list(out) == list(df) and df["w_a_temperature_2m"].tolist() == [1, 2, 3, 4]


def test_forecast_quality():
    idx = pd.date_range("2026-01-01", periods=3, freq="h", tz="UTC")
    q = wf.forecast_quality(pd.DataFrame({"w": [1.0, 2, 3]}, index=idx), pd.DataFrame({"w": [2.0, 1, 6]}, index=idx))
    assert q.loc[0, "MAE"] == pytest.approx(5 / 3) and q.loc[0, "bias"] == 1


def test_ecmwf_three_hour_steps_become_hourly_and_keep_their_energy():
    lead = np.arange(0, 51, 3)
    raw = pd.DataFrame({"init": pd.Timestamp("2026-06-14"), "lead": lead, "loc": "brussels", "temperature_2m": lead * 1.0, "wind_u_100m": 3.0,
                        "wind_v_100m": 4.0, "total_cloud_cover_atmosphere": 50.0, "downward_short_wave_radiation_flux_surface": 300.0})
    w = wf.ecmwf_weather(raw, {"brussels": [50.85, 4.35]}, TZ)
    assert len(w) == 24
    lead_h = (w.index - pd.Timestamp("2026-06-14", tz="UTC")) / pd.Timedelta(hours=1)
    np.testing.assert_allclose(w["w_brussels_temperature_2m"], lead_h)
    np.testing.assert_allclose(w["w_brussels_wind_speed_100m"], 18.0)
    morning = w["w_brussels_shortwave_radiation"][(lead_h >= 31) & (lead_h <= 33)]
    assert morning.mean() == pytest.approx(300) and morning.is_monotonic_increasing
