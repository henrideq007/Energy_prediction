"""Corrections of the winter solar bias: only past information is used, and the rule decides as written."""

import numpy as np
import pandas as pd
import pytest

from energy_forecast import solar_models as sm
from energy_forecast.features import SOLAR_FC

TZ = "Europe/Brussels"


def _hours(start, end):
    return pd.date_range(pd.Timestamp(start, tz=TZ), pd.Timestamp(end, tz=TZ), freq="h", inclusive="left").tz_convert("UTC")


def test_recent_factor_uses_only_days_complete_at_the_issue_time():
    h = _hours("2026-01-01", "2026-03-01")
    p = pd.Series(100.0, index=h)
    y = p * 1.2
    day = pd.Timestamp("2026-02-20", tz=TZ)
    before = sm.recent_factor(y, p, TZ)[h >= day].iloc[0]
    y[h >= day - pd.Timedelta(days=1)] = 1e6   # the issue day and later: unknown at 11:00 on the day before
    assert sm.recent_factor(y, p, TZ)[h >= day].iloc[0] == pytest.approx(before) == pytest.approx(1.2)
    y[h >= day - pd.Timedelta(days=2)] = 1e6   # D-2 is known: it must count
    assert sm.recent_factor(y, p, TZ)[h >= day].iloc[0] > 1.5


def test_last_winter_factor_reads_the_winter_before_and_leaves_summer_alone():
    h = _hours("2024-11-01", "2026-03-01")
    p = pd.Series(100.0, index=h)
    y = p.where(h >= pd.Timestamp("2025-06-01", tz=TZ), 80.0)   # first winter: real is 80% of forecast
    f = sm.last_winter_factor(y, p, TZ)
    loc = h.tz_convert(TZ)
    assert f[(loc.year == 2026)].unique() == pytest.approx([0.8])
    assert f[(loc.year == 2025) & (loc.month == 7)].unique() == pytest.approx([1.0])
    assert f[loc.year == 2024].isna().all()


@pytest.mark.parametrize("variant", sm.FITTED)
def test_fitted_variants_give_physical_forecasts_of_the_right_size(variant):
    h = _hours("2025-06-01", "2025-08-01")
    x = np.clip(np.sin((h.tz_convert(TZ).hour - 6) / 14 * np.pi), 0, None) * 1000
    X = pd.DataFrame({SOLAR_FC: x, "hour": h.hour}, index=h)
    y = pd.Series(1.1 * x, index=h)
    test = h >= pd.Timestamp("2025-07-20", tz=TZ)
    p = sm.fit_predict(variant, X[~test], y[~test], pd.Series(2000.0, index=h), X[test], model="ridge")
    assert (p >= 0).all() and p[h[test].tz_convert(TZ).hour == 1].eq(0).all()
    assert p.sum() == pytest.approx(y[test].sum(), rel=0.02)


def test_the_rule_needs_all_its_conditions():
    base = {"MAE": 100, "winter_MAE": 100, "winter_bias": -30, "MAE_11": 100, "MAE_12": 100, "MAE_01": 100, "MAE_02": 100}
    s = pd.DataFrame({
        "base": base,
        "good": {**base, "winter_MAE": 97, "winter_bias": 10, "MAE_11": 95, "MAE_12": 95, "MAE_01": 95},
        "small": {**base, "winter_MAE": 99, "winter_bias": 10},
        "worse_year": {**base, "MAE": 101, "winter_MAE": 97, "winter_bias": 10},
        "more_bias": {**base, "winter_MAE": 97, "winter_bias": 31},
        "one_month": {**base, "winter_MAE": 97, "winter_bias": 10, "MAE_11": 88},
    }).T
    assert sm.passes(s)[lambda v: v].index.tolist() == ["good", "one_month"]
    assert sm.passes(s, confirm=True)[lambda v: v].index.tolist() == ["good"]


def test_days_above_elia_keeps_only_winter_days_well_above():
    h = _hours("2026-02-27", "2026-03-02")
    w = pd.DataFrame({"y": 1.0, "base": 1.5, "elia_11am": 1.0}, index=h)
    w.loc[h < pd.Timestamp("2026-02-28", tz=TZ), "base"] = 1.2
    d = sm.days_above_elia(w, TZ)
    assert [str(x.date()) for x in d.index] == ["2026-02-28"] and d["base"].iloc[0] == 36
