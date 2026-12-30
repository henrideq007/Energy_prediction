"""Corrections of the price bias: only prices known at the issue time are used, and the rule decides as written."""

import numpy as np
import pandas as pd
import pytest

from energy_forecast import price_bias as pb

TZ = "Europe/Brussels"


def _hours(start, end):
    return pd.date_range(pd.Timestamp(start, tz=TZ), pd.Timestamp(end, tz=TZ), freq="h", inclusive="left").tz_convert("UTC")


def _case(start="2026-01-01", end="2026-08-01"):
    h = _hours(start, end)
    rng = np.random.default_rng(0)
    p = pd.Series(100.0, index=h)
    return p + 20 + rng.normal(0, 5, len(h)), p, pd.Series(100.0, index=h)


def test_a_constant_error_is_corrected():
    y, p, cost = _case()
    out = pb.corrections(y, p, cost, TZ).iloc[-24:].mean()
    assert out[["mean7", "mean28", "learned"]].tolist() == pytest.approx([120, 120, 120], abs=2)
    assert out[["half7", "half28", "block7"]].tolist() == pytest.approx([110, 110, 110], abs=1)
    assert out["base"] == 100


def test_corrections_never_read_the_delivery_day_but_do_read_the_day_before():
    y, p, cost = _case()
    day = pd.Timestamp("2026-07-10", tz=TZ)
    on_day = (p.index >= day) & (p.index < day + pd.Timedelta(days=1))
    ref = pb.corrections(y, p, cost, TZ)[on_day]
    later = y.where(p.index < day, 1e4)
    pd.testing.assert_frame_equal(pb.corrections(later, p, cost, TZ)[on_day], ref)
    eve = y.where((p.index < day - pd.Timedelta(days=1)) | (p.index >= day), 1e3)
    changed = pb.corrections(eve, p, cost, TZ)[on_day]
    assert ((changed - ref)[list(pb.CORRECTIONS)].abs() > 1).all().all()   # `learned` may move either way


def test_block_correction_stays_in_its_part_of_the_day():
    h = _hours("2026-01-01", "2026-02-01")
    p = pd.Series(100.0, index=h)
    hour = h.tz_convert(TZ).hour
    y = p.where((hour < 16) | (hour >= 21), 140.0)
    out = pb.corrections(y, p, p, TZ)["block7"].iloc[-24:]
    evening = out.index.tz_convert(TZ).hour.isin(range(16, 21))
    assert out[evening].unique() == pytest.approx([120]) and out[~evening].unique() == pytest.approx([100])


def test_weekly_folds_leave_the_sunday_before_out_of_the_training():
    h = _hours("2026-09-01", "2026-12-01")
    folds = list(pb.weekly_folds(h, "2026-10-05", TZ))
    assert [f.name for f in folds][:2] == ["2026-10-05", "2026-10-12"]
    for f in folds:
        test, train = f.test_idx.tz_convert(TZ), f.train_idx.tz_convert(TZ)
        assert test[0].dayofweek == 0 and test[0].hour == 0
        assert train[-1].dayofweek == 5 and train[-1].hour == 23 and test[0] - train[-1] < pd.Timedelta(days=2)
    assert len(folds[3].test_idx) == 7 * 24   # and the week of the 25-h day:
    assert len(folds[2].test_idx) == 7 * 24 + 1


def test_age_weights_halve_every_year_and_average_one():
    w = pb.age_weights(_hours("2024-01-01", "2026-01-01"))
    assert w.mean() == pytest.approx(1) and w[-1] / w[-1 - 365 * 24] == pytest.approx(2)


@pytest.mark.parametrize("variant", ["base", *pb.TRAININGS])
def test_every_training_variant_forecasts_in_eur(variant):
    h = _hours("2025-01-01", "2025-05-01")
    rng = np.random.default_rng(1)
    cost = pd.Series(rng.uniform(80, 120, len(h)), index=h)
    X = pd.DataFrame({"ccgt_srmc": cost, "hour": h.hour, "price_da_lag24": cost})
    y = cost * (1 + 0.02 * X["hour"])
    fold = next(f for f in pb.weekly_folds(h, "2025-04-07", TZ))
    p = pb.fit_predict(variant, X, y, fold, seed=0)
    assert (p - y[p.index]).abs().mean() < 5


def _table(base, x, months=9):
    return pd.DataFrame({"MAE": [base[0], x[0]], "bias": [base[1], x[1]], "months_better": [0, months]}, index=["base", "x"])


def test_the_rule_decides_as_written():
    assert pb.chosen(_table((20, -3), (19, -1))) == "x"
    assert pb.chosen(_table((20, -3), (19.9, -1))) is None   # gain below 1%
    assert pb.chosen(_table((20, -3), (19, 4))) is None      # larger bias
    good, flat, worse = _table((20, 0), (19, 0)), _table((20, 0), (20, 0)), _table((20, 0), (20.1, 0))
    assert pb.confirmed("x", good, flat)
    assert not pb.confirmed("x", good, worse)
    assert not pb.confirmed("x", flat, good)
    assert not pb.confirmed("x", _table((20, 0), (19, 0), months=6), good)


def test_recency_with_equal_weights_is_the_live_model(monkeypatch):
    h = _hours("2025-01-01", "2025-05-01")
    cost = pd.Series(np.random.default_rng(1).uniform(80, 120, len(h)), index=h)
    X = pd.DataFrame({"ccgt_srmc": cost, "hour": h.hour, "price_da_lag24": cost})
    y = cost * (1 + 0.02 * X["hour"])
    fold = next(iter(pb.weekly_folds(h, "2025-04-07", TZ)))
    monkeypatch.setattr(pb, "age_weights", lambda index: np.ones(len(index)))
    pd.testing.assert_series_equal(pb.fit_predict("recency", X, y, fold, 0), pb.fit_predict("base", X, y, fold, 0))


def test_persistence_sees_errors_that_last():
    h = _hours("2026-01-01", "2026-05-01")
    slow = pd.Series(np.sin(np.arange(len(h)) / 24 / 5), index=h)
    assert pb.persistence(slow, TZ)["day1"] > 0.9
