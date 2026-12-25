"""P10-P90 calibration: the promised share of hours, per side, without looking at the month being forecast."""

import numpy as np
import pandas as pd
import pytest

from energy_forecast.calibration import (SCALES, apply_shifts, calibrate, fit_shifts, range_metrics, range_scale,
                                         recent_folds)
from energy_forecast.predict import _range

TZ = "Europe/Brussels"
IDX = pd.date_range("2023-12-31 23:00", periods=24 * 200, freq="1h", tz="UTC")


@pytest.fixture
def too_narrow():
    """Prices whose spread follows the cost, skewed upwards, with a range that is too narrow."""
    rng = np.random.default_rng(0)
    cost = pd.Series(rng.uniform(50, 150, len(IDX)), index=IDX)
    y = cost + cost * (rng.exponential(0.3, len(IDX)) - 0.2)
    return y, cost * 0.95, cost * 1.1, cost


class Fixed:
    """Quantile model that forecasts a constant share of the cost and records the rows it was fitted on."""
    def __init__(self, k, seen):
        self.k, self.seen = k, seen

    def fit(self, X, y):
        self.seen.append(X.index[-1])
        return self

    def predict(self, X):
        self.seen.append(X.index[0])
        return (X["ccgt_srmc"] * self.k).to_numpy()


@pytest.mark.parametrize("scale", SCALES)
def test_each_side_misses_ten_percent(too_narrow, scale):
    y, lo, hi, cost = too_narrow
    assert range_metrics(y, lo, hi)["inside"] < 0.5
    unit = range_scale(lo, hi, cost, scale)
    m = range_metrics(y, *apply_shifts(lo, hi, unit, fit_shifts(y, lo, hi, unit, 0.1, 0.9)))
    assert (m["inside"], m["below"], m["above"]) == pytest.approx((0.8, 0.1, 0.1), abs=0.002)


def test_joint_shift_keeps_only_the_total(too_narrow):
    y, lo, hi, cost = too_narrow
    shifts = fit_shifts(y, lo, hi, cost, 0.1, 0.9, joint=True)
    assert shifts[0] == shifts[1]
    assert range_metrics(y, *apply_shifts(lo, hi, cost, shifts))["inside"] == pytest.approx(0.8, abs=0.002)


def test_a_range_that_is_too_wide_is_narrowed(too_narrow):
    y, _, _, cost = too_narrow
    shifts = fit_shifts(y, y - 50, y + 50, cost, 0.1, 0.9)
    assert max(shifts) < 0


def test_ends_never_cross():
    lo, hi = pd.Series([10.0, 10.0]), pd.Series([12.0, 40.0])
    a, b = apply_shifts(lo, hi, pd.Series(1.0, index=lo.index), (-5, -5))
    assert a.tolist() == [11.0, 15.0] and b.tolist() == [11.0, 35.0]


def test_cost_scale_needs_the_cost(too_narrow):
    _, lo, hi, _ = too_narrow
    with pytest.raises(ValueError, match="ccgt_srmc"):
        range_scale(lo, hi, None, "cost")
    with pytest.raises(ValueError, match="scale must be"):
        range_scale(lo, hi, None, "percent")


def test_recent_folds_are_local_months_after_two_of_training():
    folds = recent_folds(IDX, 3, TZ)     # 1 Jan - 18 Jul 2024
    assert [f.name for f in folds] == ["2024-04", "2024-05", "2024-06", "2024-07"]
    assert all(f.train_idx[-1] < f.test_idx[0] for f in folds)
    assert folds[-1].test_idx[-1] == IDX[-1]
    assert [f.name for f in recent_folds(IDX, 12, TZ)][0] == "2024-03"
    assert recent_folds(IDX[:24 * 40], 12, TZ) == []


def test_an_empty_month_is_skipped_not_the_end():
    loc = IDX.tz_convert(TZ)
    names = [f.name for f in recent_folds(IDX[loc.month != 5], 3, TZ)]
    assert names == ["2024-04", "2024-06", "2024-07"]


def test_models_without_the_cost_are_calibrated_on_width(too_narrow):
    y, _, _, cost = too_narrow

    class Flat(Fixed):
        def predict(self, X):
            return np.full(len(X), 100.0 * self.k)
    cal = calibrate(lambda q: Flat(0.95 if q == 0.1 else 1.1, []), pd.DataFrame({"x": cost}), y, 0.1, 0.9, 3, "cost", True, TZ)
    assert cal["scale"] == "width"


def test_missing_values_never_give_a_silent_empty_range(too_narrow):
    y, _, _, cost = too_narrow
    X = pd.DataFrame({"ccgt_srmc": cost.where(cost.index.hour != 3)})
    with pytest.raises(ValueError, match="missing values"):
        calibrate(lambda q: Fixed(1, []), X, y, 0.1, 0.9, 3, "cost", True, TZ)


def test_calibrate_measures_on_months_the_model_did_not_see(too_narrow):
    y, _, _, cost = too_narrow
    seen = []
    cal = calibrate(lambda q: Fixed(0.95 if q == 0.1 else 1.1, seen), pd.DataFrame({"ccgt_srmc": cost}), y, 0.1, 0.9, 3, "cost", True, TZ)
    assert cal["shifts"][0] == cal["shifts"][1]
    assert all(trained < tested for trained, tested in zip(seen[::2], seen[1::2]))
    assert len(seen) == 2 * 2 * 4
    assert cal["scale"] == "cost" and cal["start"].startswith("2024-03-31 22:00") and cal["inside_before"] < 0.5

    X = pd.DataFrame({"ccgt_srmc": cost})
    bundle = {"quantiles": {0.1: Fixed(0.95, []), 0.9: Fixed(1.1, [])}, "range": cal}
    out = _range(bundle, X)
    assert range_metrics(y, out[0.1], out[0.9])["inside"] == pytest.approx(0.8, abs=0.03)
    raw = _range({**bundle, "range": None}, X)          # models trained before D-36
    assert raw[0.9].equals(cost * 1.1)


def test_short_history_is_left_uncalibrated(too_narrow, caplog):
    y, _, _, cost = too_narrow
    X = pd.DataFrame({"ccgt_srmc": cost})[:24 * 40]
    assert calibrate(lambda q: Fixed(1, []), X, y[:24 * 40], 0.1, 0.9, 3, "cost", True, TZ) is None
    assert "uncalibrated" in caplog.text
