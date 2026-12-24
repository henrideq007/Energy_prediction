"""Backtest metrics by market period (T55)."""

import copy

import numpy as np
import pandas as pd
import pytest

from energy_forecast.config import Config, load_config
from energy_forecast.data.synthetic import make_synthetic
from energy_forecast.periods import CSV_NAME, period_labels, period_metrics, split_saved_run

TZ = "Europe/Brussels"
PERIODS = [{"name": "a", "start": "2026-03-01"}, {"name": "b", "start": "2026-04-01"}]


def _preds() -> pd.DataFrame:
    idx = pd.date_range("2026-02-27 23:00", "2026-04-30 21:00", freq="h", tz="UTC")
    y = pd.Series(100 + 10 * np.sin(np.arange(len(idx)) / 4), index=idx)
    april = idx >= pd.Timestamp("2026-04-01", tz=TZ)
    return pd.DataFrame({"y": y, "seasonal_naive_week": y + 20, "m": y + np.where(april, -10, 5)})


def test_period_starts_at_local_midnight():
    idx = pd.date_range("2026-02-28 21:00", periods=4, freq="h", tz="UTC")   # 22:00, 23:00, 00:00, 01:00 local
    assert period_labels(idx, PERIODS, TZ).tolist() == [None, None, "a", "a"]
    summer = pd.DatetimeIndex(["2026-03-31 21:00", "2026-03-31 22:00"], tz="UTC")   # UTC+2 after the DST change
    assert period_labels(summer, PERIODS, TZ).tolist() == ["a", "b"]


def test_last_period_can_have_an_end():
    labels = period_labels(_preds().index, [PERIODS[0], {**PERIODS[1], "end": "2026-04-02"}], TZ)
    assert (labels == "b").sum() == 24
    assert labels.iloc[-1] is None


def test_unsorted_periods_are_refused():
    with pytest.raises(ValueError, match="sorted"):
        period_labels(_preds().index, PERIODS[::-1], TZ)


def test_metrics_per_period():
    t = period_metrics(_preds(), PERIODS, TZ).set_index(["period", "model"])
    assert t.loc[("a", "m"), ["MAE", "Bias", "rMAE", "n_days", "n_test"]].tolist() == pytest.approx([5, 5, 0.25, 31, 743])
    assert t.loc[("b", "m"), ["MAE", "Bias", "rMAE", "n_days"]].tolist() == pytest.approx([10, -10, 0.5, 30])
    row = t.loc[("b", "m")]
    assert row["MAE_pct"] == pytest.approx(100 * 10 / row["MeanActual"])


def test_periods_without_predictions_give_no_rows():
    assert period_metrics(_preds(), [{"name": "later", "start": "2027-01-01"}], TZ).empty
    assert period_metrics(_preds(), [], TZ).empty


@pytest.fixture()
def cfg(tmp_path):
    raw = copy.deepcopy(load_config().raw)
    raw["paths"]["reports_dir"] = str(tmp_path)
    raw["split"]["backtest"].update(first_test_month="2025-07", n_folds=2,
                                    periods=[{"name": "jul", "start": "2025-07-01"}, {"name": "aug", "start": "2025-08-01"}])
    return Config(raw)


def test_backtest_writes_the_split_and_saved_run_rebuilds_it(cfg, tmp_path):
    from energy_forecast.backtest import run_backtest

    run_backtest(cfg, make_synthetic(start="2025-01-01", end="2025-10-01"), targets=["price_da"],
                 models=["naive_day", "seasonal_naive_week"], data_tag="synthetic")
    written = pd.read_csv(tmp_path / CSV_NAME)
    folds = pd.read_csv(tmp_path / "backtest_fold_metrics.csv")
    assert written["period"].unique().tolist() == ["jul", "aug", "2025-07", "2025-08"]
    expected = folds.sort_values(["fold", "model"])["MAE"].tolist()
    assert written["MAE"].tolist() == pytest.approx(expected * 2)   # each test period is one month
    pd.testing.assert_frame_equal(split_saved_run(cfg), written)

    p = tmp_path / "predictions_price_da.parquet"
    pd.read_parquet(p).assign(naive_day=0.0).to_parquet(p)
    with pytest.raises(ValueError, match="not from run"):
        split_saved_run(cfg)
