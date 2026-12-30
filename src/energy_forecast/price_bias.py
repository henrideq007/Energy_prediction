"""Does the price model run too low for weeks in a row, and does a correction known at the issue time help?

Two kinds of ideas, each compared with the live price model (`xgboost_gas_ratio`, D-33 inputs, seed 42).

A. Corrections added after the forecast, on a model refitted every week like the live one (`refit = week`). They read the errors of
   the days before the delivery day D: at D-1 11:00 the prices of D-1 are known since the auction of D-2. Errors are counted relative to
   the gas-plant cost, like the model, and multiplied back by the cost of the hour.
     mean7, mean28    + mean error of the last 7 / 28 days
     half7, half28    + half of it
     block7           + half of the mean error of the last 7 days in the same part of the day (BLOCKS)
     learned          + a mix of yesterday's error, mean7 and mean28, with weights fitted on all earlier days
B. Changes in the training, on monthly refits (`refit = month`, compared with the same model refitted monthly):
     recency          training hours weighted by age, half as much every 365 days
     window3y         trained on the last three years only, so without the 2022 crisis from 2026 on

Rule, fixed before the first run, for A and for B separately. The variant with the lowest MAE is chosen on November 2024 - October 2025
among those that there lower the MAE by at least 1% without a larger bias (absolute value). It is proposed only if
  1. on November 2025 - October 2026 it lowers the MAE by at least 1%, and in at least 7 of the 12 months,
  2. on November - December 2026 (never looked at before) it does not raise the MAE.
Errors of November 2025 - October 2026 had been seen before this list was written, so the second period alone could not prove a gain.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd

from energy_forecast.models import get_model
from energy_forecast.models.gas_relative import COST
from energy_forecast.split import Fold, walk_forward

TARGET, MODEL = "price_da", "xgboost_gas_ratio"
CORRECTIONS = ("mean7", "mean28", "half7", "half28", "block7", "learned")
TRAININGS = ("recency", "window3y")
BLOCKS = (0, 6, 10, 16, 21)   # first hour of each part of the day, the sun and the evening peak apart
HALF_LIFE_DAYS, WINDOW_YEARS = 365, 3
MIN_LEARN_DAYS = 120
MIN_GAIN, MIN_MONTHS = 0.01, 7


def weekly_folds(index: pd.DatetimeIndex, start: str, tz: str) -> Iterator[Fold]:
    """Delivery weeks Monday-Sunday forecast by a model trained up to the Saturday before (the live retraining runs on Sunday)."""
    day = _day(index, tz)
    for monday in pd.date_range(start, day.max(), freq="W-MON"):
        test = (day >= monday) & (day < monday + pd.Timedelta(days=7))
        yield Fold(f"{monday:%Y-%m-%d}", index[day < monday - pd.Timedelta(days=1)], index[test])


def monthly_folds(index: pd.DatetimeIndex, start: str, tz: str) -> Iterator[Fold]:
    return walk_forward(index, start, 1000, tz=tz)


def fit_predict(variant: str, X: pd.DataFrame, y: pd.Series, fold: Fold, seed: int, threads: int = 1) -> pd.Series:
    """Forecast of one fold by the live model ("base") or by one of TRAININGS."""
    train = fold.train_idx
    if variant == "window3y":
        train = train[train >= fold.test_idx[0] - pd.DateOffset(years=WINDOW_YEARS)]
    elif variant not in ("base", "recency"):
        raise ValueError(f"unknown training variant {variant}")
    m = get_model(MODEL, TARGET, X.columns, random_state=seed)
    m.set_params(n_jobs=threads)
    if variant == "recency":
        known = X.loc[train, COST] > 0
        train = train[known.to_numpy()]
        cost = X.loc[train, COST]
        w = age_weights(train)
        inner = m.regressor.set_params(n_jobs=threads).fit(m._relative_x(X.loc[train], cost), y.loc[train] / cost, sample_weight=w)
        m.regressor_ = inner
    else:
        m.fit(X.loc[train], y.loc[train])
    return pd.Series(m.predict(X.loc[fold.test_idx]), index=fold.test_idx)


def age_weights(index: pd.DatetimeIndex, half_life_days: float = HALF_LIFE_DAYS) -> np.ndarray:
    age = (index.max() - index) / pd.Timedelta(days=1)
    w = 0.5 ** (np.asarray(age) / half_life_days)
    return w / w.mean()   # mean 1: tree penalties depend on the scale of the weights


def _day(index: pd.DatetimeIndex, tz: str) -> pd.DatetimeIndex:
    return index.tz_convert(tz).tz_localize(None).normalize()


def _past_mean(daily: pd.DataFrame | pd.Series, days: int) -> pd.DataFrame | pd.Series:
    """Mean of the last `days` days, the day before the row included, the day of the row never."""
    return daily.asfreq("D").rolling(days, min_periods=max(1, days // 2)).mean().shift(1)


def learned_correction(daily: pd.Series) -> pd.Series:
    """Correction of each day from least squares of earlier errors on what was known before them; 0 until MIN_LEARN_DAYS."""
    d = daily.asfreq("D")
    Z = pd.concat([d.shift(1), _past_mean(d, 7), _past_mean(d, 28)], axis=1)
    ok = (Z.notna().all(axis=1) & d.notna()).to_numpy()
    A, e = Z.to_numpy(), d.to_numpy()
    out = np.zeros(len(d))
    for i in range(len(d)):
        past = ok[:i].nonzero()[0]   # days strictly before day i: their prices are known at the issue time
        if len(past) >= MIN_LEARN_DAYS and np.isfinite(A[i]).all():
            out[i] = A[i] @ np.linalg.lstsq(A[past], e[past], rcond=None)[0]
    return pd.Series(out, index=d.index)


def corrections(y: pd.Series, p: pd.Series, cost: pd.Series, tz: str) -> pd.DataFrame:
    """`base` and every corrected forecast, in EUR/MWh; no correction where too few past errors are known."""
    day, rel = _day(p.index, tz), (y - p) / cost
    daily = rel.groupby(day).mean()
    block = np.digitize(p.index.tz_convert(tz).hour, BLOCKS) - 1
    parts = _past_mean(rel.groupby([day, block]).mean().unstack(), 7).stack()
    add = {"mean7": _past_mean(daily, 7), "mean28": _past_mean(daily, 28), "learned": learned_correction(daily)}
    out = {"base": p}
    for name, s in add.items():
        out[name] = p + s.reindex(day).fillna(0).to_numpy() * cost
    for n in ("7", "28"):
        out[f"half{n}"] = (p + out[f"mean{n}"]) / 2
    keys = pd.MultiIndex.from_arrays([day, block])
    out["block7"] = p + 0.5 * parts.reindex(keys).fillna(0).to_numpy() * cost
    return pd.DataFrame(out)[["base", *CORRECTIONS]]


def summary(w: pd.DataFrame, tz: str) -> pd.DataFrame:
    """MAE and bias (forecast - real) of every column of `w` but `y`, and the number of months with a lower MAE than `base`."""
    month = w.index.tz_convert(tz).tz_localize(None).to_period("M")
    err = w.drop(columns="y").sub(w["y"], axis=0)
    hour = w.index.tz_convert(tz).hour
    evening = (hour >= 16) & (hour < 21)
    monthly = err.abs().groupby(month).mean()
    return pd.DataFrame({"MAE": err.abs().mean(), "bias": err.mean(), "bias_16_21": err[evening].mean(), "months_better": monthly.lt(monthly["base"], axis=0).sum(),
                         "months": len(monthly)})


def persistence(err: pd.Series, tz: str, days: int = 7) -> dict[str, float]:
    """Correlation of the daily mean error with the one 1..`days` days before, and of the monthly one with the month before."""
    daily = err.groupby(_day(err.index, tz)).mean().asfreq("D")
    monthly = daily.groupby(daily.index.to_period("M")).mean()
    return {**{f"day{k}": round(daily.autocorr(k), 2) for k in range(1, days + 1)}, "month1": round(monthly.autocorr(1), 2)}


def chosen(select: pd.DataFrame) -> str | None:
    """Best variant of the selection period by the rule of the module docstring; None = nothing qualifies."""
    b = select.loc["base"]
    s = select.drop("base")
    s = s[(s["MAE"] <= (1 - MIN_GAIN) * b["MAE"]) & (s["bias"].abs() <= abs(b["bias"]))]
    return None if s.empty else str(s["MAE"].idxmin())


def confirmed(name: str, confirm: pd.DataFrame, latest: pd.DataFrame) -> bool:
    c, b = confirm.loc[name], confirm.loc["base"]
    return bool(c["MAE"] <= (1 - MIN_GAIN) * b["MAE"] and c["months_better"] >= MIN_MONTHS
                and latest.loc[name, "MAE"] <= latest.loc["base", "MAE"])
