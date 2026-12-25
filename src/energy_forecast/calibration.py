"""Calibration of the P10-P90 price range (conformalised quantile regression, Romano et al. 2019).

Quantile models fitted on the past are too sure of themselves: their range holds fewer hours than it says. The fix
is measured, not assumed: forecast the latest months out of sample, see how far the prices fell outside the range,
and move both ends outwards by the distance that would have given the promised share. One shift for both ends ("joint")
scored better than one per end on the year used to choose: see reports/range_calibration/README.md.

Distances are counted in a `scale`, so that the shift grows with the uncertainty or the price level of the hour:
  eur     EUR/MWh, the same shift for every hour
  cost    running cost of a gas plant (`ccgt_srmc`), as in the gas-relative price model
  width   width of the uncalibrated range
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable

import numpy as np
import pandas as pd

from energy_forecast.models.gas_relative import COST
from energy_forecast.split import Fold, walk_forward

log = logging.getLogger(__name__)

SCALES = ("eur", "cost", "width")
MIN_HOURS = 28 * 24
MIN_WIDTH = 1.0   # EUR/MWh: keeps `width` positive where the two quantile models meet or cross


def range_scale(lo: pd.Series, hi: pd.Series, cost: pd.Series | None, scale: str) -> pd.Series:
    if scale == "eur":
        return pd.Series(1.0, index=lo.index)
    if scale == "width":
        return (hi - lo).clip(lower=MIN_WIDTH)
    if scale == "cost":
        if cost is None:
            raise ValueError(f"scale 'cost' needs {COST}")
        return cost
    raise ValueError(f"scale must be one of {SCALES}, not {scale!r}")


def fit_shifts(y: pd.Series, lo: pd.Series, hi: pd.Series, unit: pd.Series, q_lo: float, q_hi: float,
               joint: bool = False) -> tuple[float, float]:
    """(shift of the low end downwards, shift of the high end upwards), in units of `unit`; negative = narrower.

    `joint` uses one shift for both ends, so only the total share is right, not the share on each side.
    """
    below, above = (lo - y) / unit, (y - hi) / unit
    if joint:
        s = float(np.quantile(np.maximum(below, above), q_hi - q_lo))
        return s, s
    return float(np.quantile(below, 1 - q_lo)), float(np.quantile(above, q_hi))


def apply_shifts(lo: pd.Series, hi: pd.Series, unit: pd.Series, shifts: tuple[float, float]) -> tuple[pd.Series, pd.Series]:
    """Shifted ends; where they would cross, both take the middle."""
    a, b = lo - shifts[0] * unit, hi + shifts[1] * unit
    mid = (a + b) / 2
    return a.where(a <= b, mid), b.where(a <= b, mid)


def recent_folds(index: pd.DatetimeIndex, months: int, tz: str) -> list[Fold]:
    """The latest `months` complete months plus the current one, each forecast from the data before it.

    Fewer when the history is short (the first two months are only trained on) or when a month has no usable hour.
    """
    first, last = (t.tz_convert(tz).tz_localize(None).to_period("M") for t in (index[0], index[-1]))
    start = max(last - months, first + 2)
    # one call per month: walk_forward stops at the first empty month
    return [f for m in pd.period_range(start, last, freq="M") for f in walk_forward(index, str(m), 1, tz=tz)]


def out_of_sample(make_model: Callable[[float], object], X: pd.DataFrame, y: pd.Series, folds: Iterable[Fold],
                  quantiles: Iterable[float]) -> pd.DataFrame:
    """One column per quantile (+ `y`), every hour forecast by a model that never saw its month."""
    parts = []
    for f in folds:
        part = {q: make_model(q).fit(X.loc[f.train_idx], y.loc[f.train_idx]).predict(X.loc[f.test_idx]) for q in quantiles}
        parts.append(pd.DataFrame(part, index=f.test_idx).assign(y=y.loc[f.test_idx]))
    return pd.concat(parts)


def calibrate(make_model: Callable[[float], object], X: pd.DataFrame, y: pd.Series, q_lo: float, q_hi: float,
              months: int, scale: str, joint: bool, tz: str) -> dict | None:
    """Shifts for the range of `make_model(q_lo)`, `make_model(q_hi)`, measured on the latest months; None = too little data.

    `scale` cost becomes width for models that do not know the cost (the fallback models, D-35).
    """
    if scale == "cost" and COST not in X:
        scale = "width"
    oos = recent_folds(X.index, months, tz)
    if sum(len(f.test_idx) for f in oos) < MIN_HOURS:
        log.warning("Price range left uncalibrated: fewer than %d hours to measure it on", MIN_HOURS)
        return None
    p = out_of_sample(make_model, X, y, oos, (q_lo, q_hi))
    unit = range_scale(p[q_lo], p[q_hi], X[COST].loc[p.index] if COST in X else None, scale)
    shifts = fit_shifts(p["y"], p[q_lo], p[q_hi], unit, q_lo, q_hi, joint)
    if not np.isfinite(shifts).all():
        raise ValueError(f"range calibration on {scale} gave {shifts}: missing values in the price or the scale")
    raw = range_metrics(p["y"], p[q_lo], p[q_hi], q_lo, q_hi)["inside"]
    log.info("Price range: %.0f%% of %d hours inside before calibration, shifts %.3f / %.3f x %s", 100 * raw, len(p), *shifts, scale)
    return {"scale": scale, "shifts": shifts, "hours": len(p), "inside_before": round(raw, 3),
            "start": str(p.index.min()), "end": str(p.index.max())}


def range_metrics(y: pd.Series, lo: pd.Series, hi: pd.Series, q_lo: float = 0.1, q_hi: float = 0.9) -> dict:
    def pinball(p: pd.Series, q: float) -> float:
        return float(np.maximum(q * (y - p), (q - 1) * (y - p)).mean())
    return {"inside": float(((y >= lo) & (y <= hi)).mean()), "below": float((y < lo).mean()),
            "above": float((y > hi).mean()), "width": float((hi - lo).mean()),
            "pinball": (pinball(lo, q_lo) + pinball(hi, q_hi)) / 2}
