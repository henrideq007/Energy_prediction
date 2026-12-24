"""Backtest metrics split by market period (T55).

One pooled MAE hides whether a model holds up when the market changes. The periods are calendar blocks
of whole months (config `split.backtest.periods`), drawn from gas and negative prices, not from the errors.

Besides the usual metrics (D-10) each row has:
  Bias        mean(prediction - actual): negative = the model forecasts too low
  MeanActual  mean of the actual values in the period
  MAE_pct     MAE as % of the mean absolute actual, to compare periods with different price levels
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from energy_forecast.config import Config
from energy_forecast.metrics import all_metrics

CSV_NAME = "backtest_period_metrics.csv"
NAIVE = "seasonal_naive_week"


def period_labels(index: pd.DatetimeIndex, periods: Sequence[dict], tz: str) -> pd.Series:
    """Period name of each hour. A period runs from its local `start` date to the start of the next one;
    hours before the first period get NaN."""
    starts = [pd.Timestamp(p["start"]).tz_localize(tz) for p in periods]
    if any(a >= b for a, b in zip(starts, starts[1:])):
        raise ValueError("split.backtest.periods must be sorted by strictly increasing start date")
    names = np.array([p["name"] for p in periods] + [None], dtype=object)
    pos = pd.DatetimeIndex(starts).tz_convert("UTC").searchsorted(index.tz_convert("UTC"), side="right") - 1
    return pd.Series(names[pos], index=index, dtype=object)   # pos -1 -> None


def period_metrics(preds: pd.DataFrame, periods: Sequence[dict], tz: str,
                   y_naive: pd.Series | None = None) -> pd.DataFrame:
    """Metrics per period x model. `preds` = column `y` plus one column per model (a predictions_<target> file).

    `y_naive` is the rMAE reference; by default the `seasonal_naive_week` column when the run has it.
    """
    if not periods:
        return pd.DataFrame()
    if y_naive is None and NAIVE in preds:
        y_naive = preds[NAIVE]
    labels = period_labels(preds.index, periods, tz)
    rows = []
    for period in periods:
        sub = preds[labels == period["name"]]
        for model in sub.columns.drop("y"):
            s = sub[["y", model]].dropna()
            if s.empty:
                continue
            y, p = s["y"], s[model]
            m = all_metrics(y, p, None if y_naive is None else y_naive.loc[s.index], tz)
            rows.append({"period": period["name"], "model": model,
                         "n_days": len(set(s.index.tz_convert(tz).date)), "n_test": len(s),
                         "MeanActual": float(y.mean()), "Bias": float((p - y).mean()),
                         "MAE_pct": 100 * m["MAE"] / float(y.abs().mean()), **m})
    return pd.DataFrame(rows)


def split_saved_run(cfg: Config) -> pd.DataFrame:
    """Rebuild the period split from the saved predictions of the last backtest, without refitting.

    Raises if a predictions file does not reproduce the MAE of leaderboard.csv (files from another run).
    """
    reports = cfg.path("reports_dir")
    board = pd.read_csv(reports / "leaderboard.csv")
    out = []
    for target, g in board.groupby("target", sort=False):
        path = reports / f"predictions_{target}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: predictions are not in git, copy them or rerun `backtest`")
        preds = pd.read_parquet(path)
        for r in g.itertuples():
            found = (preds[r.model] - preds["y"]).abs().mean() if r.model in preds else np.nan
            if not np.isclose(found, r.MAE, rtol=1e-6):
                raise ValueError(f"{path.name} is not from run {r.run_id}: {r.model} MAE {found:.4f}, recorded {r.MAE:.4f}")
        t = period_metrics(preds, cfg["split"]["backtest"].get("periods") or [], cfg.tz)
        t.insert(0, "target", target)
        t.insert(0, "run_id", g["run_id"].iloc[0])
        out.append(t)
    return pd.concat(out, ignore_index=True)
