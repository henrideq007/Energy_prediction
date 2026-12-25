"""Checks before using `xgboost_gas_ratio` live (D-35): the P10-P90 range, and the fallback without gas and carbon prices.

    python scripts/check_gas_switch.py      # about 10 minutes on 4 cores

Same walk-forward folds and features as `backtest`. Writes reports/gas_models/switch_checks.csv:
  range      LightGBM quantile models on the price (today) and on price / gas-plant cost: pinball loss, share of hours
             inside P10-P90 (ideal 0.80), below P10 and above P90 (ideal 0.10), mean width
  fallback   MAE of the model `predict` uses when the gas or carbon price is missing, next to the normal model
Choice rule for the range, fixed before the run: the lower mean pinball loss.
"""

from __future__ import annotations

import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from energy_forecast.config import load_config
from energy_forecast.features import feature_options, make_xy, without_gas
from energy_forecast.models import get_model
from energy_forecast.periods import period_labels
from energy_forecast.split import walk_forward

QUANTILES = (0.1, 0.9)
NORMAL = {"price_da": "xgboost_gas_ratio", "gen_solar": "lightgbm", "gen_wind": "lightgbm", "gen_total": "ridge"}
_DATA: dict = {}   # target -> (X, y, folds), filled before the workers fork


def _fit(job: tuple) -> pd.Series:
    target, model_name, gas, quantile, fold = job
    X, y, folds = _DATA[target]
    cols = list(X.columns) if gas else without_gas(X.columns)
    model = get_model(model_name, target, cols, random_state=42, quantile=quantile)
    if "n_jobs" in model.get_params():
        model.set_params(n_jobs=1)
    f = folds[fold]
    p = model.fit(X.loc[f.train_idx, cols], y.loc[f.train_idx]).predict(X.loc[f.test_idx, cols])
    return pd.Series(p if target == "price_da" else np.maximum(p, 0), index=f.test_idx)


def main() -> None:
    cfg = load_config()
    df = pd.read_parquet(cfg.path("processed_dir") / "dataset_clean.parquet")
    bt = cfg["split"]["backtest"]
    for t in NORMAL:
        X, y = make_xy(df, t, **feature_options(cfg, t))
        _DATA[t] = (X, y, list(walk_forward(X.index, bt["first_test_month"], bt["n_folds"], tz=cfg.tz)))
    kinds = [("price_da", m, True, q) for m in ("lightgbm", "lightgbm_gas_ratio") for q in QUANTILES]
    kinds += [(t, m, True, None) for t, m in NORMAL.items()]
    kinds += [(t, m.partition("_gas_")[0], False, None) for t, m in NORMAL.items()]
    jobs = [(*k, i) for k in kinds for i in range(len(_DATA["price_da"][2]))]
    with ProcessPoolExecutor(os.cpu_count(), mp_context=mp.get_context("fork")) as pool:
        done = dict(zip(jobs, pool.map(_fit, jobs)))
    p = {k: pd.concat([done[j] for j in jobs if j[:4] == k]) for k in kinds}

    rows = []
    for name in ("year", "rising_gas"):
        def cut(s: pd.Series) -> pd.Series:
            return s if name == "year" else s[period_labels(s.index, bt["periods"], cfg.tz) == name]
        for m in ("lightgbm", "lightgbm_gas_ratio"):
            lo, hi = (cut(p["price_da", m, True, q]) for q in QUANTILES)
            y = _DATA["price_da"][1].loc[lo.index]
            loss = [np.maximum(q * (y - s), (q - 1) * (y - s)).mean() for q, s in zip(QUANTILES, (lo, hi))]
            rows.append({"check": "range", "period": name, "target": "price_da", "model": m, "pinball": np.mean(loss),
                         "inside": ((y >= lo) & (y <= hi)).mean(), "below": (y < lo).mean(), "above": (y > hi).mean(),
                         "width": (hi - lo).mean(), "crossed": (hi < lo).mean(),
                         "point_inside": (lambda c: ((c >= lo) & (c <= hi)).mean())(cut(p["price_da", NORMAL["price_da"], True, None]))})
        for t, m, gas, q in kinds:
            if q is None:
                s = cut(p[t, m, gas, None])
                rows.append({"check": "fallback", "period": name, "target": t, "model": m if gas else f"{m} without gas",
                             "MAE": (_DATA[t][1].loc[s.index] - s).abs().mean()})
    out = pd.DataFrame(rows)
    out.round(4).to_csv(cfg.path("reports_dir") / "gas_models" / "switch_checks.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
