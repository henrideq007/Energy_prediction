"""Which calibration makes the P10-P90 price range hold 80% of hours? -> reports/range_calibration/results.csv

    python scripts/run_range_calibration.py [--cache DIR]      # about 25 minutes on 4 cores; resumes from the cache

Month m is calibrated on the months before it only, as `train` does live. Rule fixed before the results were seen:
  choice   on Nov 2024 - Oct 2025 (not the reported year): among the variants that hold 77-83% of hours, the lowest
           pinball loss; `eur` / `cost` / `width` x 3 / 6 / 12 months x separate or joint shifts
  check    once, on the backtest year Nov 2025 - Oct 2026: adopt if closer to 80% than today at no worse pinball loss
"""

from __future__ import annotations

import argparse
import itertools
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from energy_forecast.calibration import SCALES, apply_shifts, fit_shifts, range_metrics, range_scale
from energy_forecast.config import load_config
from energy_forecast.features import feature_options, make_xy, without_gas
from energy_forecast.models import get_model
from energy_forecast.models.gas_relative import COST
from energy_forecast.split import walk_forward

FIRST, N_FOLDS = "2023-11", 36          # 12 months to calibrate the first choice month, 12 of choice, 12 of check
Q_LO, Q_HI = 0.1, 0.9
WINDOWS = (3, 6, 12)
MODELS = {"normal": "lightgbm_gas_ratio", "fallback": "lightgbm"}   # fallback = trained without gas and carbon (D-35)
YEARS = {"choice": range(12, 24), "check": range(24, 36)}
_DATA: dict = {}


def _fit(job: tuple) -> None:
    name, q, i, path = job
    X, y, folds = _DATA["price"]
    cols = list(X.columns) if "_gas_" in name else without_gas(X.columns)
    model = get_model(name, "price_da", cols, random_state=42, quantile=q).set_params(n_jobs=1)
    f = folds[i]
    p = model.fit(X.loc[f.train_idx, cols], y.loc[f.train_idx]).predict(X.loc[f.test_idx, cols])
    pd.DataFrame({"p": p, "y": y.loc[f.test_idx], "cost": X.loc[f.test_idx, COST]}).to_parquet(path)


def _months(cache: Path, name: str) -> list[pd.DataFrame]:
    out = []
    for i in range(N_FOLDS):
        lo, hi = (pd.read_parquet(cache / f"{name}_{q}_{i:02d}.parquet") for q in (Q_LO, Q_HI))
        out.append(lo.rename(columns={"p": "lo"}).assign(hi=hi["p"]))
    return out


def calibrated(months: list[pd.DataFrame], i: int, scale: str, window: int, joint: bool) -> pd.DataFrame:
    past, m = pd.concat(months[i - window:i]), months[i]
    unit = range_scale(past.lo, past.hi, past.cost, scale)
    shifts = fit_shifts(past.y, past.lo, past.hi, unit, Q_LO, Q_HI, joint)
    lo, hi = apply_shifts(m.lo, m.hi, range_scale(m.lo, m.hi, m.cost, scale), shifts)
    return m.assign(lo=lo, hi=hi, month=i)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data/processed/range_calibration", type=Path)
    cache = ap.parse_args().cache
    cache.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    df = pd.read_parquet(cfg.path("processed_dir") / "dataset_clean.parquet")
    X, y = make_xy(df, "price_da", **feature_options(cfg, "price_da"))
    _DATA["price"] = (X, y, list(walk_forward(X.index, FIRST, N_FOLDS, tz=cfg.tz)))
    jobs = [(n, q, i, cache / f"{n}_{q}_{i:02d}.parquet") for n in MODELS.values() for i in range(N_FOLDS) for q in (Q_LO, Q_HI)]
    with ProcessPoolExecutor(os.cpu_count(), mp_context=mp.get_context("fork")) as pool:
        list(pool.map(_fit, [j for j in jobs if not j[3].exists()]))

    rows = []
    for role, name in MODELS.items():
        months = _months(cache, name)
        for year, folds in YEARS.items():
            variants = {"today": pd.concat([months[i].assign(month=i) for i in folds])}
            for scale, window, joint in itertools.product(SCALES, WINDOWS, (False, True)):
                if role == "fallback" and scale == "cost":
                    continue   # the gas price is what is missing
                key = f"{scale} {window} {'joint' if joint else 'separate'}"
                variants[key] = pd.concat([calibrated(months, i, scale, window, joint) for i in folds])
            for key, v in variants.items():
                by_month = ((v.y >= v.lo) & (v.y <= v.hi)).groupby(v.month).mean()
                h2 = v[v.month >= folds[-4]]   # Jul-Oct
                rows.append({"models": role, "year": year, "variant": key, **range_metrics(v.y, v.lo, v.hi),
                             "worst_month": by_month.min(), "best_month": by_month.max(),
                             **{f"jul_oct_{k}": x for k, x in range_metrics(h2.y, h2.lo, h2.hi).items() if k in ("inside", "pinball")}})
    out = pd.DataFrame(rows)
    d = cfg.path("reports_dir") / "range_calibration"
    d.mkdir(exist_ok=True)
    out.round(4).to_csv(d / "results.csv", index=False)
    for role in MODELS:
        c = out[(out.models == role) & (out.year == "choice")]
        ok = c[c.inside.between(0.77, 0.83) & (c.variant != "today")].sort_values("pinball")
        print(f"\n{role}: choice year\n{c.sort_values('pinball').round(3).to_string(index=False)}")
        if ok.empty:
            print("no variant holds 77-83% of hours")
            continue
        best = ok.iloc[0].variant
        print(f"chosen: {best}\n{out[(out.models == role) & (out.year == 'check') & out.variant.isin(['today', best])].round(3).to_string(index=False)}")


if __name__ == "__main__":
    main()
