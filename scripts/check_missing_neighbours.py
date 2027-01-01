"""What does the price forecast lose on a day when forecasts of neighbouring countries are not published? (D-39)

    python scripts/check_missing_neighbours.py      # about 12 minutes on 4 cores

Same walk-forward folds, features and seed as `backtest`. The normal model of each fold is asked again with the
missing inputs taken from an earlier week (what `predict` does) or left blank, for every hour of the year, next to a
model trained without any neighbour
forecast. Writes reports/missing_neighbours/results.csv:
  MAE, change       point forecast, €/MWh, and the difference with the normal inputs
  months_worse      test months (of 12) in which the gap costs accuracy; worst_month = the largest monthly cost
  inside, width     hours inside P10-P90 and its mean width, raw models (the live range is calibrated afterwards, D-36)
"""

from __future__ import annotations

import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from energy_forecast.config import load_config
from energy_forecast.features import feature_options, make_xy
from energy_forecast.models import get_model
from energy_forecast.split import walk_forward

POINT, RANGE = "xgboost_gas_ratio", "lightgbm_gas_ratio"
JAN_1ST = ["nb_DE_LU_load_fc", "nb_DE_LU_fc_gen_total", "nb_DE_LU_fc_solar"]   # not published for 1 January 2027
WITHOUT = "model trained without neighbour forecasts"
_DATA: dict = {}   # filled before the workers fork


def cases(nb: list[str]) -> dict[str, dict[str, int | None]]:
    """{case: {input: hours of extra age of the value used instead, None = left blank}}, `nb` = neighbour inputs."""
    day = [c for c in nb if c.endswith("_lag24")]
    jan, later = [f"{c}_lag24" for c in JAN_1ST], [f"{c}_lag168" for c in JAN_1ST]
    return {"normal inputs": {},
            "1 January gap (Germany, previous day): week before": dict.fromkeys(jan, 168),
            "1 January gap: left blank": dict.fromkeys(jan),
            "1 January gap seen 7 days later: week before": dict.fromkeys(later, 168),
            **{f"all of {z}, previous day: week before": dict.fromkeys([c for c in day if c.startswith(f"nb_{z}_")], 168)
               for z in ("DE_LU", "FR", "NL")},
            "all countries, previous day: week before": dict.fromkeys(day, 168),
            "all countries, previous day: left blank": dict.fromkeys(day),
            "all countries, both lags: two weeks before": dict.fromkeys(nb, 336),
            "all countries, both lags: left blank": dict.fromkeys(nb)}


def _fit(job: tuple) -> dict[str, pd.Series]:
    name, quantile, with_nb, fold = job
    X, y, folds, nb = (_DATA[k] for k in ("X", "y", "folds", "nb"))
    cols = list(X.columns) if with_nb else [c for c in X.columns if c not in nb]
    f = folds[fold]
    model = get_model(name, "price_da", cols, random_state=42, quantile=quantile).set_params(n_jobs=1)
    model.fit(X.loc[f.train_idx, cols], y.loc[f.train_idx])
    test = X.loc[f.test_idx, cols]
    todo = cases(nb) if with_nb else {WITHOUT: {}}
    return {k: pd.Series(model.predict(test.assign(**{c: np.nan if age is None else X[c].shift(age).loc[f.test_idx]
                                                      for c, age in changed.items()})), index=f.test_idx)
            for k, changed in todo.items()}


def main() -> None:
    cfg = load_config()
    df = pd.read_parquet(cfg.path("processed_dir") / "dataset_clean.parquet")
    X, y = make_xy(df, "price_da", **feature_options(cfg, "price_da"))
    bt = cfg["split"]["backtest"]
    _DATA.update(X=X, y=y, nb=[c for c in X.columns if c.startswith("nb_")],
                 folds=list(walk_forward(X.index, bt["first_test_month"], bt["n_folds"], tz=cfg.tz)))
    kinds = [(POINT, None, True), (RANGE, 0.1, True), (RANGE, 0.9, True), (POINT, None, False)]
    jobs = [(*k, i) for k in kinds for i in range(len(_DATA["folds"]))]
    with ProcessPoolExecutor(os.cpu_count(), mp_context=mp.get_context("fork")) as pool:
        done = dict(zip(jobs, pool.map(_fit, jobs)))

    def joined(kind: tuple, case: str) -> pd.Series:
        return pd.concat([done[j][case] for j in jobs if j[:3] == kind])

    normal = joined(kinds[0], "normal inputs")
    truth = y.loc[normal.index]
    month = normal.index.tz_convert(cfg.tz).strftime("%Y-%m")
    rows = []
    for case in [*cases(_DATA["nb"]), WITHOUT]:
        p = joined(kinds[3] if case == WITHOUT else kinds[0], case)
        cost = (p - truth).abs() - (normal - truth).abs()
        monthly = cost.groupby(month).mean()
        row = {"case": case, "MAE": (p - truth).abs().mean(), "change": cost.mean(), "bias": (p - truth).mean(),
               "months_worse": int((monthly > 0).sum()), "worst_month": monthly.max()}
        if case != WITHOUT:
            lo, hi = joined(kinds[1], case), joined(kinds[2], case)
            row |= {"inside": ((truth >= lo) & (truth <= hi)).mean(), "width": (hi - lo).mean()}
        rows.append(row)
    out = pd.DataFrame(rows).round(3)
    folder = cfg.path("reports_dir") / "missing_neighbours"
    folder.mkdir(exist_ok=True)
    out.to_csv(folder / "results.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
