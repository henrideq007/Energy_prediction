"""Per-family ablation of the candidate drivers (D-15, D-30): does family F improve the price model?

Every run uses the walk-forward folds, models and hyper-parameters of `backtest.py`; only the feature
set changes (default matrix vs default + one family). Predictions are cached per (feature set, model,
seed, fold), so an interrupted run resumes and extra seeds only cost their own fits.

The reference `base` holds no candidate family at all, not even the adopted ones (D-33): to test a new family on
top of them, compare `nb_fc+elia_live+<new>` with `nb_fc+elia_live`.

A default column can be tested too: the feature set "base-<column>" is `base` without it. Its dMAE
is still the effect of HAVING the column (default minus reduced matrix), so the same rule applies.

Verdict rule, fixed before the first run (D-15): KEEP a family only if, for BOTH gradient-boosting
models, the mean fold MAE goes down AND a majority of the folds improves. Otherwise DROP.
Fold MAEs are averaged over seeds first, because the seed alone moves the MAE.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from energy_forecast.config import Config
from energy_forecast.features import candidate_features, leakage_check, make_xy
from energy_forecast.models import get_model
from energy_forecast.split import Fold, walk_forward

log = logging.getLogger(__name__)

BASE = "base"
WITHOUT = BASE + "-"   # prefix of the feature sets that remove one default column
ABLATION_MODELS = ("xgboost", "lightgbm")


@dataclass(frozen=True)
class Job:
    features: str   # BASE, a family, several families joined by "+", or "base-<default column>"
    model: str
    seed: int
    fold: str

    def path(self, cache: Path) -> Path:
        return cache / f"{self.features}__{self.model}__{self.seed}__{self.fold}.parquet"


_STATE: dict = {}   # filled before the worker processes fork: X (all families), y, folds, columns per feature set


def _families(feature_sets: Sequence[str]) -> list[str]:
    return sorted({f for s in feature_sets if s != BASE and not s.startswith(WITHOUT) for f in s.split("+")})


def feature_columns(df: pd.DataFrame, X: pd.DataFrame, feature_sets: Sequence[str], policy: dict,
                    tz: str) -> dict[str, list[str]]:
    """Columns of each feature set: the default matrix plus the columns of its families (or minus one)."""
    fam_cols = {f: list(candidate_features(df, [f], policy, tz).columns) for f in _families(feature_sets)}
    extra = {c for cols in fam_cols.values() for c in cols}
    default = [c for c in X.columns if c not in extra]
    out = {}
    for s in feature_sets:
        if s.startswith(WITHOUT):
            removed = s.removeprefix(WITHOUT)
            if removed not in default:
                raise ValueError(f"{s}: {removed} is not a default feature")
            out[s] = [c for c in default if c != removed]
        else:
            out[s] = default + ([] if s == BASE else [c for f in s.split("+") for c in fam_cols[f]])
    return out


def _fit_predict(job: Job, cache: Path) -> Job:
    X, y, fold = _STATE["X"], _STATE["y"], _STATE["folds"][job.fold]
    cols = _STATE["columns"][job.features]
    model = get_model(job.model, y.name, cols, random_state=job.seed)
    if "n_jobs" in model.get_params():
        model.set_params(n_jobs=1)   # one process per core is faster than one multi-threaded fit at a time
    model.fit(X.loc[fold.train_idx, cols], y.loc[fold.train_idx])
    out = pd.DataFrame({"p": model.predict(X.loc[fold.test_idx, cols])}, index=fold.test_idx)
    part = job.path(cache).with_suffix(".part")
    out.to_parquet(part)
    part.replace(job.path(cache))
    return job


def run_ablation(cfg: Config, df: pd.DataFrame, feature_sets: Sequence[str], cache: Path,
                 models: Sequence[str] = ABLATION_MODELS, seeds: Sequence[int] = (42,), n_folds: int | None = None,
                 workers: int | None = None) -> pd.DataFrame:
    """Predictions in long format: features, model, seed, fold, y, p (index = delivery hour).

    The cache is only valid for one dataset and one version of the code: use a new folder for each.
    """
    target, bt, fc = cfg["targets"]["price"], cfg["split"]["backtest"], cfg["forecast"]
    policy = cfg["candidate_features"]
    feature_sets = list(dict.fromkeys([BASE, *feature_sets]))
    families = _families(feature_sets)
    X, y = make_xy(df, target, tz=cfg.tz, min_lag_actuals=fc["min_lag_actuals_h"],
                   min_lag_prices=fc["min_lag_prices_h"], candidate_families=families, candidate_policy=policy)
    bad = leakage_check(X)
    if bad:
        raise ValueError(f"Leakage risk in the ablation features: {bad}")
    folds: dict[str, Fold] = {f.name: f for f in walk_forward(X.index, bt["first_test_month"],
                                                               n_folds or bt["n_folds"], tz=cfg.tz)}
    _STATE.update(X=X, y=y, folds=folds, columns=feature_columns(df, X, feature_sets, policy, cfg.tz))

    cache.mkdir(parents=True, exist_ok=True)
    jobs = [Job(s, m, seed, f) for seed in seeds for s in feature_sets for m in models for f in folds]
    todo = [j for j in jobs if not j.path(cache).exists()]
    log.info("%d fits, %d already cached", len(jobs), len(jobs) - len(todo))
    if todo:
        import multiprocessing as mp

        with ProcessPoolExecutor(workers or os.cpu_count(), mp_context=mp.get_context("fork")) as pool:
            for i, fut in enumerate(as_completed([pool.submit(_fit_predict, j, cache) for j in todo]), 1):
                log.info("[%d/%d] %s", i, len(todo), fut.result())
    frames = []
    for j in jobs:
        p = pd.read_parquet(j.path(cache))
        frames.append(p.assign(y=y.loc[p.index], features=j.features, model=j.model, seed=j.seed, fold=j.fold))
    return pd.concat(frames)


def fold_deltas(preds: pd.DataFrame) -> pd.DataFrame:
    """MAE per features x model x fold (averaged over seeds) and the effect of the signal (negative = it helps)."""
    ae = preds.assign(ae=(preds["y"] - preds["p"]).abs())
    mae = ae.groupby(["features", "model", "seed", "fold"])["ae"].mean().groupby(["features", "model", "fold"]).mean()
    out = mae.rename("MAE").reset_index()
    base = out[out["features"] == BASE].set_index(["model", "fold"])["MAE"]
    out["dMAE"] = out["MAE"] - base.reindex(pd.MultiIndex.from_frame(out[["model", "fold"]])).to_numpy()
    out.loc[out["features"].str.startswith(WITHOUT), "dMAE"] *= -1   # removal: default minus reduced matrix
    return out


def bootstrap_ci(preds: pd.DataFrame, features: str, model: str, tz: str, n: int = 2000,
                 seed: int = 0) -> tuple[float, float]:
    """95% interval of the pooled dMAE, resampling whole delivery days (hours of one day are correlated)."""
    sub = preds[(preds["model"] == model) & preds["features"].isin([BASE, features])]
    ae = (sub["y"] - sub["p"]).abs()
    hourly = ae.groupby([sub.index, sub["features"]]).mean().unstack()
    diff = (hourly[features] - hourly[BASE]) * (-1 if features.startswith(WITHOUT) else 1)
    daily = diff.groupby(diff.index.tz_convert(tz).date).agg(["sum", "count"]).to_numpy()
    pick = np.random.default_rng(seed).integers(0, len(daily), (n, len(daily)))
    s = daily[pick].sum(axis=1)
    lo, hi = np.quantile(s[:, 0] / s[:, 1], [0.025, 0.975])
    return float(lo), float(hi)


def verdicts(deltas: pd.DataFrame) -> pd.Series:
    """KEEP / DROP per feature set, with the D-15 rule of the module docstring."""
    d = deltas[deltas["features"] != BASE]
    g = d.groupby(["features", "model"])["dMAE"]
    ok = (g.mean() < 0) & (g.apply(lambda s: (s < 0).mean()) > 0.5)
    return ok.groupby("features").all().map({True: "KEEP", False: "DROP"})
