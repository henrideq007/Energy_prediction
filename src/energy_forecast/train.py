"""Train the final models on all available history and save them to models/."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone

import joblib
import pandas as pd

from energy_forecast.calibration import calibrate
from energy_forecast.config import Config
from energy_forecast.features import feature_options, make_xy, with_baseline_columns, without_gas
from energy_forecast.models import get_model
from energy_forecast.models.gas_relative import COST

log = logging.getLogger(__name__)


# Best on the backtest for solar and total production, but it copies the TSO forecast published ~18:00 on
# D-1 (D-29): unusable at the 11:00 issue time, where it would silently fall back to last week's values.
NOT_AVAILABLE_AT_ISSUE = ("tso_forecast",)
REFERENCES = ("elia_11am",)   # someone else's forecast: a yardstick, never the model we train


def pick_best(cfg: Config, target: str, default: str = "lightgbm") -> str:
    """Best backtested model for `target` among those that can run at the issue time."""
    board_path = cfg.path("reports_dir") / "leaderboard.csv"
    if board_path.exists():
        board = pd.read_csv(board_path)
        g = board[(board.target == target) & ~board.model.isin([*NOT_AVAILABLE_AT_ISSUE, *REFERENCES])].sort_values("MAE")
        if not g.empty:
            return str(g.iloc[0]["model"])
    return default


def interval_model(name: str) -> str:
    """LightGBM quantile model on the same scale as the point model `name` (a quantile of price / cost, times
    the cost, is the quantile of the price)."""
    _, sep, form = name.partition("_gas_")
    return f"lightgbm{sep}{form}"


def _fit(cfg: Config, target: str, X: pd.DataFrame, y: pd.Series, name: str) -> dict:
    """Point model `name`, plus the P10 / P90 models for the price and the calibration of their range (D-36)."""
    model = get_model(name, target, X.columns, random_state=cfg["random_state"])
    model.fit(X, y)
    bundle = {"model": model, "features": list(X.columns), "target": target, "model_name": name}
    if target == cfg["targets"]["price"]:
        def quantile_model(q: float):
            return get_model(interval_model(name), target, X.columns, random_state=cfg["random_state"], quantile=q)

        qs = [q for q in cfg["models"]["quantiles"] if q != 0.5]
        bundle["quantiles"] = {q: quantile_model(q).fit(X, y) for q in qs}
        cal = cfg["models"]["range_calibration"]
        needs_cost = "_gas_" in name or (cal["scale"] == "cost" and COST in X)
        known = (X[COST] > 0) if needs_cost else pd.Series(True, index=X.index)
        bundle["range"] = None if len(qs) < 2 else calibrate(quantile_model, X[known], y[known], min(qs), max(qs), cal["months"], cal["scale"],
                                                                cal["joint"], cfg.tz)
    return bundle


def train_final(cfg: Config, df: pd.DataFrame, targets: list[str] | None = None,
                model_override: str | None = None) -> dict:
    out_dir = cfg.path("models_dir")
    targets = targets or [t for t in cfg.all_targets if t in df.columns]
    summary = {}
    for target in targets:
        X, y = make_xy(df, target, **feature_options(cfg, target))
        name = model_override or pick_best(cfg, target)
        if "_gas_" in name and not (COST in X and (X[COST] > 0).any()):
            ordinary = name.partition("_gas_")[0]
            log.warning("%s: no gas or carbon price at all in the data, training %s instead of %s", target, ordinary, name)
            name = ordinary
        Xm = with_baseline_columns(X, df, name)  # fc_* only for the tso_forecast baseline (D-29)
        bundle = _fit(cfg, target, Xm, y, name)
        no_gas = without_gas(Xm.columns)
        if len(no_gas) < Xm.shape[1]:
            # used by `predict` on days when the gas or carbon price is missing (D-35)
            bundle["fallback"] = _fit(cfg, target, Xm[no_gas], y, name.partition("_gas_")[0])

        joblib.dump(bundle, out_dir / f"{target}.joblib")
        meta = {"target": target, "model": name, "fallback": bundle.get("fallback", {}).get("model_name"),
                "range": bundle.get("range"), "fallback_range": bundle.get("fallback", {}).get("range"),
                "n_rows": len(X), "n_features": X.shape[1],
                "train_start": str(X.index.min()), "train_end": str(X.index.max()),
                "trained_utc": datetime.now(timezone.utc).isoformat()}
        (out_dir / f"{target}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        summary[target] = meta
        log.info("Trained %s with %s on %s rows", target, name, len(X))
    return summary
