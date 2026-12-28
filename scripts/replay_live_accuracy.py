"""Check the live scoring on past forecasts: a backtest replayed as live files must give the leaderboard's errors.

    python scripts/publish_data.py restore
    python scripts/replay_live_accuracy.py --predictions DIR   # DIR: predictions_<target>.parquet of the leaderboard run

The forecasts are written to a temporary folder, never to forecasts/. Backtest files hold no P10-P90 range.
"""

from __future__ import annotations

import argparse
import copy
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from energy_forecast import live_accuracy as la
from energy_forecast.config import Config, load_config
from energy_forecast.data.build_dataset import load_dataset
from energy_forecast.predict import issue_window
from energy_forecast.train import pick_best


def write_forecasts(cfg: Config, predictions: Path) -> None:
    preds = pd.DataFrame({f"{t}_pred": pd.read_parquet(predictions / f"predictions_{t}.parquet")[pick_best(cfg, t)]
                          for t in cfg.all_targets}).tz_convert(cfg.tz)
    preds.index.name = "delivery_hour_local"
    for day, g in preds.groupby(preds.index.date):
        payload = {"delivery_day": str(day), "generated_utc": issue_window(cfg, day)[0].tz_convert("UTC").isoformat(),
                   "hours": json.loads(g.reset_index().to_json(orient="records", date_format="iso"))}
        (cfg.path("forecasts_dir") / f"forecast_{day}.json").write_text(json.dumps(payload), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--predictions", type=Path, required=True)
    a = p.parse_args()
    raw = copy.deepcopy(load_config().raw)
    data = load_dataset(Config(raw))
    with tempfile.TemporaryDirectory() as tmp:
        raw["paths"]["forecasts_dir"] = tmp
        cfg = Config(raw)
        write_forecasts(cfg, a.predictions)
        la.run(cfg, data.index.max(), lambda _, start, end: data.loc[(data.index >= start) & (data.index < end)])
        hours = pd.read_csv(Path(tmp) / "live" / la.HOURS_CSV, parse_dates=["hour_utc"])
        _, issues = la.load_forecasts(cfg, Path(tmp))
        scored = la.scored_hours(cfg, hours, issues, data.index.max())
    for t in cfg.all_targets:
        m, ref = la.score(scored[scored["target"] == t], cfg.tz), la.backtest_reference(cfg, t)
        print(f"{t:<10} {m['n_days']} days  MAE {m['MAE']:.2f} (leaderboard {ref['MAE']:.2f})  rMAE {m['rMAE']:.3f} ({ref['rMAE']:.3f})")
        if not np.allclose([m["MAE"], m["rMAE"]], [ref["MAE"], ref["rMAE"]], rtol=0.01):
            raise SystemExit(f"{t}: the live scoring does not reproduce the leaderboard")


if __name__ == "__main__":
    main()
