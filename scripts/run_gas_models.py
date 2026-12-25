"""Test a mix with ridge and a price relative to gas on the price model (rule and variants: energy_forecast/gas_models.py).

    python scripts/run_gas_models.py --seeds 42 43 44

Runs every variant with the default features and with the D-33 families on top (`nb_fc+elia_live`). Writes
{effects.csv, fold_metrics.csv, year_metrics.csv} in reports/gas_models and never touches reports/leaderboard.csv. Fits are cached
in reports/cache/ (git-ignored) per dataset file; delete that folder after changing features, models or configuration.
"""

from __future__ import annotations

import argparse
import hashlib
import logging

import pandas as pd

from energy_forecast import ablation as ab
from energy_forecast import gas_models as gm
from energy_forecast.config import load_config

SINGLE = ("ridge", "naive_day", "seasonal_naive_week")   # nothing random: one seed is enough
FEATURE_SETS = {ab.BASE: "without D-33", "nb_fc+elia_live": "with D-33"}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument("--folds", type=int)
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    cfg = load_config()
    data = cfg.path("processed_dir") / "dataset_clean.parquet"
    df = pd.read_parquet(data)
    reports = cfg.path("reports_dir")
    cache = reports / "cache" / f"gas-{hashlib.sha256(data.read_bytes()).hexdigest()[:12]}"
    single = ab.run_ablation(cfg, df, list(FEATURE_SETS), cache, models=SINGLE, seeds=a.seeds[:1], n_folds=a.folds)
    trees = ab.run_ablation(cfg, df, list(FEATURE_SETS), cache, models=gm.MODELS, seeds=a.seeds, n_folds=a.folds)
    preds = pd.concat([single, trees])

    effects, folds, year = [], [], []
    for features, label in FEATURE_SETS.items():
        sub = preds[preds["features"] == features]
        v = gm.variants(sub)
        e = gm.period_effects(v, cfg["split"]["backtest"]["periods"], cfg.tz)
        e["verdict"] = e["features"].map(gm.verdicts(v, e)).fillna("")
        effects.append(e.assign(inputs=label))
        folds.append(ab.fold_deltas(v).assign(inputs=label))
        refs = sub[sub["model"].isin(SINGLE)].assign(features="reference")
        naive = refs.loc[refs["model"] == "seasonal_naive_week", "p"]
        year.append(gm.year_metrics(pd.concat([v, refs]), naive, cfg.tz).assign(inputs=label))
    out = reports / "gas_models"
    out.mkdir(exist_ok=True)
    effects = pd.concat(effects)
    effects.round(4).to_csv(out / "effects.csv", index=False)
    pd.concat(folds).round(4).to_csv(out / "fold_metrics.csv", index=False)
    year = pd.concat(year)
    year.round(4).to_csv(out / "year_metrics.csv", index=False)
    print(year.round(3).to_string(index=False))
    print(effects.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
