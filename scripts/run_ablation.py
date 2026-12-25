"""Ablation of the candidate driver families on the price model (T56, D-15, D-30).

    python scripts/run_ablation.py                              # every family, seed 42
    python scripts/run_ablation.py --seeds 42 43 44 --combine   # + the kept families together

    python scripts/run_ablation.py --families base-res_share_fc   # is a default column worth having?

Writes {summary.csv, fold_metrics.csv} in reports/ablation (or reports/<--out>) and never touches reports/leaderboard.csv,
which `train` reads to pick the best model. Fits are cached in reports/cache/ (git-ignored) per dataset
file; delete that folder after changing features, models or configuration.
"""

from __future__ import annotations

import argparse
import hashlib
import logging

import pandas as pd

from energy_forecast import ablation as ab
from energy_forecast.config import load_config


def summarise(preds: pd.DataFrame, tz: str) -> pd.DataFrame:
    d = ab.fold_deltas(preds)
    verdict = ab.verdicts(d)
    ae = preds.assign(ae=(preds["y"] - preds["p"]).abs())
    pooled = ae.groupby(["features", "model", "seed"])["ae"].mean().groupby(["features", "model"]).mean()
    rows = []
    for (features, model), g in d.groupby(["features", "model"], sort=False):
        lo, hi = ab.bootstrap_ci(preds, features, model, tz) if features != ab.BASE else (0.0, 0.0)
        sign = -1 if features.startswith(ab.WITHOUT) else 1   # dMAE = effect of having the signal
        rows.append({"features": features, "model": model, "MAE": pooled[features, model],
                     "dMAE_pooled": sign * (pooled[features, model] - pooled[ab.BASE, model]), "dMAE_fold_mean": g["dMAE"].mean(),
                     "ci95_low": lo, "ci95_high": hi, "folds_better": int((g["dMAE"] < 0).sum()), "folds": len(g),
                     "seeds": preds["seed"].nunique(), "verdict": verdict.get(features, "")})
    return pd.DataFrame(rows).sort_values(["dMAE_fold_mean", "features"])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--families", nargs="+", help="default: every family of config candidate_features; a+b = together; "
                   "base-<column> = default matrix without that column, not combinable with +")
    p.add_argument("--models", nargs="+", default=list(ab.ABLATION_MODELS))
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--folds", type=int)
    p.add_argument("--out", default="ablation", help="sub-folder of reports/ for the result tables")
    p.add_argument("--combine", action="store_true", help="also test all kept families together")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    cfg = load_config()
    data = cfg.path("processed_dir") / "dataset_clean.parquet"
    df = pd.read_parquet(data)
    reports = cfg.path("reports_dir")
    cache = reports / "cache" / f"ablation-{hashlib.sha256(data.read_bytes()).hexdigest()[:12]}"
    sets = a.families or list(cfg["candidate_features"])
    kw = dict(models=a.models, seeds=a.seeds, n_folds=a.folds)
    preds = ab.run_ablation(cfg, df, sets, cache, **kw)
    if a.combine:
        v = ab.verdicts(ab.fold_deltas(preds))
        kept = [s for s in sets if v[s] == "KEEP" and not s.startswith(ab.WITHOUT)]
        if len(kept) > 1:
            preds = ab.run_ablation(cfg, df, [*sets, "+".join(kept)], cache, **kw)
    out = reports / a.out
    out.mkdir(exist_ok=True)
    summary = summarise(preds, cfg.tz)
    summary.round(4).to_csv(out / "summary.csv", index=False)
    ab.fold_deltas(preds).round(4).to_csv(out / "fold_metrics.csv", index=False)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
