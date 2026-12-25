"""Do a mix with ridge, or a price relative to gas, improve the tree models when gas rises?

Works on the long predictions of `ablation.run_ablation`, for one feature set at a time. Each idea becomes a
variant of a boosting model, so that `ablation.fold_deltas` and `ablation.verdicts` apply unchanged:
  base          the boosting model as it is today
  gas_ratio     fitted on price / gas-plant cost   (models/gas_relative.py)
  gas_spread    fitted on price - gas-plant cost
  gas_weight    control added after the first results: price as it is, rows weighted by 1 / cost^2
  mix_ridge     0.5 x base + 0.5 x ridge
  mix_ridge_past  the same with the weight that was best on the EARLIER test months (0.5 for the first)
  mix_gas_ratio_ridge, mix_gas_spread_ridge   0.5 x the gas model + 0.5 x ridge
  mix_trees     0.5 x XGBoost + 0.5 x LightGBM: control, is ridge needed or does any second model help?

Rule, fixed before the first run. PASS only if, for BOTH boosting models:
  1. D-15: the mean fold MAE goes down and a majority of the 12 folds improves;
  2. the MAE of the rising-gas period (Jul-Oct 2026) goes down too;
  3. the mean fold MAE still goes down without October 2026.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from energy_forecast import ablation as ab
from energy_forecast.metrics import all_metrics
from energy_forecast.periods import period_labels

TREES = ("xgboost", "lightgbm")
GAS_FORMS = ("gas_ratio", "gas_spread")
WEIGHT_CONTROL = "gas_weight"
MODELS = TREES + tuple(f"{t}_{g}" for t in TREES for g in (*GAS_FORMS, WEIGHT_CONTROL))
CONTROL = "mix_trees"
WEIGHTS = np.linspace(0, 1, 11)   # weight of ridge


def past_weights(y: pd.Series, p: pd.Series, ridge: pd.Series, fold: pd.Series) -> dict[str, float]:
    """Ridge weight of each fold = the one with the lowest MAE on the hours of all earlier folds."""
    names = sorted(fold.unique())
    out = {names[0]: 0.5}
    for name in names[1:]:
        m = (fold < name).to_numpy()
        errors = [(y[m] - (1 - w) * p[m] - w * ridge[m]).abs().mean() for w in WEIGHTS]
        out[name] = float(WEIGHTS[int(np.argmin(errors))])
    return out


def variants(preds: pd.DataFrame) -> pd.DataFrame:
    """Long predictions (features = variant, model = boosting model) from the fits of one feature set."""
    wide = {(m, s): g.sort_index() for (m, s), g in preds.groupby(["model", "seed"])}   # same row order everywhere
    ridge = next(g["p"] for (m, _), g in wide.items() if m == "ridge")   # no randomness: one fit serves every seed
    frames = []
    for seed in sorted({s for m, s in wide if m in TREES}):
        for tree in TREES:
            ref = wide[tree, seed]
            p = {ab.BASE: ref["p"], **{g: wide[f"{tree}_{g}", seed]["p"] for g in (*GAS_FORMS, WEIGHT_CONTROL)}}
            p["mix_ridge"] = (p[ab.BASE] + ridge) / 2
            w = ref["fold"].map(past_weights(ref["y"], p[ab.BASE], ridge, ref["fold"]))
            p["mix_ridge_past"] = (1 - w) * p[ab.BASE] + w * ridge
            for g in GAS_FORMS:
                p[f"mix_{g}_ridge"] = (p[g] + ridge) / 2
            p[CONTROL] = (wide[TREES[0], seed]["p"] + wide[TREES[1], seed]["p"]) / 2
            for name, values in p.items():
                frames.append(ref[["y", "fold", "seed"]].assign(p=values, features=name, model=tree))
    return pd.concat(frames)


def block_ci(diff: pd.Series, tz: str, block_days: int = 7, n: int = 5000, seed: int = 0) -> tuple[float, float]:
    """95% interval of the mean of an hourly series, resampling blocks of consecutive days (errors persist for days)."""
    day = diff.index.tz_convert(tz).tz_localize(None).normalize()
    block = (day - day.min()).days // block_days
    b = diff.groupby(np.asarray(block)).agg(["sum", "count"]).to_numpy()
    s = b[np.random.default_rng(seed).integers(0, len(b), (n, len(b)))].sum(axis=1)
    lo, hi = np.quantile(s[:, 0] / s[:, 1], [0.025, 0.975])
    return float(lo), float(hi)


def period_effects(v: pd.DataFrame, periods: list[dict], tz: str) -> pd.DataFrame:
    """MAE, bias and MAE change against `base` per variant x model x period ("year" = every test hour)."""
    v = v.assign(ae=(v["y"] - v["p"]).abs(), err=v["p"] - v["y"], hour=v.index)
    hourly = v.groupby(["features", "model", "hour"])[["ae", "err"]].mean()   # mean over seeds
    rows = []
    for (features, model), g in hourly.groupby(["features", "model"]):
        g = g.droplevel(["features", "model"])
        diff = g["ae"] - hourly.loc[(ab.BASE, model), "ae"]
        label = period_labels(g.index, periods, tz)
        for name in ["year", *(p["name"] for p in periods)]:
            m = np.ones(len(g), bool) if name == "year" else (label == name).to_numpy()
            lo, hi = block_ci(diff[m], tz)
            rows.append({"features": features, "model": model, "period": name, "MAE": g.loc[m, "ae"].mean(),
                         "Bias": g.loc[m, "err"].mean(), "dMAE": diff[m].mean(), "ci95_low": lo, "ci95_high": hi})
    return pd.DataFrame(rows)


def year_metrics(v: pd.DataFrame, naive: pd.Series, tz: str) -> pd.DataFrame:
    """The project metrics (D-10) on the whole year, mean over seeds, per variant x model."""
    rows = [{"features": f, "model": m, **all_metrics(g["y"], g["p"], naive, tz)}
            for (f, m, _), g in v.groupby(["features", "model", "seed"])]
    return pd.DataFrame(rows).groupby(["features", "model"]).mean().reset_index()


def verdicts(v: pd.DataFrame, effects: pd.DataFrame, rising: str = "rising_gas", hard_month: str = "2026-10") -> pd.Series:
    """PASS / FAIL per variant, with the rule of the module docstring."""
    d = ab.fold_deltas(v)
    d15 = ab.verdicts(d) == "KEEP"
    r = effects[(effects["period"] == rising) & (effects["features"] != ab.BASE)]
    in_rise = (r.set_index("features")["dMAE"] < 0).groupby("features").all()
    rest = d[(d["fold"] != hard_month) & (d["features"] != ab.BASE)].groupby(["features", "model"])["dMAE"].mean()
    return (d15 & in_rise & (rest < 0).groupby("features").all()).map({True: "PASS", False: "FAIL"})
