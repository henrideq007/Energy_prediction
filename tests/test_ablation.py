"""Ablation verdicts (D-15) on hand-made predictions; one tiny end-to-end run on synthetic data."""

import copy

import numpy as np
import pandas as pd
import pytest

from energy_forecast import ablation as ab
from energy_forecast.config import Config, load_config


def _preds(errors: dict[tuple[str, str], list[float]]) -> pd.DataFrame:
    """One day per fold with a constant absolute error."""
    rows = []
    for (features, model), errs in errors.items():
        for k, e in enumerate(errs):
            idx = pd.date_range(f"2026-0{k + 1}-10", periods=24, freq="h", tz="UTC")
            rows.append(pd.DataFrame({"y": 0.0, "p": e, "features": features, "model": model, "seed": 42,
                                      "fold": f"2026-0{k + 1}"}, index=idx))
    return pd.concat(rows)


BASE_ERR = {("base", "xgboost"): [10, 10, 10], ("base", "lightgbm"): [10, 10, 10]}


@pytest.mark.parametrize("xgb, lgbm, expected", [
    ([9, 9, 10.5], [9, 9, 9], "KEEP"),
    ([9, 9, 9], [9, 9, 13], "DROP"),        # LightGBM: majority of folds better but worse on average
    ([4, 10.1, 10.1], [9, 9, 9], "DROP"),   # XGBoost: better on average thanks to one fold only
    ([10, 10, 10], [10, 10, 10], "DROP"),   # no change is not an improvement
])
def test_verdict_rule(xgb, lgbm, expected):
    p = _preds({**BASE_ERR, ("fam", "xgboost"): xgb, ("fam", "lightgbm"): lgbm})
    assert ab.verdicts(ab.fold_deltas(p)).to_dict() == {"fam": expected}


def test_bootstrap_interval_brackets_a_constant_gain():
    p = _preds({**BASE_ERR, ("fam", "xgboost"): [9, 9, 9]})
    assert ab.bootstrap_ci(p, "fam", "xgboost", "Europe/Brussels", n=50) == pytest.approx((-1, -1))


def test_run_is_cached_and_base_has_no_candidate(tmp_path, monkeypatch):
    raw = copy.deepcopy(load_config().raw)
    raw["split"]["backtest"].update(first_test_month="2025-03", n_folds=2)
    idx = pd.date_range("2025-01-01", "2025-04-30 23:00", freq="h", tz="UTC")
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"price_da": rng.normal(80, 20, len(idx)), "wfr_paris_temperature_2m": rng.normal(10, 5, len(idx)),
                       "cap_BE_nuclear": 4000.0}, index=idx)
    kw = dict(models=["ridge"], workers=1)
    a = ab.run_ablation(Config(raw), df, ["wfr", "wfr+cap"], tmp_path, **kw)
    assert set(a["features"]) == {"base", "wfr", "wfr+cap"} and set(a["fold"]) == {"2025-03", "2025-04"}
    cols = ab._STATE["columns"]
    assert not any(c.startswith(("wfr_", "cap_")) for c in cols["base"])
    assert set(cols["wfr"]) - set(cols["base"]) == {"wfr_paris_temperature_2m"}
    assert set(cols["wfr+cap"]) - set(cols["wfr"]) == {"cap_BE_nuclear"}
    monkeypatch.setattr(ab, "_fit_predict", None)   # a second run must not fit anything
    pd.testing.assert_frame_equal(a, ab.run_ablation(Config(raw), df, ["wfr", "wfr+cap"], tmp_path, **kw))


def test_removing_a_default_column_scores_the_effect_of_having_it(tmp_path):
    # the model is worse without the column -> having it helps -> KEEP, with a negative dMAE and interval
    p = _preds({**BASE_ERR, ("base-x", "xgboost"): [11, 11, 11], ("base-x", "lightgbm"): [11, 11, 11]})
    d = ab.fold_deltas(p)
    assert (d.loc[d["features"] == "base-x", "dMAE"] == -1).all()
    assert ab.verdicts(d).to_dict() == {"base-x": "KEEP"}
    assert ab.bootstrap_ci(p, "base-x", "xgboost", "Europe/Brussels", n=50) == pytest.approx((-1, -1))

    X = pd.DataFrame({"a": [1.0], "b": [2.0]})
    assert ab.feature_columns(X, X, ["base", "base-a"], {}, "Europe/Brussels") == {"base": ["a", "b"], "base-a": ["b"]}
    with pytest.raises(ValueError, match="not a default feature"):
        ab.feature_columns(X, X, ["base-zzz"], {}, "Europe/Brussels")
