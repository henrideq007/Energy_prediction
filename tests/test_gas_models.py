"""Price relative to gas, and the mixes built on saved predictions."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from energy_forecast import ablation as ab
from energy_forecast import gas_models as gm
from energy_forecast.models import get_model
from energy_forecast.models.gas_relative import GasRelativeRegressor

TZ = "Europe/Brussels"


def _xy(cost, n=400, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"ccgt_srmc": cost, "price_da_lag24": rng.uniform(0.5, 1.5, n) * cost,
                      "price_da_d1_std": 10.0, "load": rng.uniform(5, 10, n)})
    return X, X["ccgt_srmc"] * X["load"] / 10


@pytest.mark.parametrize("form, lag, std", [("ratio", 1.5, 0.1), ("spread", 50.0, 10.0)])
def test_only_price_columns_are_made_relative(form, lag, std):
    X = pd.DataFrame({"ccgt_srmc": [100.0], "price_da_lag24": [150.0], "price_da_d1_std": [10.0], "ttf_gas": [40.0]})
    m = GasRelativeRegressor(LinearRegression(), form)
    out = m._relative_x(X, X["ccgt_srmc"]).iloc[0]
    assert (out["price_da_lag24"], out["price_da_d1_std"]) == (lag, std)
    assert (out["ttf_gas"], out["ccgt_srmc"]) == (40.0, 100.0)
    assert X.loc[0, "price_da_lag24"] == 150.0   # the caller's frame is untouched


def test_ratio_model_follows_gas_above_the_training_range():
    X, y = _xy(np.random.default_rng(1).uniform(50, 80, 400))
    Xt, yt = _xy(np.full(400, 160.0), seed=2)
    X, Xt = X.drop(columns="price_da_lag24"), Xt.drop(columns="price_da_lag24")
    err = {n: np.abs(get_model(n, "price_da", X.columns).fit(X, y).predict(Xt) - yt).mean()
           for n in ("xgboost", "xgboost_gas_ratio")}
    assert err["xgboost_gas_ratio"] < 5 < 30 < err["xgboost"]


@pytest.mark.parametrize("form", ["ratio", "spread"])
def test_prediction_is_back_in_eur(form):
    X, y = _xy(np.full(400, 100.0))
    p = GasRelativeRegressor(LinearRegression(), form).fit(X, y).predict(X)
    np.testing.assert_allclose(p, y, atol=1e-6)


def test_weight_control_only_changes_the_row_weights():
    X, y = _xy(np.random.default_rng(1).uniform(50, 80, 400))
    y = y + np.random.default_rng(2).normal(0, 5, 400)
    p = GasRelativeRegressor(LinearRegression(), "weight").fit(X, y).predict(X)
    np.testing.assert_allclose(p, LinearRegression().fit(X, y, sample_weight=X["ccgt_srmc"] ** -2).predict(X))
    assert not np.allclose(p, LinearRegression().fit(X, y).predict(X))


def test_weight_control_is_not_crippled_by_the_scale_of_the_weights():
    X, y = _xy(np.full(400, 100.0))   # equal costs = equal weights: must be the plain model
    plain, weighted = (get_model(n, "price_da", X.columns).fit(X, y).predict(X) for n in ("xgboost", "xgboost_gas_weight"))
    np.testing.assert_allclose(weighted, plain, rtol=1e-4)


def test_unknown_gas_price_and_wrong_use_are_refused():
    X, y = _xy(np.full(400, 100.0))
    m = GasRelativeRegressor(LinearRegression()).fit(X, y)
    with pytest.raises(ValueError, match="must be known and positive"):
        m.predict(X.assign(ccgt_srmc=np.nan))
    with pytest.raises(ValueError, match="form must be"):
        GasRelativeRegressor(LinearRegression(), "log").fit(X, y)
    with pytest.raises(ValueError, match="only makes sense for price_da"):
        get_model("xgboost_gas_ratio", "gen_wind", X.columns)


def test_n_jobs_reaches_the_inner_model():
    m = get_model("xgboost_gas_ratio", "price_da", []).set_params(n_jobs=1, regressor__n_estimators=2)
    assert m.fit(*_xy(np.full(400, 100.0))).regressor_.get_params()["n_jobs"] == 1


def _preds(errors: dict[str, list[float]], months=("2026-08", "2026-09", "2026-10")) -> pd.DataFrame:
    """One day per month, actual 0, constant forecast error per model."""
    rows = []
    for model, errs in errors.items():
        for month, e in zip(months, errs):
            idx = pd.date_range(f"{month}-10", periods=24, freq="h", tz="UTC")
            rows.append(pd.DataFrame({"y": 0.0, "p": float(e), "model": model, "seed": 42, "fold": month}, index=idx))
    return pd.concat(rows)


def _all_models(tree, gas, ridge):
    return _preds({"ridge": ridge, **{t: tree for t in gm.TREES},
                   **{f"{t}_{g}": gas for t in gm.TREES for g in (*gm.GAS_FORMS, gm.WEIGHT_CONTROL)}})


PERIODS = [{"name": "rising_gas", "start": "2026-07-01", "end": "2026-11-01"}]


def _verdicts(preds):
    v = gm.variants(preds)
    return gm.verdicts(v, gm.period_effects(v, PERIODS, TZ))


def test_mix_values_and_effects():
    v = gm.variants(_all_models([10, 10, 10], [8, 8, 8], [-4, -4, -4]))
    p = v[v["model"] == "xgboost"].groupby("features")["p"].first()
    assert (p["mix_ridge"], p["gas_ratio"], p["mix_gas_ratio_ridge"], p["mix_trees"]) == (3, 8, 2, 10)
    e = gm.period_effects(v, PERIODS, TZ).set_index(["features", "model", "period"]).loc[("gas_ratio", "xgboost", "year")]
    assert (e["dMAE"], e["ci95_low"], e["ci95_high"], e["Bias"]) == (-2, -2, -2, 8)


def test_row_order_of_the_predictions_does_not_matter():
    p = _all_models([10, 9, 8], [8, 8, 8], [-4, 20, -4])
    key = ["features", "model", "fold"]
    a, b = (gm.variants(x).groupby(key)["p"].mean() for x in (p, p.sample(frac=1, random_state=0)))
    pd.testing.assert_series_equal(a, b)


def test_past_weight_never_uses_the_month_it_is_applied_to():
    idx = range(3)
    fold, y = pd.Series(["a", "b", "c"], idx), pd.Series(0.0, idx)
    tree, ridge = pd.Series([0.0, 10, 10], idx), pd.Series([10.0, 0, 0], idx)
    w = gm.past_weights(y, tree, ridge, fold)
    assert w["a"] == 0.5 and w["b"] == 0.0   # b is told by a alone that the tree is perfect
    assert w == gm.past_weights(y, tree, ridge.where(fold != "c", 99), fold)


def test_verdict_needs_a_gain_outside_october():
    assert _verdicts(_all_models([10, 10, 10], [9, 9, 9], [10, 10, 10]))["gas_ratio"] == "PASS"
    assert _verdicts(_all_models([10, 10, 10], [9.9, 10.3, 2], [10, 10, 10]))["gas_ratio"] == "FAIL"
