"""Signals suggested by the EDA (residual load x gas, gas regime): values, availability at issue time, opt-in."""

import numpy as np
import pandas as pd
import pytest

from energy_forecast.config import load_config
from energy_forecast.features import (SOLAR_FC, WIND_FC, build_features, candidate_features, gas_level, gas_vs_90d,
                                      leakage_check)

POLICY = load_config()["candidate_features"]
FAMILIES = ["gas_load", "gas_regime"]
SIGNALS = {"sig_resload_x_gas", "sig_gas_level", "sig_gas_vs_90d"}


@pytest.fixture
def df():
    idx = pd.date_range("2025-01-01", periods=24 * 150, freq="h", tz="UTC")
    rng = np.random.default_rng(1)
    return pd.DataFrame({"price_da": rng.normal(80, 20, len(idx)), "load_forecast": 9000.0, WIND_FC: 1500.0,
                         SOLAR_FC: 500.0, "ttf_gas": 40.0, "eua_carbon": 70.0}, index=idx)


def test_residual_load_times_gas_value_and_missing_solar(df):
    df.iloc[0, df.columns.get_loc(SOLAR_FC)] = np.nan
    s = candidate_features(df, ["gas_load"], POLICY)["sig_resload_x_gas"]
    assert np.isnan(s.iloc[0])
    assert s.iloc[1:].to_numpy() == pytest.approx(7.0 * 40.0)   # 7 GW x 40 EUR/MWh


def test_gas_level_bins():
    s = pd.Series([10, 25, 49.9, 50, 100, 300, np.nan])
    assert gas_level(s).tolist()[:-1] == [0, 1, 1, 2, 3, 3]
    assert np.isnan(gas_level(s).iloc[-1])


def test_gas_vs_90d_uses_only_the_past(df):
    gas = df["ttf_gas"].copy()
    cut = 24 * 100
    changed = gas.copy()
    changed.iloc[cut:] = 400.0
    a, b = gas_vs_90d(gas), gas_vs_90d(changed)
    pd.testing.assert_series_equal(a.iloc[:cut], b.iloc[:cut])
    assert a.iloc[: 24 * 28 - 1].isna().all() and a.iloc[-1] == pytest.approx(1)
    assert b.iloc[cut] > 5


def test_signals_are_opt_in_and_pass_the_leakage_check(df):
    assert not SIGNALS & set(build_features(df).columns)
    X = build_features(df, candidate_families=FAMILIES, candidate_policy=POLICY)
    assert SIGNALS <= set(X.columns)
    assert leakage_check(X) == []
    assert leakage_check(pd.DataFrame({"sig_unknown": [1.0]})) == ["sig_unknown"]
