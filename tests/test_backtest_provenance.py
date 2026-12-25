"""Each run in experiments.jsonl records what its numbers depend on: data, seed, library versions."""

import json

import numpy as np
import pandas as pd

from energy_forecast import backtest as bt


def _df() -> pd.DataFrame:
    idx = pd.date_range("2026-01-01", periods=48, freq="h", tz="UTC")
    return pd.DataFrame({"price_da": np.arange(48.0), "ttf_gas": 30.0}, index=idx)


def test_fingerprint_is_stable_and_sees_every_change():
    ref = bt.dataset_fingerprint(_df())
    assert bt.dataset_fingerprint(_df()) == ref
    one_value = _df()
    one_value.iloc[7, 1] = 30.01
    changed = [one_value, _df().rename(columns={"ttf_gas": "gas"}), _df().iloc[:-1], _df().shift(freq="24h")]
    assert ref not in {bt.dataset_fingerprint(d) for d in changed}


def test_fingerprint_ignores_the_sign_of_zero():
    plus, minus = _df(), _df()
    plus.iloc[3, 1], minus.iloc[3, 1] = 0.0, -0.0
    assert bt.dataset_fingerprint(plus) == bt.dataset_fingerprint(minus)


def test_provenance_is_json_and_names_the_model_libraries():
    p = json.loads(json.dumps(bt.provenance(_df(), 42)))
    assert p["random_state"] == 42
    assert p["dataset"]["rows"] == 48
    assert set(bt.MODEL_LIBRARIES) <= set(p["env"])
