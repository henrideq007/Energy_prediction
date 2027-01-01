"""Live forecast: only inputs available before noon, a complete forecast or a clear refusal."""

import copy
import json
import shutil

import joblib
import numpy as np
import pandas as pd
import pytest

from energy_forecast import cli, predict
from energy_forecast.config import Config, load_config
from energy_forecast.data import build_dataset as bd
from energy_forecast.data import elia
from energy_forecast.data.synthetic import make_synthetic
from energy_forecast.postprocess import is_dark
from energy_forecast.predict import LiveForecastError
from energy_forecast.train import pick_best, train_final

TZ = "Europe/Brussels"
DAY = pd.Timestamp("2024-08-20").date()
ON_TIME = pd.Timestamp("2024-08-19 11:20", tz=TZ)
ELIA_11H = ["elia_wind_dayahead11hforecast", "elia_solar_dayahead11hforecast"]


# --------------------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def data():
    df = make_synthetic("2024-05-01", "2024-08-22")
    df["elia_wind_dayahead11hforecast"] = df["gen_wind"].interpolate() * 1.05
    df["elia_solar_dayahead11hforecast"] = df["gen_solar"] * 0.95
    return df


def _cfg(folder):
    raw = copy.deepcopy(load_config().raw)
    for k in ("processed_dir", "reports_dir", "models_dir", "forecasts_dir", "raw_dir"):
        raw["paths"][k] = str(folder / k)
    return Config(raw)


@pytest.fixture
def cfg(tmp_path):
    return _cfg(tmp_path)


@pytest.fixture(scope="module")
def trained(data, tmp_path_factory):
    """Folder of the trained models, fitted once for the module."""
    c = _cfg(tmp_path_factory.mktemp("trained"))
    train_final(c, data.loc[: "2024-08-10"], model_override="ridge")
    return c.path("models_dir")


def as_known_at_issue(df, day=DAY):
    """What the sources return on D-1 at 11:20: no price for D, no actuals after D-1 10:00, no 18:00 run."""
    d0 = pd.Timestamp(day).tz_localize(TZ).tz_convert("UTC")
    end = (pd.Timestamp(day) + pd.Timedelta(days=1)).tz_localize(TZ).tz_convert("UTC")
    df = df.loc[(df.index >= d0 - pd.Timedelta(days=predict.HISTORY_DAYS)) & (df.index < end)].copy()
    df.loc[df.index >= d0, [c for c in df if c.startswith(("price_da", "fc_"))]] = np.nan
    df.loc[df.index >= d0, [c for c in df if c.startswith("nb_")]] = np.nan
    df.loc[df.index >= d0 - pd.Timedelta(hours=14),
           [c for c in df if c.startswith(("gen_", "load_actual")) or c.endswith("_measured")]] = np.nan
    return df


@pytest.fixture
def live(cfg, data, trained, monkeypatch):
    """Trained models + a fake download; returns run(now, df=..., **kw)."""
    shutil.copytree(trained, cfg.path("models_dir"), dirs_exist_ok=True)

    def run(now=ON_TIME, df=None, day=DAY, error=None, **kw):
        calls = {}

        def fake_build(cfg_, **k):
            calls.update(k)
            if error is not None:
                raise error
            return as_known_at_issue(data) if df is None else df

        clock = iter(now if isinstance(now, list) else [now] * 10)
        monkeypatch.setattr(bd, "build_dataset", fake_build)
        monkeypatch.setattr(predict.pd.Timestamp, "now", staticmethod(lambda tz=None: next(clock)), raising=False)
        out = predict.predict_live(cfg, day, **kw)
        return out, calls
    return run


@pytest.fixture(autouse=True)
def _patchable_clock(monkeypatch):
    """pd.Timestamp is a C type: give predict.py a subclass whose now() can be replaced."""
    class Clock(pd.Timestamp):
        pass

    class PD:
        Timestamp = Clock

        def __getattr__(self, name):
            return getattr(pd, name)
    monkeypatch.setattr(predict, "pd", PD())


def saved(cfg):
    return sorted(p.name for p in cfg.path("forecasts_dir").iterdir())


# --------------------------------------------------------------------------- the live run
def test_on_time_run_gives_24_hours_for_the_four_targets(cfg, live):
    out, calls = live()
    preds = out[[f"{t}_pred" for t in cfg.all_targets]]
    assert preds.shape == (24, 4) and np.isfinite(preds.to_numpy()).all()
    assert calls["live"] is True and calls["save"] is False
    assert saved(cfg) == [f"forecast_{DAY}.csv", f"forecast_{DAY}.json"]


def test_live_solar_is_zero_at_night(live):
    out, _ = live()
    night = is_dark(out.index)
    assert 0 < night.sum() < 24 and (out["gen_solar_pred"][night] == 0).all()
    assert out["gen_solar_pred"].max() > 0 and (out["gen_total_pred"] > 0).all()


def test_live_wind_and_solar_are_averaged_with_elia_and_nothing_else_is(cfg, live, data):
    averaged, _ = live()
    payload = json.loads((cfg.path("forecasts_dir") / f"forecast_{DAY}.json").read_text())
    assert payload["elia_average"] == {"gen_wind": 0.5, "gen_solar": 0.5}
    cfg.raw["models"]["elia_average"] = {}
    alone, _ = live()
    for target, column in zip(("gen_wind", "gen_solar"), ELIA_11H):
        elia = data[column].reindex(averaged.index.tz_convert("UTC")).to_numpy()
        light = ~is_dark(averaged.index) if target == "gen_solar" else np.full(24, True)
        np.testing.assert_allclose(averaged[f"{target}_pred"][light], ((alone[f"{target}_pred"] + elia) / 2)[light])
        np.testing.assert_allclose(averaged[f"{target}_elia"], elia)
        np.testing.assert_allclose(averaged[f"{target}_own"], alone[f"{target}_pred"])
    assert not any(c.endswith("_own") for c in alone)
    for target in ("price_da", "gen_total"):
        np.testing.assert_allclose(averaged[f"{target}_pred"], alone[f"{target}_pred"])


@pytest.mark.parametrize("column", [*ELIA_11H, "load_forecast", "w_brussels_temperature_2m", "price_da_FR"])
def test_missing_input_stops_the_run(cfg, live, data, column):
    with pytest.raises(LiveForecastError, match=column):
        live(df=as_known_at_issue(data).drop(columns=column))
    assert saved(cfg) == []


def test_missing_gas_or_carbon_price_uses_the_fallback_models(cfg, live, data):
    train_final(cfg, data.loc[: "2024-08-10"], targets=["price_da"], model_override="xgboost_gas_ratio")
    b = joblib.load(cfg.path("models_dir") / "price_da.joblib")
    assert {m.form for m in [b["model"], *b["quantiles"].values()]} == {"ratio"}    # range on the same scale
    assert {q: m.regressor.alpha for q, m in b["quantiles"].items()} == {0.1: 0.1, 0.9: 0.9}
    assert b["fallback"]["model_name"] == "xgboost" and set(b["fallback"]["quantiles"]) == {0.1, 0.9}
    for cal in (b["range"], b["fallback"]["range"]):                                # both calibrated (D-36)
        assert cal["scale"] == "width" and cal["hours"] >= 28 * 24
    assert set(b["features"]) - set(b["fallback"]["features"]) == {"ttf_gas", "eua_carbon", "ccgt_srmc"}

    path = cfg.path("forecasts_dir") / f"forecast_{DAY}.json"
    normal = live()[0]
    assert json.loads(path.read_text())["fallback"] is None and json.loads(path.read_text())["range_calibrated"] is True
    for column in ("ttf_gas", "eua_carbon"):
        df = as_known_at_issue(data)
        df[column] = np.nan
        out = live(df=df)[0]
        assert len(out) == 24 and np.isfinite(out.filter(regex="_(pred|p10|p90)$").to_numpy()).all()
        assert not np.allclose(out["price_da_pred"], normal["price_da_pred"])
        assert column in json.loads(path.read_text())["fallback"]
    # the fallback does not excuse any other hole
    with pytest.raises(LiveForecastError, match="load_forecast"):
        live(df=df.drop(columns="load_forecast"))


@pytest.mark.parametrize("hole, expected", [("2024-08-01", "xgboost_gas_ratio"), ("2024-01-01", "xgboost")])
def test_training_survives_a_dead_carbon_source(cfg, data, monkeypatch, hole, expected):
    """The weekly retrain must not stop: rows without a price are left out, or the ordinary model is trained."""
    from energy_forecast import train
    small = train.get_model
    monkeypatch.setattr(train, "get_model", lambda *a, **k: small(*a, **k).set_params(
        **{("regressor__" if "_gas_" in a[0] else "") + "n_estimators": 5}))
    df = data.loc[: "2024-08-10"].copy()
    df.loc[hole:, "eua_carbon"] = np.nan
    train_final(cfg, df, targets=["price_da"], model_override="xgboost_gas_ratio")
    b = joblib.load(cfg.path("models_dir") / "price_da.joblib")
    assert b["model_name"] == expected and b["fallback"]["model_name"] == "xgboost"
    assert b["range"] and b["fallback"]["range"]      # months without a carbon price do not stop the calibration


def test_models_saved_without_a_fallback_still_refuse(cfg, live, data):
    for f in cfg.path("models_dir").glob("*.joblib"):
        b = joblib.load(f)
        del b["fallback"]
        joblib.dump(b, f)
    with pytest.raises(LiveForecastError, match="ttf_gas"):
        live(df=as_known_at_issue(data).drop(columns="ttf_gas"))


def test_short_hole_in_tomorrows_forecast_is_not_interpolated(cfg, live, data):
    df = as_known_at_issue(data)
    df.loc[pd.Timestamp("2024-08-20 12:00", tz=TZ).tz_convert("UTC"), ELIA_11H[0]] = np.nan
    with pytest.raises(LiveForecastError, match=r"elia_wind_dayahead11hforecast \(1/24 h\)"):
        live(df=df)
    assert saved(cfg) == []


def test_flat_input_is_not_missing(live, data):
    df = as_known_at_issue(data)
    df["eua_carbon"] = 80.0      # constant over the 35-day window: a real value, not a missing one
    assert len(live(df=df)[0]) == 24


@pytest.mark.parametrize("now, reason", [("2024-08-19 10:59", "too early"), ("2024-08-19 12:00", "too late"),
                                         ("2024-08-19 16:25", "too late"), ("2024-08-18 11:30", "too early")])
def test_no_forecast_outside_the_window(cfg, live, now, reason):
    with pytest.raises(LiveForecastError, match=reason):
        live(now=pd.Timestamp(now, tz=TZ))
    assert saved(cfg) == []


def test_run_that_ends_after_noon_is_refused(cfg, live):
    with pytest.raises(LiveForecastError, match="too late"):
        live(now=[ON_TIME, pd.Timestamp("2024-08-19 12:01", tz=TZ)])
    assert saved(cfg) == []


def test_off_schedule_run_never_looks_like_a_real_forecast(cfg, live):
    live(now=pd.Timestamp("2024-08-19 16:00", tz=TZ), allow_off_schedule=True)
    assert saved(cfg) == [f"forecast_{DAY}_off_schedule.csv", f"forecast_{DAY}_off_schedule.json"]


@pytest.mark.parametrize("day, now, first, last", [
    ("2024-01-15", "2024-01-14 10:00", "2024-01-14 11:00", "2024-01-14 12:00"),   # CET
    ("2024-03-31", "2024-03-30 10:00", "2024-03-30 11:00", "2024-03-30 12:00"),   # 23-h day
    ("2024-10-27", "2024-10-26 09:00", "2024-10-26 11:00", "2024-10-26 12:00")])  # 25-h day
def test_issue_window_is_local_time(cfg, day, now, first, last):
    assert predict.issue_window(cfg, pd.Timestamp(day).date()) == (pd.Timestamp(first, tz=TZ), pd.Timestamp(last, tz=TZ))


def test_autumn_day_only_excuses_the_unknowable_price_lag():
    idx = pd.date_range("2024-10-27", "2024-10-28", freq="1h", tz=TZ, inclusive="left").tz_convert("UTC")
    rows = pd.DataFrame({"price_da_lag24": 50.0, "load_actual_lag48": 1.0}, index=idx)
    bundles = {"price_da": {"features": list(rows.columns)}}
    rows.iloc[-1, 0] = np.nan                                     # D 00:00, unknown at the issue time
    assert predict.missing_inputs(rows, pd.DataFrame(index=idx), bundles, TZ) == {}
    rows.iloc[[5, -1]] = np.nan
    assert predict.missing_inputs(rows, pd.DataFrame(index=idx), bundles, TZ) == {"price_da_lag24": 1, "load_actual_lag48": 2}


# --------------------------------------------------------------------------- models usable at 11:00
def test_model_reading_the_18h_run_is_refused_before_downloading(cfg, live, data):
    train_final(cfg, data.loc[: "2024-08-10"], targets=["gen_solar"], model_override="tso_forecast")
    with pytest.raises(LiveForecastError, match=r"18:00: gen_solar \(tso_forecast\)"):
        live(error=AssertionError("downloaded anyway"))


def test_failed_download_is_a_clear_refusal_without_the_url(cfg, live):
    with pytest.raises(LiveForecastError, match="a data source failed: ConnectionError") as e:
        live(error=ConnectionError("https://x?securityToken=SECRET"))
    assert "SECRET" not in str(e.value) and e.value.__suppress_context__
    with pytest.raises(LiveForecastError, match="no day-ahead price for BE"):
        live(error=RuntimeError("ENTSO-E returned no day-ahead price for BE"))
    assert saved(cfg) == []


def test_empty_entsoe_price_is_named(cfg, monkeypatch):
    from energy_forecast.data import entsoe_source
    monkeypatch.setattr(entsoe_source, "_client", lambda: None)
    monkeypatch.setattr(entsoe_source, "_cached_fetch", lambda *a, **k: pd.DataFrame())
    with pytest.raises(RuntimeError, match="no day-ahead price for BE"):
        entsoe_source.fetch_entsoe(cfg, pd.Timestamp("2026-12-01", tz="UTC"), pd.Timestamp("2026-12-02", tz="UTC"))


def test_live_weather_skips_the_candidate_points(cfg, monkeypatch):
    from energy_forecast.data import weather
    idx = pd.date_range("2026-12-20", periods=3, freq="1h", tz="UTC")
    monkeypatch.setattr(weather, "_fetch_location", lambda url, la, lo, v, p: pd.DataFrame(1.0, index=idx, columns=v))
    cols = weather.fetch_weather(cfg, idx[0], idx[-1], source="live").columns
    assert len(cols) and all(c.startswith("w_") for c in cols)


def test_no_model_at_all_is_refused(cfg):
    with pytest.raises(LiveForecastError, match="no trained models"):
        predict._load_bundles(cfg)


def test_missing_model_is_refused(cfg, live):
    (cfg.path("models_dir") / "gen_total.joblib").unlink()
    with pytest.raises(LiveForecastError, match="no trained model for gen_total"):
        live()


def test_pick_best_skips_the_tso_forecast(cfg):
    pd.DataFrame({"target": ["gen_solar"] * 4, "model": ["tso_forecast", "elia_11am", "ridge", "lightgbm"], "MAE": [168, 170, 222, 175]}
                 ).to_csv(cfg.path("reports_dir") / "leaderboard.csv", index=False)
    assert pick_best(cfg, "gen_solar") == "lightgbm"


def test_cli_exits_with_a_clear_message(cfg, monkeypatch, capsys):
    def refuse(*a, **k):
        raise LiveForecastError("2 input(s) missing")
    monkeypatch.setattr(predict, "predict_live", refuse)
    with pytest.raises(SystemExit) as e:
        cli.main(["predict"])
    assert e.value.code == 2
    assert "FORECAST NOT ISSUED: 2 input(s) missing" in capsys.readouterr().err


# --------------------------------------------------------------------------- Elia
def _records(times, **cols):
    return [{"datetime": t.isoformat(), **{k: v[i] for k, v in cols.items()}} for i, t in enumerate(times)]


class _Resp:
    def __init__(self, data):
        self.data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self.data


def test_unpublished_elia_value_is_nan_not_zero(monkeypatch):
    t = pd.date_range("2026-12-21", periods=3, freq="15min", tz="UTC")
    seen = {}

    def get(url, params, **kw):
        seen.update(params)
        return _Resp(_records(t, x=[0, 0, 7], n_x=[1, 0, 2], n_rows=[1, 1, 5]))
    monkeypatch.setattr(elia.requests, "get", get)
    args = ("https://x", "ods209", None, {"api_x": "x"}, t[0], t[-1])
    full = elia._export_year(*args)
    assert list(full.columns) == ["x"]
    assert full["x"].iloc[0] == 0 and np.isnan(full["x"].iloc[1])   # a real 0 stays, an unpublished one does not
    assert full["x"].iloc[2] == 7                                   # history: unchanged
    assert np.isnan(elia._export_year(*args, partial=True)["x"].iloc[2])   # live: 2 regions of 5 is not a total
    assert "count(api_x) as n_x" in seen["select"] and "count(*) as n_rows" in seen["select"]


def test_live_wind_adds_tomorrow_and_leaves_the_cache_alone(cfg, monkeypatch):
    broken = False
    start, end = pd.Timestamp("2026-12-20", tz="UTC"), pd.Timestamp("2026-12-26", tz="UTC")
    f = "dayahead11hforecast"

    def fake(base, ds, where, fields, a, b, partial=False):
        idx = pd.date_range(a, b, freq="15min", tz="UTC", inclusive="left")
        if ds == "ods031":     # history, plus old values for tomorrow
            return pd.DataFrame({f: 100.0}, index=idx[(idx < "2026-12-23") | (idx >= "2026-12-25")])
        if ds == "ods086":
            if broken:
                raise ConnectionError
            return pd.DataFrame({f: np.where(idx < pd.Timestamp("2026-12-23", tz="UTC"), np.nan, 200.0)}, index=idx)
        return pd.DataFrame()
    monkeypatch.setattr(elia, "_export_year", fake)
    monkeypatch.setitem(cfg.raw["elia"], "technologies", ["wind"])
    col = f"elia_wind_{f}"
    live_df = elia.fetch_elia(cfg, start, end, live=True)[col]
    assert live_df.loc["2026-12-25"].eq(200).all() and live_df.loc["2026-12-21"].eq(100).all()
    assert list((cfg.path("raw_dir") / "elia").iterdir()) == []
    broken = True              # the old values of ods031 must not replace a failed download
    assert elia.fetch_elia(cfg, start, end, live=True)[col].index.max() < pd.Timestamp("2026-12-24", tz="UTC")


def test_year_cached_before_31_december_is_fetched_again():
    idx = pd.date_range("2026-01-01", "2026-12-31 23:45", freq="15min", tz="UTC")
    full = pd.DataFrame({"measured": 1.0}, index=idx)
    future_rows = full.where(np.asarray(idx < pd.Timestamp("2026-12-30", tz="UTC"))[:, None])
    assert elia._year_complete(full, 2026, "ods209")
    assert not elia._year_complete(full.loc[:"2026-12-27"], 2026, "ods209")
    assert not elia._year_complete(future_rows, 2026, "ods209")      # rows up to 31 Dec, but no actuals yet
    assert elia._year_complete(full.loc[:"2026-10-25"], 2026, "ods032")  # closed dataset


def test_unfinished_cached_year_survives_a_failed_download(cfg, monkeypatch):
    idx = pd.date_range("2024-01-01", "2024-12-20", freq="1h", tz="UTC")
    f = cfg.path("raw_dir") / "elia" / "wind_ods031_2024.parquet"
    f.parent.mkdir()
    pd.DataFrame({"measured": 5.0}, index=idx).to_parquet(f)
    monkeypatch.setitem(cfg.raw["elia"], "technologies", ["wind"])
    args = (cfg, pd.Timestamp("2024-01-01", tz="UTC"), pd.Timestamp("2024-12-31", tz="UTC"))

    def fail(*a, **k):
        raise ConnectionError
    for download in (fail, lambda *a, **k: pd.DataFrame()):
        monkeypatch.setattr(elia, "_export_year", download)
        assert elia.fetch_elia(*args)["elia_wind_measured"].notna().sum() == len(idx)
        assert len(pd.read_parquet(f)) == len(idx)


@pytest.mark.parametrize("adopted", [[], ["nb_fc"]])
def test_live_dataset_skips_the_candidate_sources(cfg, monkeypatch, adopted):
    cfg.raw["features"]["price_families"] = adopted
    from energy_forecast.data import commodities, entsoe_extra, entsoe_source, jao_source, weather
    start, end = pd.Timestamp("2026-12-20", tz="UTC"), pd.Timestamp("2026-12-22", tz="UTC")
    idx = pd.date_range(start, end, freq="1h", tz="UTC", inclusive="left")
    one = lambda c: pd.DataFrame({c: 1.0}, index=idx)  # noqa: E731
    monkeypatch.setattr(entsoe_source, "fetch_entsoe", lambda *a, live: one("price_da") if live else pytest.fail("not live"))
    monkeypatch.setattr(weather, "fetch_weather", lambda *a, **k: one("w_x"))
    monkeypatch.setattr(commodities, "fetch_commodities", lambda *a: one("ttf_gas"))
    monkeypatch.setattr(elia, "fetch_elia", lambda *a, live=False: one("elia_live" if live else "elia"))
    for m, name in ((entsoe_extra, "fetch_entsoe_extra"), (jao_source, "fetch_jao")):
        monkeypatch.setattr(m, name, lambda *a: pytest.fail("candidate source queried"))
    # the neighbour forecasts are downloaded only once a model uses them (D-33), without the neighbour actuals
    queried = []
    monkeypatch.setattr(entsoe_extra, "_client", lambda: None)
    monkeypatch.setattr(entsoe_extra, "_cached_fetch", lambda c, name, *a, live: queried.append(name) or one("x"))
    out = list(bd.build_dataset(cfg, start, end, save=False, live=True))
    assert [c for c in out if not c.startswith("nb_")] == ["price_da", "w_x", "ttf_gas", "elia_live"]
    assert {q.split("_")[0] for q in queried} == ({"loadfc", "wsfc", "genfc"} if adopted else set())
    assert ("nb_FR_load_fc" in out) == bool(adopted)


def test_24h_lag_is_excused_only_on_the_last_hour_of_the_25_hour_day():
    hours = pd.date_range("2025-10-26", "2025-10-27", freq="1h", tz=TZ, inclusive="left").tz_convert("UTC")
    col = "nb_FR_load_fc_lag24"
    rows = pd.DataFrame({col: 1.0}, index=hours)
    rows.iloc[-1] = np.nan
    bundles = {"price_da": {"features": [col]}}
    assert len(hours) == 25 and predict.missing_inputs(rows, rows, bundles, TZ) == {}
    rows.iloc[-2] = np.nan
    assert predict.missing_inputs(rows, rows, bundles, TZ) == {col: 1}


def test_adopted_families_reach_the_live_price_model_only(cfg, data, monkeypatch):
    """D-33: trained and live matrices agree, a hole in an adopted Elia input stops the run, production models ignore them."""
    df = data.assign(nb_FR_load_fc=data["load_forecast"] * 5, elia_wind_measured=data["gen_wind"])
    bundles = {}
    for target in cfg.all_targets:
        train_final(cfg, df.loc[:"2024-08-10"], targets=[target], model_override="ridge")
        bundles[target] = joblib.load(cfg.path("models_dir") / f"{target}.joblib")["features"]
    adopted = {"nb_FR_load_fc_lag24", "nb_FR_load_fc_lag168", "elia_wind_measured_lag48", "elia_wind_measured_lag168"}
    assert adopted <= set(bundles["price_da"])
    assert not any(adopted & set(f) for t, f in bundles.items() if t != "price_da")

    known = as_known_at_issue(df)
    assert len(predict.predict_from_frame(cfg, known, DAY, strict=True)) == 24
    known.loc[known.index >= pd.Timestamp("2024-08-18", tz=TZ), "elia_wind_measured"] = np.nan
    with pytest.raises(LiveForecastError, match="elia_wind_measured_lag48"):
        predict.predict_from_frame(cfg, known, DAY, strict=True)


def test_neighbour_gaps_are_filled_from_the_latest_earlier_week_only():
    idx = pd.date_range("2026-12-01", periods=24 * 28, freq="1h", tz="UTC")
    df = pd.DataFrame({"nb_FR_load_fc": np.arange(len(idx), dtype=float), "load_forecast": 1.0, "nb_FR_load_actual": 1.0}, index=idx)
    full = df.copy()
    df.iloc[-24:] = np.nan                       # last day: a week earlier is known
    df.iloc[-24 * 8:-24 * 8 + 12, 0] = np.nan    # except its first 12 hours: two weeks earlier
    out = predict.fill_neighbour_gaps(df)
    lag = full["nb_FR_load_fc"] - out["nb_FR_load_fc"]
    assert (lag.iloc[-24:-12] == 336).all() and (lag.iloc[-12:] == 168).all()
    assert (lag.iloc[-24 * 8:-24 * 8 + 12] == 168).all() and (lag.drop(lag.index[-24:]).drop(lag.index[-24 * 8:-24 * 8 + 12]) == 0).all()
    assert out["load_forecast"].isna().sum() == 24                        # Belgian inputs are never estimated
    assert out["nb_FR_load_actual"].isna().sum() == 24                    # nor what really happened abroad
    df["nb_FR_load_fc"] = full["nb_FR_load_fc"].where(idx < idx[-24 * 15])
    assert predict.fill_neighbour_gaps(df)["nb_FR_load_fc"].iloc[-24:].isna().all()    # older than two weeks: stays missing


@pytest.mark.parametrize("gap_day, feature", [("2024-08-19", "lag24"), ("2024-08-13", "lag168")])
def test_unpublished_neighbour_forecast_does_not_stop_the_run(cfg, live, data, monkeypatch, gap_day, feature):
    """D-39, 1 January 2027: the German forecasts were never published, no other input was missing."""
    from energy_forecast import train
    full_size = train.get_model
    monkeypatch.setattr(train, "get_model", lambda name, *a, **k: full_size(name, *a, **k).set_params(
        **({} if name == "ridge" else {"n_estimators": 5})))
    col, midnight = "nb_DE_LU_load_fc", pd.Timestamp(gap_day, tz=TZ)
    df = data.assign(**{col: data["load_forecast"] * 5 + data["price_da"] * 50})
    train_final(cfg, df.loc[:"2024-08-10"], targets=["price_da"], model_override="ridge")
    path = cfg.path("forecasts_dir") / f"forecast_{DAY}.json"
    complete = as_known_at_issue(df)
    normal = live(df=complete)[0]
    assert json.loads(path.read_text())["estimated_inputs"] == []

    gap = (complete.index >= midnight) & (complete.index < midnight + pd.Timedelta(days=1))
    known, by_hand = complete.copy(), complete.copy()
    known.loc[gap, col] = np.nan
    by_hand.loc[gap, col] = complete[col].shift(168)[gap]
    out, payload = live(df=known)[0], json.loads(path.read_text())
    assert payload["estimated_inputs"] == [f"{col}_{feature}"] and payload["fallback"] is None
    pd.testing.assert_frame_equal(out, live(df=by_hand)[0], check_exact=False)
    assert not np.allclose(out["price_da_pred"], normal["price_da_pred"])
    for t in ("gen_total", "gen_wind", "gen_solar"):
        np.testing.assert_allclose(out[f"{t}_pred"], normal[f"{t}_pred"])

    gas = live(df=known.assign(ttf_gas=np.nan))[0]                       # both gaps on the same day
    assert np.isfinite(gas["price_da_pred"]).all() and "ttf_gas" in gas.attrs["fallback"]
    assert gas.attrs["estimated_inputs"] == [f"{col}_{feature}"]
    with pytest.raises(LiveForecastError, match="1 input.*price_da_FR_lag24"):      # any other hole still stops it
        live(df=known.assign(price_da_FR=known["price_da_FR"].where(known.index < pd.Timestamp("2024-08-19", tz=TZ))))
    with pytest.raises(LiveForecastError, match=f"{col}_lag24"):                    # nothing recent to reuse
        live(df=known.drop(columns=col))


def test_data_without_elia_columns_still_gives_a_forecast(cfg, data):
    """The `demo` command: synthetic data, no Elia series, nothing to average with."""
    df = data.drop(columns=ELIA_11H)
    train_final(cfg, df.loc[: "2024-08-10"], model_override="ridge")
    out = predict.predict_from_frame(cfg, df, DAY)
    assert out["gen_wind_elia"].isna().all()
    np.testing.assert_allclose(out["gen_wind_pred"], out["gen_wind_own"])
