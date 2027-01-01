"""Live track record: only honest forecasts and complete days are scored, and nothing already known is lost."""

import copy
import json

import numpy as np
import pandas as pd
import pytest

from energy_forecast import live_accuracy as la
from energy_forecast.config import Config, load_config

TZ = "Europe/Brussels"
TARGETS = ["price_da", "gen_total", "gen_solar", "gen_wind"]
ERROR = 5.0


@pytest.fixture
def cfg(tmp_path):
    raw = copy.deepcopy(load_config().raw)
    for k in ("reports_dir", "forecasts_dir"):
        raw["paths"][k] = str(tmp_path / k)
    return Config(raw)


@pytest.fixture
def truth():
    idx = pd.date_range("2026-10-01", "2027-02-01", freq="1h", tz="UTC")
    x = np.arange(len(idx), dtype=float)
    df = pd.DataFrame({t: 100 + 10 * i + x % 24 + x / 24 for i, t in enumerate(TARGETS)}, index=idx)
    return df.assign(fc_solar=df["gen_solar"] + 1, fc_wind=df["gen_wind"] + 1, fc_gen_total=df["gen_total"] + 1)


def local_hours(day):
    d = pd.Timestamp(day)
    return pd.date_range(d.tz_localize(TZ), (d + pd.Timedelta(days=1)).tz_localize(TZ), freq="1h", inclusive="left")


def issue(cfg, truth, day, at="11:12", error=ERROR, name=None, estimated=()):
    """Write the file `predict` would have written on D-1 at `at`."""
    hours = local_hours(day)
    out = pd.DataFrame({f"{t}_pred": truth[t].reindex(hours).to_numpy() + error for t in TARGETS}, index=hours)
    out["price_da_p10"], out["price_da_p90"] = out["price_da_pred"] - 10, out["price_da_pred"] + 10
    out.index.name = "delivery_hour_local"
    eve = pd.Timestamp(f"{pd.Timestamp(day).date() - pd.Timedelta(days=1)} {at}", tz=TZ)
    payload = {"delivery_day": day, "generated_utc": eve.tz_convert("UTC").isoformat(), "fallback": None, "estimated_inputs": list(estimated),
               "hours": json.loads(out.reset_index().to_json(orient="records", date_format="iso"))}
    (cfg.path("forecasts_dir") / (name or f"forecast_{day}.json")).write_text(json.dumps(payload))


def source(truth, calls=None):
    def fetch(cfg, start, end):
        if calls is not None:
            calls.append((start, end))
        return truth.loc[(truth.index >= start) & (truth.index < end)]
    return fetch


def at(text):
    return pd.Timestamp(text, tz=TZ)


def days(cfg):
    return pd.read_csv(cfg.path("forecasts_dir") / "live" / la.DAYS_CSV)


def test_nothing_to_score_without_a_forecast(cfg, truth):
    assert la.run(cfg, at("2026-12-30 15:00"), source(truth)) is None


def test_days_with_estimated_neighbour_forecasts_are_listed_and_counted(cfg, truth):
    issue(cfg, truth, "2026-12-30")
    assert "neighbour forecasts" not in la.run(cfg, at("2026-12-31 15:00"), source(truth))
    issue(cfg, truth, "2026-12-31", estimated=["nb_DE_LU_load_fc_lag24"])
    text = la.run(cfg, at("2027-01-01 15:00"), source(truth))
    assert "missing neighbour forecasts, counted: 2026-12-31." in text
    assert "2 forecast(s) issued on time" in text


def test_known_error_and_baselines(cfg, truth):
    issue(cfg, truth, "2026-12-30")
    text = la.run(cfg, at("2026-12-31 15:00"), source(truth))
    d = days(cfg).set_index("target")
    assert set(d.index) == set(TARGETS)
    assert np.allclose(d["MAE"], ERROR) and np.allclose(d["Bias"], ERROR)
    assert np.allclose(d["MAE_naive_week"], 7)          # the series grows by 1 a day
    assert np.allclose(d["MAE_naive_day"], [2, 2, 2, 1])  # gen_*: 48 h lag, price: 24 h lag (rows sorted by target)
    assert np.allclose(d["rMAE"], ERROR / 7, atol=1e-4)
    assert np.allclose(d["MAE_tso_forecast"].drop("price_da"), 1) and np.isnan(d.loc["price_da", "MAE_tso_forecast"])
    assert d.loc["price_da", "InRange"] == 1 and d.loc["price_da", "PeakHit"] == 1
    assert "1 forecast(s) issued on time" in text
    assert "| gen_wind | 1 | **5** | +5 | 2 | 7 | 1 | 0.71 |" in text   # every baseline is shown


def test_price_is_scored_before_delivery_and_production_after_the_day(cfg, truth):
    issue(cfg, truth, "2026-12-30")
    la.run(cfg, at("2026-12-29 15:00"), source(truth))
    assert days(cfg)["target"].tolist() == ["price_da"]
    la.run(cfg, at("2026-12-30 20:00"), source(truth))
    assert days(cfg)["target"].tolist() == ["price_da"]
    la.run(cfg, at("2026-12-31 01:00"), source(truth))
    assert len(days(cfg)) == 4


def test_a_partly_published_day_waits_then_counts_once_settled(cfg, truth):
    issue(cfg, truth, "2026-12-30")
    truth.loc[local_hours("2026-12-30")[-2:], "gen_wind"] = np.nan
    la.run(cfg, at("2026-12-31 15:00"), source(truth))
    assert "gen_wind" not in set(days(cfg)["target"])
    la.run(cfg, at("2027-01-07 15:00"), source(truth))
    assert days(cfg).set_index("target").loc["gen_wind", "n_hours"] == 22


def test_forecast_outside_the_window_or_off_schedule_never_counts(cfg, truth):
    issue(cfg, truth, "2026-12-30")
    issue(cfg, truth, "2026-12-31", at="12:00", error=0)
    issue(cfg, truth, "2027-01-01", name="forecast_2027-01-01_off_schedule.json", error=0)
    text = la.run(cfg, at("2027-01-02 15:00"), source(truth))
    assert set(days(cfg)["delivery_day"]) == {"2026-12-30"}
    assert "not counted: 2026-12-31" in text
    assert "Days without a forecast: 4 (2026-12-31, 2027-01-01, 2027-01-02, 2027-01-03)." in text


def test_a_day_is_missed_only_after_its_auction(cfg, truth):
    issue(cfg, truth, "2026-12-30")
    _, issues = la.load_forecasts(cfg, cfg.path("forecasts_dir"))
    assert la.missed_days(cfg, issues, at("2026-12-30 11:59")) == []
    assert la.missed_days(cfg, issues, at("2026-12-30 12:00")) == ["2026-12-31"]


def test_revisions_are_followed_until_the_day_is_settled(cfg, truth):
    issue(cfg, truth, "2026-12-30")
    calls = []
    la.run(cfg, at("2026-12-31 15:00"), source(truth, calls))
    revised = truth.assign(gen_wind=truth["gen_wind"] + 2)
    la.run(cfg, at("2027-01-07 15:00"), source(revised, calls))
    assert days(cfg).set_index("target").loc["gen_wind", "MAE"] == pytest.approx(ERROR - 2)
    la.run(cfg, at("2027-01-08 15:00"), source(truth, calls))
    assert len(calls) == 2   # settled: no more download, the last value stays
    assert days(cfg).set_index("target").loc["gen_wind", "MAE"] == pytest.approx(ERROR - 2)


def test_failed_series_keeps_the_known_values(cfg, truth):
    issue(cfg, truth, "2026-12-30")
    la.run(cfg, at("2026-12-31 15:00"), source(truth))
    la.run(cfg, at("2027-01-01 15:00"), source(truth[["price_da"]]))
    assert len(days(cfg)) == 4


def test_lost_record_is_rebuilt_from_the_forecast_files(cfg, truth):
    for d in ("2026-12-01", "2027-01-10"):
        issue(cfg, truth, d)
    now = at("2027-01-20 15:00")
    first = la.run(cfg, now, source(truth))
    for f in (cfg.path("forecasts_dir") / "live").iterdir():
        f.unlink()
    assert la.run(cfg, now, source(truth)) == first
    assert days(cfg)["delivery_day"].nunique() == 2


def test_failed_download_of_an_old_day_is_asked_again(cfg, truth):
    issue(cfg, truth, "2026-12-01")
    la.run(cfg, at("2027-01-20 15:00"), source(truth[["price_da"]]))
    la.run(cfg, at("2027-01-21 15:00"), source(truth))
    assert len(days(cfg)) == 4


def test_25_hour_day(cfg, truth):
    issue(cfg, truth, "2026-10-25")
    la.run(cfg, at("2026-10-26 15:00"), source(truth))
    assert (days(cfg)["n_hours"] == 25).all() and np.allclose(days(cfg)["MAE"], ERROR)


def test_direction_ignores_the_jump_over_a_missing_day(cfg, truth):
    truth["price_da"] = 50.0 + np.arange(len(truth)) % 2
    issue(cfg, truth, "2026-12-28", error=0)
    issue(cfg, truth, "2026-12-30", error=100)
    la.run(cfg, at("2026-12-31 15:00"), source(truth))
    h, i = la.load_forecasts(cfg, cfg.path("forecasts_dir"))
    s = la.scored_hours(cfg, la.update_hours(cfg, h, pd.DataFrame(), at("2026-12-31 15:00"), source(truth)), i, at("2026-12-31 15:00"))
    assert la.score(s[s["target"] == "price_da"], TZ)["DirAcc"] == 1


def test_report_judges_against_the_backtest_from_seven_days_on(cfg, truth):
    rep = cfg.path("reports_dir")
    rows = [{"target": t, "model": "ridge", "MAE": 3.0, "rMAE": 0.5} for t in TARGETS]
    pd.DataFrame(rows).to_csv(rep / "leaderboard.csv", index=False)
    pd.DataFrame([{**r, "fold": f, "MAE": m} for r in rows for f, m in (("a", 2.0), ("b", 4.0))]).to_csv(
        rep / "backtest_fold_metrics.csv", index=False)
    for d in pd.date_range("2026-12-01", "2026-12-06"):
        issue(cfg, truth, str(d.date()))
    assert "too early" in la.run(cfg, at("2026-12-07 15:00"), source(truth))
    issue(cfg, truth, "2026-12-07")
    text = la.run(cfg, at("2026-12-08 15:00"), source(truth))
    assert "3.0 (2.0 to 4.0)" in text and "**no, worse**" in text


def test_average_is_compared_with_each_half_on_the_days_that_have_them(cfg, truth):
    issue(cfg, truth, "2026-12-30")                          # an older file, without the two halves
    issue(cfg, truth, "2026-12-31")
    f = cfg.path("forecasts_dir") / "forecast_2026-12-31.json"
    payload = json.loads(f.read_text())
    for h in payload["hours"]:
        h["gen_wind_own"], h["gen_wind_elia"] = h["gen_wind_pred"] + 4, h["gen_wind_pred"] - 4     # errors: 9 and 1
    f.write_text(json.dumps(payload))
    text = la.run(cfg, at("2027-01-01 15:00"), source(truth))
    assert "| gen_wind | 1 | **5** | 9 | 1 |" in text and "| gen_solar | 1 |" not in text
    d = days(cfg).set_index(["delivery_day", "target"])
    assert d.loc[("2026-12-31", "gen_wind"), "MAE_own"] == 9 and np.isnan(d.loc[("2026-12-30", "gen_wind"), "MAE_own"])
