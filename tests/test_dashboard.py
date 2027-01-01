"""Dashboard: published results are shown as published, and an unscored day is never given a score."""

import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from energy_forecast.config import load_config
from energy_forecast.train import pick_best

DASHBOARD = Path(__file__).resolve().parents[1] / "dashboard"
sys.path.insert(0, str(DASHBOARD))
import live_data as ld  # noqa: E402

DAYS = ("delivery_day,target,n_hours,MAE,Bias,MeanActual,MAE_naive_day,MAE_naive_week,MAE_tso_forecast,rMAE,DirAcc,PeakHit,InRange,fallback\n"
        "2026-12-30,price_da,24,12.0,-6.0,87.4,35.2,72.1,,0.167,0.69,1.0,1.0,False\n"
        "2026-12-31,price_da,12,24.0,6.0,87.4,20.2,50.1,,0.167,0.69,1.0,0.5,False\n")


def payload(day, targets=tuple(ld.TARGETS)):
    d = pd.Timestamp(day)
    hours = pd.date_range(d.tz_localize(ld.TZ), (d + pd.Timedelta(days=1)).tz_localize(ld.TZ), freq="1h", inclusive="left")
    rows = pd.DataFrame({f"{t}_pred": [100.0 + abs(i - 4) for i in range(len(hours))] for t in targets}, index=hours)
    rows["price_da_p10"], rows["price_da_p90"] = rows["price_da_pred"] - 10, rows["price_da_pred"] + 10
    rows.index.name = "delivery_hour_local"
    issued = (d - pd.Timedelta(hours=12, minutes=40)).tz_localize(ld.TZ).tz_convert("UTC")
    return {"delivery_day": day, "generated_utc": issued.isoformat(), "fallback": None, "range_calibrated": True, "hours": json.loads(rows.reset_index().to_json(orient="records", date_format="iso"))}


def hours_csv(day="2026-12-30", known=("price_da",)):
    h = ld.forecast_hours(payload(day))
    h.loc[h["target"].isin(known), "actual"] = h["forecast"] + 5
    return h.to_csv(index=False)


def test_a_day_reads_in_brussels_time_with_its_error():
    view = ld.day_view(ld.parse_hours(hours_csv()), "2026-12-30", "price_da")
    assert view["hour"].iloc[[0, -1]].tolist() == ["00:00", "23:00"]
    assert view["clock"].iloc[0] == pd.Timestamp("2026-12-30 00:00", tz="UTC")
    assert (view["error"] == -5).all()


@pytest.mark.parametrize("day, n", [("2026-10-25", 25), ("2027-03-28", 23)])
def test_clock_change_days_keep_every_hour_with_its_own_label(day, n):
    view = ld.day_view(ld.forecast_hours(payload(day)), day, "price_da")
    assert len(view) == n and view["hour"].is_unique


def test_only_missing_days_are_looked_up_and_added():
    hours = ld.parse_hours(hours_csv())
    assert ld.days_to_look_up(hours, date(2026, 12, 30)) == ["2026-12-31"]
    both = ld.add_forecasts(hours, [payload("2026-12-31")])
    assert set(both["delivery_day"]) == {"2026-12-30", "2026-12-31"}
    assert ld.day_view(both, "2026-12-31", "price_da")["actual"].isna().all()
    assert ld.add_forecasts(hours, []) is hours


def test_first_forecast_before_any_scoring_run():
    both = ld.add_forecasts(ld.parse_hours(None), [payload("2026-12-30", targets=("price_da",))])
    assert set(both["target"]) == {"price_da"} and len(both) == 24


def test_cheapest_window_is_consecutive_and_ends_after_its_last_hour():
    label, mean = ld.cheapest_window(ld.day_view(ld.forecast_hours(payload("2026-12-30")), "2026-12-30", "price_da"))
    assert label == "03–06 h" and mean == pytest.approx(100 + 2 / 3)


def test_cheapest_window_on_the_25_hour_day():
    day = payload("2026-10-25")
    for i, row in enumerate(day["hours"]):
        row["price_da_pred"] = float(i)
    label, _ = ld.cheapest_window(ld.day_view(ld.forecast_hours(day), "2026-10-25", "price_da"))
    assert label == "00–02 (2) h"


def test_days_the_scoring_job_missed_are_looked_up():
    hours = ld.parse_hours(hours_csv())
    assert ld.days_to_look_up(hours, date(2027, 1, 1)) == ["2026-12-31", "2027-01-01", "2027-01-02"]
    assert len(ld.days_to_look_up(hours, date(2027, 3, 1))) == 15
    assert ld.days_to_look_up(ld.parse_hours(None), date(2026, 12, 29)) == ["2026-12-29", "2026-12-30"]


def test_unusual_forecasts_are_flagged():
    p = payload("2026-12-30")
    assert ld.forecast_notes(p, "price_da") == [] == ld.forecast_notes(None, "price_da")
    spare = {**p, "fallback": "no gas", "range_calibrated": False, "generated_utc": "2026-12-29T11:30:00+00:00"}
    assert len(ld.forecast_notes(spare, "price_da")) == 3 and len(ld.forecast_notes(spare, "gen_wind")) == 2
    gap = {**p, "estimated_inputs": ["nb_DE_LU_load_fc_lag24"]}
    assert "neighbouring" in ld.forecast_notes(gap, "price_da")[0] and ld.forecast_notes(gap, "gen_wind") == []


def test_issue_hour_matches_the_config():
    assert ld.ISSUE_HOUR == load_config()["forecast"]["issue_hour_local"]


def test_a_half_published_record_is_not_read_as_never_scored():
    ld.check_complete(None, None, None)
    ld.check_complete("a", "b", "c")
    with pytest.raises(RuntimeError):
        ld.check_complete("a", None, "c")


def test_a_baseline_missing_on_some_days_is_compared_over_its_own_days():
    days = pd.DataFrame({"delivery_day": ["a", "b"], "target": "gen_solar", "n_hours": 24, "MAE": [50.0, 300.0],
                         "MAE_tso_forecast": [40.0, None]})
    m = ld.overall(days, "gen_solar")
    assert (m["MAE"], m["MAE_tso_forecast"], m["MAE_tso_forecast_days"], m["MAE_tso_forecast_model"]) == (175, 40, 1, 50)
    assert ld.number(m["MAE_naive_day"], 0, "MW") == "–" and ld.number(-1234.5, 1, "MW", "+") == "-1,234.5 MW"


def test_overall_weights_days_by_their_hours():
    m = ld.overall(ld.parse_days(DAYS), "price_da")
    assert (m["n_days"], m["MAE"], m["Bias"]) == (2, pytest.approx(16), pytest.approx(-2))
    assert pd.isna(m["MAE_tso_forecast"])
    assert ld.overall(ld.parse_days(DAYS), "gen_wind")["n_days"] == 0
    assert ld.day_score(ld.parse_days(None), "2026-12-30", "price_da") is None


def test_backtest_reference_is_the_model_that_runs_live():
    cfg = load_config()
    board = pd.read_csv(cfg.path("reports_dir") / "leaderboard.csv")
    for t in ld.TARGETS:
        same = board[(board["target"] == t) & (board["model"] == pick_best(cfg, t))]["MAE"].iloc[0]
        assert ld.backtest_mae(board, t) == pytest.approx(same)


def test_missing_file_is_not_a_failure_but_an_outage_is(monkeypatch):
    class Reply:
        text, encoding = "x", None

        def __init__(self, code):
            self.status_code = code

        def raise_for_status(self):
            if self.status_code >= 400:
                raise ld.requests.HTTPError(str(self.status_code))

    monkeypatch.setattr(ld.requests, "get", lambda url, timeout: Reply(404))
    assert ld.fetch("forecasts/none.json") is None
    monkeypatch.setattr(ld.requests, "get", lambda url, timeout: Reply(503))
    with pytest.raises(ld.requests.HTTPError):
        ld.fetch("forecasts/none.json")


# --------------------------------------------------------------------------- the page itself (needs streamlit)
def open_page(monkeypatch, files):
    testing = pytest.importorskip("streamlit.testing.v1", reason="pip install -r dashboard/requirements.txt")
    import streamlit as st

    def fetch(path):
        if files is None:
            raise ld.requests.ConnectionError
        return files.get(path)

    st.cache_data.clear()
    monkeypatch.setattr(ld, "fetch", fetch)
    return testing.AppTest.from_file(str(DASHBOARD / "app.py"), default_timeout=30).run()


def tiles(page):
    return {m.label: m.value for m in page.metric}


def test_page_shows_the_published_score_and_every_target(monkeypatch):
    page = open_page(monkeypatch, {"live-accuracy/live_hours.csv": hours_csv(), "live-accuracy/live_days.csv": DAYS,
                                   "live-accuracy/live_accuracy.md": "# Live forecast accuracy\n\nUpdated 2026-12-30 10:29 (Brussels)."})
    assert not page.exception and tiles(page)["Average error (€/MWh)"] == "12.0"
    assert tiles(page)["Average error, 2 days"] == "16.0"
    for name in ("Total production", "Solar", "Wind"):
        page.segmented_control[0].set_value(name).run()
        assert not page.exception and tiles(page)["Average error (MW)"] == "–"


def test_page_marks_a_fallback_day_and_never_prints_nan(monkeypatch):
    days = DAYS.splitlines()[0] + "\n2026-12-30,gen_solar,24,50,1,90,,,40,,,,,True\n2026-12-29,gen_solar,24,300,1,90,,,,,,,,False\n"
    spare = {**payload("2026-12-30"), "fallback": "no gas"}
    page = open_page(monkeypatch, {"live-accuracy/live_hours.csv": hours_csv(known=tuple(ld.TARGETS)), "live-accuracy/live_days.csv": days,
                                   "live-accuracy/live_accuracy.md": "x", "forecasts/forecast_2026-12-30.json": json.dumps(spare)})
    page.segmented_control[0].set_value("Solar").run()
    assert not page.exception and "fallback models" in page.warning[0].value
    assert tiles(page)["Grid operator, 1 of 2 days"] == "40" and tiles(page)["Repeat latest day"] == "–"
    assert not any("nan" in v for v in tiles(page).values())


def test_page_without_results_or_without_network(monkeypatch):
    assert "No live forecast" in open_page(monkeypatch, {}).info[0].value
    page = open_page(monkeypatch, None)
    assert not page.exception and "could not be loaded" in page.error[0].value
