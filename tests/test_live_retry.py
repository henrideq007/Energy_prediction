"""Second and third try of the daily job: complete ENTSO-E downloads are kept, the rest is asked again."""

import copy
import os

import numpy as np
import pandas as pd
import pytest

from energy_forecast.config import Config, load_config
from energy_forecast.data import entsoe_source as es

DAY = (pd.Timestamp.now(tz="Europe/Brussels") + pd.DateOffset(days=1)).normalize()
END = (DAY + pd.DateOffset(days=1)).tz_convert("UTC")
START = DAY.tz_convert("UTC") - pd.Timedelta(days=35)
D1_END = DAY.tz_convert("UTC")                                # last known price: the end of D-1
D2_END = (DAY - pd.DateOffset(days=1)).tz_convert("UTC")      # last actual a model reads: the end of D-2


@pytest.fixture
def cfg(tmp_path):
    raw = copy.deepcopy(load_config().raw)
    raw["paths"]["raw_dir"] = str(tmp_path)
    raw["entsoe"]["request_sleep_s"] = 0
    return Config(raw)


def hourly(until, **cols):
    idx = pd.date_range(START, until, freq="1h", inclusive="left")
    return pd.DataFrame({k: np.full(len(idx), float(v)) for k, v in (cols or {"x": 1}).items()}, index=idx)


def fetch_twice(cfg, name, first, second, live=True, age_min=5):
    """Number of downloads made by the second try, and what it returned."""
    answers, calls = iter([first, second]), []

    def download(s, e):
        calls.append(name)
        return next(answers)

    es._cached_fetch(cfg, name, download, START, END, live=live)
    for f in (cfg.path("raw_dir") / "entsoe").iterdir():
        then = pd.Timestamp.now(tz="UTC").timestamp() - age_min * 60
        os.utime(f, (then, then))
    out = es._cached_fetch(cfg, name, download, START, END, live=live)
    return len(calls) - 1, out


@pytest.mark.parametrize("name, until", [("price_BE", D1_END), ("loadfc_BE", END), ("load_BE", D2_END), ("gen_BE", D2_END),
                                         ("wsfc_FR", D1_END), ("genfc_FR", D1_END)])
def test_complete_download_is_kept_and_a_short_one_is_asked_again(cfg, name, until):
    full, short = hourly(until), hourly(until - pd.Timedelta(hours=1))
    assert fetch_twice(cfg, name, full, full)[0] == 0
    next((cfg.path("raw_dir") / "entsoe").iterdir()).unlink()
    again, out = fetch_twice(cfg, name, short, full)
    assert again == 1 and len(out) == len(full)


def test_hole_in_the_last_days_is_asked_again(cfg):
    full = hourly(D1_END)
    assert fetch_twice(cfg, "price_BE", full.drop(full.index[-30]), full)[0] == 1


def test_types_left_empty_by_entsoe_do_not_count_as_holes(cfg):
    gen = hourly(D2_END, nuclear=1, hydro_pumped_storage=np.nan, wind_offshore=np.nan, fossil_oil=np.nan)
    assert fetch_twice(cfg, "gen_BE", gen, gen)[0] == 0
    gen.loc[gen.index[-3], "nuclear"] = np.nan
    assert not es._reusable(gen, "gen_BE", END)


def test_missing_offshore_wind_forecast_is_a_hole(cfg):
    """`fc_wind` would silently become onshore only."""
    ws = hourly(D1_END, solar=1, wind_onshore=1, wind_offshore=1)
    assert es._reusable(ws, "wsfc_DE_LU", END)
    ws.loc[ws.index[-24:], "wind_offshore"] = np.nan
    assert not es._reusable(ws, "wsfc_DE_LU", END)
    assert not es._reusable(ws.assign(wind_offshore=np.nan), "wsfc_DE_LU", END)


@pytest.mark.parametrize("day", ["2026-03-28", "2026-03-29", "2026-03-30", "2026-03-31", "2026-10-24", "2026-10-25",
                                 "2026-10-26", "2026-10-27", "2026-12-31"])
def test_needed_hours_cover_the_lags_on_clock_change_days(day):
    d0 = pd.Timestamp(day, tz="Europe/Brussels")
    end = (d0 + pd.DateOffset(days=1)).tz_convert("UTC")
    hours = pd.date_range(d0.tz_convert("UTC"), end, freq="1h", inclusive="left")
    assert es._live_need("load_BE", end) > hours[-1] - pd.Timedelta(hours=48)
    assert es._live_need("gen_BE", end) <= d0.tz_convert("UTC") - pd.Timedelta(hours=22)   # known well before 11:00
    assert es._live_need("price_BE", end) == hours[0]
    assert es._live_need("loadfc_BE", end) == end


@pytest.mark.parametrize("live", [True, False])
def test_neighbour_forecasts_are_kept_only_in_a_live_run(cfg, monkeypatch, live):
    from energy_forecast.data import entsoe_extra
    seen = []
    monkeypatch.setattr(entsoe_extra, "_cached_fetch", lambda *a, live: seen.append(live) or pd.DataFrame())
    entsoe_extra._neighbour_fundamentals(cfg, None, START, END, forecasts_only=live)
    assert set(seen) == {live}


@pytest.mark.parametrize("kw", [{"age_min": 61}, {"live": False}])
def test_old_download_or_ordinary_fetch_is_never_kept(cfg, kw):
    full = hourly(D1_END)
    assert fetch_twice(cfg, "price_BE", full, full, **kw)[0] == 1


def test_second_live_run_only_asks_for_what_is_missing(cfg, monkeypatch):
    """The whole ENTSO-E step, with a load forecast that comes out between two tries."""
    asked = []

    class Client:
        published = False

        def __getattr__(self, query):
            def answer(zone, start, end):
                asked.append(f"{query}_{zone}")
                if query == "query_load_forecast":
                    return hourly(END if self.published else D1_END, forecasted_load=1)
                if query == "query_wind_and_solar_forecast":
                    return hourly(D1_END, solar=1, wind_onshore=1)
                return {"query_load": hourly(D2_END, actual_load=1),
                        "query_generation": hourly(D2_END, nuclear=1)}.get(query, hourly(D1_END))
            return answer

    client = Client()
    monkeypatch.setattr(es, "_client", lambda: client)
    es.fetch_entsoe(cfg, START, END, live=True)
    assert len(asked) == 9
    asked.clear()
    client.published = True
    df = es.fetch_entsoe(cfg, START, END, live=True)
    assert asked == ["query_load_forecast_BE"]
    assert df["load_forecast"].notna().sum() == len(hourly(END))
    asked.clear()
    es.fetch_entsoe(cfg, START, END, live=True)
    assert asked == []
