"""The gas, weather and JAO caches must not freeze a year or month at a download made before its last day."""

import sys
import types

import pandas as pd
import pytest

from energy_forecast.config import Config
from energy_forecast.data import commodities, jao_source, weather


def _days(start: str, end: str, value: float) -> pd.Series:
    idx = pd.date_range(start, end, freq="D")
    return pd.Series(value, index=idx, name="price")


class _Response:
    content = b""

    def raise_for_status(self) -> None:
        pass


@pytest.fixture
def the(monkeypatch):
    """Fake THE API: `answers[year]` is the parsed price series, a missing year is a failed download."""
    answers, asked = {}, []

    def get(url, params=None, **kwargs):
        asked.append(int(params["startDate"][:4]))
        if asked[-1] not in answers:
            raise ConnectionError("down")
        return _Response()

    monkeypatch.setattr(commodities.requests, "get", get)
    monkeypatch.setattr(commodities, "parse_the_xml", lambda content: answers[asked[-1]])
    return answers, asked


def _gas(cache, start="2026-06-01", end="2027-01-04"):
    return commodities.gas_from_the(cache, pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC"))


def test_unfinished_gas_year_is_completed_then_kept(tmp_path, the):
    answers, asked = the
    _days("2026-01-01", "2026-12-26", 1.0).to_frame().to_parquet(tmp_path / "the_vtp_2026.parquet")
    answers[2026] = _days("2026-01-01", "2026-12-31", 2.0)
    answers[2027] = _days("2027-01-01", "2027-01-02", 3.0)

    s = _gas(tmp_path)
    assert list(s.index) == list(pd.date_range("2026-01-01", "2027-01-02"))
    assert asked == [2026, 2027]

    asked.clear()
    pd.testing.assert_series_equal(_gas(tmp_path), s)
    assert asked == [2027]                                   # 2026 is final, 2027 is not


def test_failed_or_short_gas_download_keeps_the_known_days(tmp_path, the):
    answers, _ = the
    f = tmp_path / "the_vtp_2026.parquet"
    _days("2026-01-01", "2026-12-26", 1.0).to_frame().to_parquet(f)
    assert _gas(tmp_path).index.max() == pd.Timestamp("2026-12-26")            # both years fail

    answers[2026] = _days("2026-12-25", "2026-12-28", 2.0)
    s = _gas(tmp_path)
    assert len(s) == 362 and s["2026-12-24"] == 1.0 and s["2026-12-25"] == 2.0  # fresh values win
    assert len(pd.read_parquet(f)) == 362


def test_weather_year_is_saved_only_once_the_archive_reaches_its_end(tmp_path, monkeypatch):
    cfg = Config({
        "weather": {"source": "archive", "variables": ["temperature_2m"], "locations": {"brussels": [50.85, 4.35]}},
        "paths": {"raw_dir": str(tmp_path)},
    })
    calls, late = [], []

    def fetch(url, lat, lon, variables, params):
        if "start_date" in params:
            calls.append((params["start_date"], params["end_date"]))
            a, b = pd.Timestamp(params["start_date"], tz="UTC"), pd.Timestamp(params["end_date"], tz="UTC")
        else:
            today = pd.Timestamp.now(tz="UTC").normalize()
            a = today - pd.Timedelta(days=params["past_days"])
            b = today + pd.Timedelta(days=params["forecast_days"] - 1)
        idx = pd.date_range(a, b + pd.Timedelta(hours=23), freq="h")
        d = pd.DataFrame(1.0, index=idx, columns=variables)
        if late:
            d.iloc[-5:] = float("nan")
        return d

    monkeypatch.setattr(weather, "_fetch_location", fetch)

    def run(now: str) -> pd.DataFrame:
        calls.clear()
        monkeypatch.setattr(pd.Timestamp, "now", classmethod(lambda cls, tz=None: pd.Timestamp(now, tz=tz)))
        return weather.fetch_weather(cfg, pd.Timestamp("2026-01-01", tz="UTC"), pd.Timestamp(now, tz="UTC"))

    late.append(True)
    run("2027-01-06")                                        # 31 December is asked for but not complete yet
    late.clear()
    for now, last in [("2027-01-03", "2026-12-28"), ("2027-01-10", "2026-12-31")]:
        w = run(now)
        assert calls[0] == ("2026-01-01", last)
        assert len(w.loc["2026-12-25":"2026-12-31"]) == 7 * 24 and w.notna().all().all()
    run("2027-01-17")
    assert calls == [("2027-01-01", "2027-01-11")]           # 2026 is now read from the cache


def test_unfinished_jao_month_is_completed_then_kept(tmp_path, monkeypatch):
    asked, down = [], set()

    class Client:
        def query_minmax_np(self, day):
            asked.append(f"{day:%m-%d}")
            if asked[-1] in down:
                raise ConnectionError("down")
            idx = pd.date_range(day, periods=24, freq="h")
            return pd.DataFrame({"mtu": idx, "minBE": -2.0, "maxBE": 2.0})

    monkeypatch.setitem(sys.modules, "jao", types.SimpleNamespace(JaoPublicationToolPandasClient=Client))
    monkeypatch.setattr(pd.Timestamp, "now", classmethod(lambda cls, tz=None: pd.Timestamp("2027-01-03", tz=tz)))
    cfg = Config({"jao": {"enabled": True, "request_sleep_s": 0}, "paths": {"raw_dir": str(tmp_path)}})
    f = tmp_path / "jao" / "minmax_np_BE_2026-12.parquet"
    f.parent.mkdir()
    known = pd.date_range("2026-12-01", "2026-12-28 23:00", freq="h", tz="Europe/Brussels").tz_convert("UTC")
    pd.DataFrame({"fb_BE_min_np": -1.0, "fb_BE_max_np": 1.0}, index=known).to_parquet(f)
    start, end = pd.Timestamp("2026-12-01", tz="UTC"), pd.Timestamp("2027-01-03", tz="UTC")

    down.add("12-10")
    out = jao_source.fetch_jao(cfg, start, end)
    assert len(out) == 33 * 24 and out.notna().all().all()
    assert out.loc["2026-12-10 12:00", "fb_BE_min_np"] == -1.0                  # failed day: known value kept
    assert out.loc["2026-12-31 12:00", "fb_BE_min_np"] == -2.0

    asked.clear()
    jao_source.fetch_jao(cfg, start, end)
    assert {d[:2] for d in asked} == {"01"}                  # December is final
