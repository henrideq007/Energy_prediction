"""Elia Open Data (Opendatasoft API v2.1) — Belgian TSO wind & solar estimates and forecasts.

DP-027 (solar) and DP-028 (wind). Each dataset carries several forecast RUNS, which matters
for leakage (decision D-16):
    weekaheadforecast    issued about a week before delivery  -> safely known at D-1 11:00
    dayahead11hforecast  issued on D-1 at 11:00               -> same-time feature per D-29, pending the D-16 check (T52)
    dayaheadforecast     latest day-ahead run (D-1 evening)   -> after our issue time
    measured             estimated actual production          -> lag-only
Used by every model: the 11AM run (D-29). By the price models, lagged: the other runs of `elia_live` (D-33).

Datasets (checked 3 Nov 2026 on opendata.elia.be):
    ods031  wind, historical, 15-min, from 2015, 5 rows per timestamp (offshore + region x grid) -> summed
    ods032  solar, historical, 15-min, Oct 2020 -> 25 Oct 2026, region 'Belgium'
    ods086  wind, near real time, includes tomorrow -> live forecast only (ods031 lags 1-2 days)
    ods209  solar, successor of ods032 from 26 Oct 2026, region 'Belgium', gridconnectiontype 'Total'
    ods210  solar, near real time, replaces the discontinued ods087 -> live forecast only (ods209 had no
            11AM run for the next day at 11:42 on 20 Dec 2026)
"""

from __future__ import annotations

import logging
from collections.abc import Iterable

import pandas as pd
import requests

from energy_forecast.config import Config
from energy_forecast.data.utils import to_hourly_utc

log = logging.getLogger(__name__)
UA = {"User-Agent": "energy-forecast-research/0.1"}

FIELDS = ["measured", "weekaheadforecast", "dayahead11hforecast", "dayaheadforecast"]

SOLAR_209_FIELDS = {"measured_upscaled": "measured",  # no week-ahead run in this dataset
                    "dayahead11hforecast": "dayahead11hforecast", "dayaheadforecast": "dayaheadforecast",
                    "dayahead11hconfidence10": "dayahead11h_p10", "dayahead11hconfidence90": "dayahead11h_p90"}

DATASETS = {
    # name: (dataset id, where filter, fields mapping {api field: our field})
    "wind": [("ods031", None, {f: f for f in FIELDS})],
    "solar": [
        ("ods032", "region='Belgium'", {**{f: f for f in FIELDS},
                                        "dayahead11hconfidence10": "dayahead11h_p10",
                                        "dayahead11hconfidence90": "dayahead11h_p90"}),
        ("ods209", "region='Belgium' and gridconnectiontype='Total'",
         SOLAR_209_FIELDS),
    ],
}


# Near-real-time datasets: from today 00:00 Brussels to a few days ahead. Same row layout as the historical
# ones (wind: offshore + region x grid, summed; solar: region 'Belgium'). Live forecast only.
# Checked on 24 Dec 2026: Elia fills the `dayahead11h*` wind fields days in advance with its most recent
# forecast and freezes them at the 11AM run. A value there is always a forecast already published, but
# only from 11:00 on D-1 is it the 11AM run -> `predict` does not start before 11:00.
LIVE_DATASETS = {
    "wind": [("ods086", None, {"realtime": "measured", **{f: f for f in FIELDS[1:]}})],
    "solar": [("ods210", "region='Belgium' and gridconnectiontype='Total'",
               {"measured": "measured", **{k: v for k, v in SOLAR_209_FIELDS.items() if v != "measured"}})],
}
LIVE_LOOKBACK_DAYS = 4


def mask_unpublished(df: pd.DataFrame, fields: Iterable[str], partial: bool = False) -> pd.DataFrame:
    """NaN where nothing is published, then drop the helper counts `n_<field>` and `n_rows`.

    The API's sum() returns 0, not null, when every value of a timestamp is null, so an unpublished
    forecast looks like "0 MW" (seen on 20 Dec 2026: solar for the next day = 0 at noon).
    `partial` (live) also masks a timestamp where only some of the summed rows have a value: its sum
    would be too low. History keeps those, as before, so that training data do not change.
    """
    df = df.copy()
    for f in fields:
        n = df[f"n_{f}"]
        df[f] = df[f].where((n > 0) & ((n == df["n_rows"]) | (not partial)))
    return df.drop(columns=[c for c in df.columns if c.startswith("n_")])


# Datasets that will not grow any more: last hour they hold
CLOSED = {"ods032": pd.Timestamp("2026-10-25 22:00", tz="UTC")}


def _year_complete(df: pd.DataFrame, year: int, ds: str) -> bool:
    """A cached year is final only if actuals reach its last hour: it may have been written mid-year, and
    Elia also returns rows for hours to come."""
    last = min(pd.Timestamp(f"{year}-12-31 23:00", tz="UTC"), CLOSED.get(ds, pd.Timestamp.max.tz_localize("UTC")))
    if df.empty:
        return True
    done = df["measured"].last_valid_index()
    return done is not None and done >= last


def _export_year(base_url: str, ds: str, where: str | None, fields: dict, y_start: pd.Timestamp,
                 y_end: pd.Timestamp, partial: bool = False) -> pd.DataFrame:
    sel = ", ".join(f"sum({api}) as {ours}, count({api}) as n_{ours}" for api, ours in fields.items())
    w = f"datetime >= '{y_start:%Y-%m-%dT%H:%M:%S}Z' and datetime < '{y_end:%Y-%m-%dT%H:%M:%S}Z'"
    if where:
        w += f" and {where}"
    r = requests.get(f"{base_url}/{ds}/exports/json", headers=UA, timeout=300,
                     params={"select": f"datetime, {sel}, count(*) as n_rows", "where": w, "group_by": "datetime", "timezone": "UTC"})
    r.raise_for_status()
    df = pd.DataFrame(r.json())
    if df.empty:
        return df
    df.index = pd.to_datetime(df.pop("datetime"), utc=True)
    df = df.apply(pd.to_numeric, errors="coerce").sort_index()
    return mask_unpublished(df, fields.values(), partial=partial)


def _fetch_live(base_url: str, tech: str, end: pd.Timestamp) -> pd.DataFrame:
    """Last days up to `end` from the near-real-time dataset(s) of `tech` (never cached)."""
    parts = []
    for ds, where, fields in LIVE_DATASETS[tech]:
        try:
            log.info("Elia %s %s (near real time)", tech, ds)
            df = _export_year(base_url, ds, where, fields, end - pd.Timedelta(days=LIVE_LOOKBACK_DAYS), end,
                              partial=True)
        except Exception as exc:
            log.warning("Elia %s %s failed: %s", tech, ds, exc)
            continue
        if not df.empty:
            parts.append(df)
    return pd.concat(parts) if parts else pd.DataFrame()


def fetch_elia(cfg: Config, start: pd.Timestamp, end: pd.Timestamp, live: bool = False) -> pd.DataFrame:
    """Hourly `elia_<tech>_<run>` columns. `live`: add the near-real-time datasets, needed for delivery
    day D+1, and leave the yearly cache untouched (a 35-day window must not pass for a full year)."""
    ecfg = cfg["elia"]
    if not ecfg.get("enabled"):
        return pd.DataFrame()
    cache = cfg.path("raw_dir") / "elia"
    cache.mkdir(parents=True, exist_ok=True)
    this_year = pd.Timestamp.now(tz="UTC").year
    out = []
    for tech in ecfg.get("technologies", ["wind", "solar"]):
        parts = []
        for ds, where, fields in DATASETS[tech]:
            for y in range(start.year, end.year + 1):
                f = cache / f"{tech}_{ds}_{y}.parquet"
                cached = pd.read_parquet(f) if f.exists() and y < this_year else pd.DataFrame()
                if f.exists() and y < this_year:
                    if _year_complete(cached, y, ds):
                        parts.append(cached)
                        continue
                a = max(start, pd.Timestamp(f"{y}-01-01", tz="UTC"))
                b = min(end, pd.Timestamp(f"{y + 1}-01-01", tz="UTC"))
                try:
                    log.info("Elia %s %s %s", tech, ds, y)
                    df = _export_year(ecfg["base_url"], ds, where, fields, a, b)
                except Exception as exc:
                    log.warning("Elia %s %s %s failed: %s", tech, ds, y, exc)
                    parts.append(cached)  # an unfinished year is better than none
                    continue
                if df.empty and not cached.empty:
                    df = cached
                elif not live:
                    df.to_parquet(f)
                if not df.empty:
                    parts.append(df)
        if live:
            # ods031 already has rows for tomorrow, frozen at an old forecast (up to 700 MW off on 24 Dec
            # 2026): never let them stand in for the near-real-time data if that download fails.
            today = (end.tz_convert(cfg.tz) - pd.DateOffset(days=2)).normalize()
            parts = [p.loc[p.index < today] for p in parts if not p.empty]
            recent = _fetch_live(ecfg["base_url"], tech, end)
            if not recent.empty:
                parts.append(recent)
        parts = [p for p in parts if not p.empty]
        if not parts:
            continue
        # later datasets win, but only where they have a value (an unpublished run must not hide one)
        d = parts[-1]
        for older in reversed(parts[:-1]):
            d = d.combine_first(older)
        out.append(to_hourly_utc(d).add_prefix(f"elia_{tech}_"))
    if not out:
        return pd.DataFrame()
    df = pd.concat(out, axis=1)
    return df.loc[(df.index >= start) & (df.index < end)]
