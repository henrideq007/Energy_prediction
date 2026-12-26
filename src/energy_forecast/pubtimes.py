"""Publication-time log (decision D-16): is tomorrow's data already published at check time?

Our forecast for delivery day D is issued on D-1 at 11:00 Brussels time (D-29,
`forecast.issue_hour_local`). A series may only be a same-time feature if it is published BEFORE
that cut-off. `scripts/check_publication_times.py` runs the checks below several times a day
(GitHub workflow `publication-times.yml`) and appends one row per series to
`reports/publication_times.csv`, kept in the GitHub release `pubtimes`.

CSV schema (rows are only ever appended; `append_rows` adds the last two columns, blank, to an older log):
    checked_at_local  "YYYY-MM-DD HH:MM", Brussels local time of the check
    delivery_day      "YYYY-MM-DD" — delivery day D+1 (Brussels), or the gas day for THE
    zone              bidding zone / hub
    series            series name (with its dataset / document id)
    status            available | not_published | empty | error: <ExceptionName>
    n_points          number of points found (0 unless available)
    fingerprint       Elia only: short hash of the day's values; it changes when a new run overwrites them
    daily_mwh         Elia only: energy of the day in MWh, to see by how much a new run moved the forecast

Sources (each is an isolated function: one failing source never stops the others):
    entsoe  ENTSO-E A65 load fc, A69 wind/solar fc, A71 generation fc, A44 day-ahead prices
    elia    Elia near-real-time wind/solar datasets, "day-ahead 11AM" run (+ latest day-ahead run).
            The "11AM" field is filled days ahead (wind: six), so "available" alone does not prove that the
            11AM run is out: the fingerprint shows when the final version arrives.
    the     THE (German gas hub) daily VTP average price, gas days today-1 and today
    jao     JAO Core final flow-based domain, min/max BE net position for D+1

`summarise()` turns the log into a per-series verdict vs the cut-off (see its docstring).
"""

from __future__ import annotations

import csv
import hashlib
import logging
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from energy_forecast.data.commodities import THE_URL, parse_the_xml

log = logging.getLogger(__name__)

TZ = "Europe/Brussels"
COLUMNS = ["checked_at_local", "delivery_day", "zone", "series", "status", "n_points",
           "fingerprint", "daily_mwh"]
# Order of the checks: ENTSO-E last, its 16 queries take 5 to 8 minutes (Dec 2026) and would push the
# Elia answer of the 10:50 check to 10:58.
SOURCES = ("elia", "the", "jao", "entsoe")
DEFAULT_ZONES = ("BE", "FR", "NL", "DE_LU")
UA = {"User-Agent": "energy-forecast-research/0.1"}

Row = dict[str, Any]
Clock = Callable[[], pd.Timestamp]

# --------------------------------------------------------------------------- ENTSO-E
ENTSOE_SERIES = {
    # series name: EntsoePandasClient method
    "load_forecast (A65)": "query_load_forecast",
    "wind_solar_forecast (A69)": "query_wind_and_solar_forecast",
    "generation_forecast (A71)": "query_generation_forecast",
    "day_ahead_prices (A44)": "query_day_ahead_prices",
}

# --------------------------------------------------------------------------- Elia
# Near-real-time Elia datasets (the historical ods031/ods032/ods209 used by data/elia.py lag ~2 days).
# ods210 replaced ods087 (discontinued) for data from 26 Oct 2026; it has one row per region and grid
# connection type, hence the filter. A wrong id or field shows up as "error: HTTPError" rows.
ELIA_WIND_NRT_DATASET = "ods086"
ELIA_SOLAR_NRT_DATASET = "ods210"
ELIA_SOLAR_WHERE = "region='Belgium' and gridconnectiontype='Total'"
ELIA_SERIES = [
    # (series name, dataset id, forecast field, row filter)
    (f"elia_wind_dayahead11h ({ELIA_WIND_NRT_DATASET})", ELIA_WIND_NRT_DATASET, "dayahead11hforecast", None),
    (f"elia_solar_dayahead11h ({ELIA_SOLAR_NRT_DATASET})", ELIA_SOLAR_NRT_DATASET, "dayahead11hforecast",
     ELIA_SOLAR_WHERE),
    # latest day-ahead run (published D-1 evening) — logged for comparison only
    (f"elia_wind_dayahead ({ELIA_WIND_NRT_DATASET})", ELIA_WIND_NRT_DATASET, "dayaheadforecast", None),
    (f"elia_solar_dayahead ({ELIA_SOLAR_NRT_DATASET})", ELIA_SOLAR_NRT_DATASET, "dayaheadforecast",
     ELIA_SOLAR_WHERE),
]
ELIA_DEFAULT_BASE_URL = "https://opendata.elia.be/api/explore/v2.1/catalog/datasets"

# --------------------------------------------------------------------------- THE / JAO
THE_SERIES = "the_vtp_daily_price"
THE_ZONE = "DE_THE"
THE_LOOKBACK_DAYS = 5
JAO_SERIES = "jao_core_minmax_np"
JAO_ZONE = "BE"

# --------------------------------------------------------------------------- summary
MIN_DAYS = 10  # fewer covered delivery days than this -> "insufficient data"
# Only a check this close to the cut-off counts: a 01:00 check cannot say what was out at 10:59.
PRE_WINDOW_MIN = 60
# Series overwritten in place: the version seen before the cut-off must equal the last version seen on
# D-1, read at least this long after the cut-off (otherwise a late run could still be missing).
VERSIONED_PREFIX = "elia_"
REFERENCE_DELAY_MIN = 60
# Which observation answers "was it known at the cut-off?": checked date - delivery_day.
# Default: the check on D-1 for delivery day D. THE gas day G is published after the gas day, so the
# relevant observation is the check on G+1 (delivery_day = checked date - 1).
DEFAULT_LEAD_DAYS = 1
LEAD_DAYS = {THE_SERIES: -1}


def _row(now: pd.Timestamp, delivery_day: Any, zone: str, series: str, status: str, n: int = 0,
         fingerprint: str = "", daily_mwh: float | str = "") -> Row:
    return {"checked_at_local": now.strftime("%Y-%m-%d %H:%M"), "delivery_day": str(pd.Timestamp(delivery_day).date()),
            "zone": zone, "series": series, "status": status, "n_points": int(n),
            "fingerprint": fingerprint, "daily_mwh": daily_mwh}


def _error(exc: BaseException) -> str:
    return f"error: {type(exc).__name__}"


def _is_no_data(exc: BaseException) -> bool:
    """entsoe-py and jao-py both raise their own `NoMatchingDataError` when nothing is published yet."""
    return type(exc).__name__ == "NoMatchingDataError"


def next_delivery_day(now: pd.Timestamp) -> pd.Timestamp:
    """Delivery day D+1 at local midnight (Brussels) for a check made at `now`."""
    return (now.tz_convert(TZ).normalize() + pd.DateOffset(days=1)).normalize()


# --------------------------------------------------------------------------- checks
def check_entsoe(now: pd.Timestamp, zones: Iterable[str], client: Any = None, clock: Clock | None = None) -> list[Row]:
    """ENTSO-E series for D+1. A missing API key / missing package gives error rows, not an exception.

    With `clock` (here and in the other checks) a row is stamped when its answer arrives, not at `now`:
    data that came in at 11:01 must never look like a 10:59 observation.
    """
    d1 = next_delivery_day(now)
    start, end = d1, d1 + pd.DateOffset(days=1)  # calendar day: 23/25 h on DST days
    zones = list(zones)
    if client is None:
        try:
            from entsoe import EntsoePandasClient

            from energy_forecast.config import entsoe_api_key

            client = EntsoePandasClient(api_key=entsoe_api_key())
        except Exception as exc:
            log.warning("ENTSO-E client unavailable: %s", type(exc).__name__)
            return [_row(now, d1, z, s, _error(exc)) for z in zones for s in ENTSOE_SERIES]
    rows = []
    for z in zones:
        for name, method in ENTSOE_SERIES.items():
            status, n = "available", 0
            try:
                n = len(getattr(client, method)(z, start=start, end=end))
                if n == 0:
                    status = "empty"
            except Exception as exc:  # network/API errors are logged, not fatal
                status = "not_published" if _is_no_data(exc) else _error(exc)
                n = 0
            rows.append(_row(clock() if clock else now, d1, z, name, status, n))
    return rows


def fetch_elia_day(base_url: str, dataset: str, field: str, day: pd.Timestamp,
                   get: Callable[..., Any] = requests.get, where: str | None = None) -> dict[str, float]:
    """Non-null 15-min values {datetime: MW} of `field` for local `day` in an Elia dataset.

    Summed by datetime so several region / grid rows per timestamp give one national value.
    """
    day = pd.Timestamp(day)
    if day.tzinfo is None:
        day = day.tz_localize(TZ)
    a = day.normalize().tz_convert("UTC")
    b = (day.normalize() + pd.DateOffset(days=1)).tz_convert("UTC")  # calendar day: 23/25 h on DST days
    cond = (f"datetime >= '{a:%Y-%m-%dT%H:%M:%S}Z' and datetime < '{b:%Y-%m-%dT%H:%M:%S}Z'"
            f" and {field} is not null")
    if where:
        cond += f" and {where}"
    r = get(f"{base_url}/{dataset}/exports/json", headers=UA, timeout=60,
            params={"select": f"datetime, sum({field}) as v", "where": cond,
                    "group_by": "datetime", "timezone": "UTC"})
    r.raise_for_status()
    return {str(rec["datetime"]): float(rec["v"]) for rec in (r.json() or []) if rec.get("v") is not None}


def fingerprint(values: dict[str, float]) -> str:
    """Short hash of a day's values, independent of row order. 0.1 MW rounding hides float noise."""
    text = ";".join(f"{t}={v:.1f}" for t, v in sorted(values.items()))
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def check_elia(now: pd.Timestamp, base_url: str = ELIA_DEFAULT_BASE_URL,
               get: Callable[..., Any] = requests.get, clock: Clock | None = None) -> list[Row]:
    """Elia wind/solar forecast runs for delivery day D+1 (Brussels), with the version of the values."""
    d1 = next_delivery_day(now)
    rows = []
    for name, ds, field, where in ELIA_SERIES:
        try:
            v = fetch_elia_day(base_url, ds, field, d1, get=get, where=where)
            t = clock() if clock else now
            if v:
                rows.append(_row(t, d1, "BE", name, "available", len(v), fingerprint(v),
                                 round(sum(v.values()) / 4, 1)))
            else:
                rows.append(_row(t, d1, "BE", name, "not_published"))
        except Exception as exc:
            rows.append(_row(now, d1, "BE", name, _error(exc)))
    return rows


def the_rows(now: pd.Timestamp, prices: pd.Series) -> list[Row]:
    """Rows for gas days today-1 and today from a parsed THE price series (index = gas day)."""
    today = now.tz_convert(TZ).tz_localize(None).normalize()
    rows = []
    for g in (today - pd.Timedelta(days=1), today):
        has = g in prices.index and pd.notna(prices.loc[g])
        rows.append(_row(now, g, THE_ZONE, THE_SERIES, "available" if has else "not_published", int(has)))
    return rows


def check_the(now: pd.Timestamp, get: Callable[..., Any] = requests.get, clock: Clock | None = None) -> list[Row]:
    """THE daily VTP average price for gas days today-1 and today (delivery_day = gas day)."""
    today = now.tz_convert(TZ).tz_localize(None).normalize()
    try:
        r = get(THE_URL, headers=UA, timeout=60,
                params={"startDate": f"{today - pd.Timedelta(days=THE_LOOKBACK_DAYS):%Y-%m-%d}",
                        "endDate": f"{today:%Y-%m-%d}"})
        r.raise_for_status()
        prices = parse_the_xml(r.content)
    except Exception as exc:
        return [_row(now, g, THE_ZONE, THE_SERIES, _error(exc)) for g in (today - pd.Timedelta(days=1), today)]
    return [r | {"checked_at_local": f"{clock():%Y-%m-%d %H:%M}"} if clock else r for r in the_rows(now, prices)]


def check_jao(now: pd.Timestamp, client: Any = None, zone: str = JAO_ZONE,
              clock: Clock | None = None) -> list[Row]:
    """JAO Core final flow-based domain (min/max net position) for D+1."""
    d1 = next_delivery_day(now)
    try:
        if client is None:
            from jao import JaoPublicationToolPandasClient

            client = JaoPublicationToolPandasClient()
        x = client.query_minmax_np(pd.Timestamp(d1.date(), tz=TZ))
    except Exception as exc:
        return [_row(clock() if clock else now, d1, zone, JAO_SERIES, "not_published" if _is_no_data(exc) else _error(exc))]
    col = f"min{zone}"
    n = 0 if x is None or len(x) == 0 or col not in x else int(pd.to_numeric(x[col], errors="coerce").notna().sum())
    return [_row(clock() if clock else now, d1, zone, JAO_SERIES, "available" if n > 0 else "not_published", n)]


def _fallback_series(source: str, zones: list[str], now: pd.Timestamp) -> list[tuple[Any, str, str]]:
    """(delivery_day, zone, series) of a source, used to log error rows if the source itself crashes."""
    d1 = next_delivery_day(now)
    if source == "entsoe":
        return [(d1, z, s) for z in zones for s in ENTSOE_SERIES]
    if source == "elia":
        return [(d1, "BE", s) for s, *_ in ELIA_SERIES]
    if source == "the":
        today = now.tz_convert(TZ).tz_localize(None).normalize()
        return [(today - pd.Timedelta(days=1), THE_ZONE, THE_SERIES), (today, THE_ZONE, THE_SERIES)]
    return [(d1, JAO_ZONE, JAO_SERIES)]


def run_checks(sources: Iterable[str] = SOURCES, zones: Iterable[str] = DEFAULT_ZONES,
               now: pd.Timestamp | None = None, elia_base_url: str = ELIA_DEFAULT_BASE_URL,
               checkers: dict[str, Callable[[pd.Timestamp, list[str]], list[Row]]] | None = None) -> list[Row]:
    """Run every requested source; a source that raises gets error rows and the others still run.

    Without `now`, every row carries the time at which its answer arrived.
    """
    fixed = None if now is None else now.tz_convert(TZ)
    clock: Clock | None = None if fixed is not None else lambda: pd.Timestamp.now(tz=TZ)
    zones = list(zones)
    default: dict[str, Callable[[pd.Timestamp, list[str]], list[Row]]] = {
        "entsoe": lambda t, zs: check_entsoe(t, zs, clock=clock),
        "elia": lambda t, zs: check_elia(t, base_url=elia_base_url, clock=clock),
        "the": lambda t, zs: check_the(t, clock=clock),
        "jao": lambda t, zs: check_jao(t, clock=clock),
    }
    checkers = {**default, **(checkers or {})}
    rows: list[Row] = []
    for src in sources:
        now = fixed if fixed is not None else pd.Timestamp.now(tz=TZ)
        try:
            rows += checkers[src](now, zones)
        except Exception as exc:
            log.warning("Source %s failed: %r", src, exc)
            rows += [_row(now, d, z, s, _error(exc)) for d, z, s in _fallback_series(src, zones, now)]
    return rows


def append_rows(rows: list[Row], path: Path) -> None:
    """Append rows to the CSV log. A log with an older header is first given the missing columns (blank)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    old: list[Row] | None = None
    if path.exists() and path.stat().st_size > 0:
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames == COLUMNS:
                old = []
            else:
                old = list(reader)
                extra = set(reader.fieldnames or []) - set(COLUMNS)
                if extra:
                    raise ValueError(f"unknown columns in {path}: {sorted(extra)}")
    if old == []:
        with open(path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=COLUMNS).writerows(rows)
        return
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, restval="")
        w.writeheader()
        w.writerows((old or []) + rows)
    tmp.replace(path)


# --------------------------------------------------------------------------- when to check
def plan_checks(now: pd.Timestamp, targets: Iterable[str], wait_from: str,
                last_check: pd.Timestamp | None, min_gap_min: int) -> list[pd.Timestamp]:
    """Times at which a run started at `now` must check (Brussels). Empty = nothing to do.

    GitHub starts scheduled runs 2 to 20 hours late, so the workflow starts one every hour and lets
    this function sort them out: a run that starts between `wait_from` and the last target waits for
    the remaining `targets`; any other run checks once, unless the log was updated less than
    `min_gap_min` minutes ago.
    """
    now = now.tz_convert(TZ)
    # wall-clock times, so that DST days are right
    at = [pd.Timestamp(f"{now:%Y-%m-%d} {_hhmm(parse_cutoff(t))}", tz=TZ) for t in sorted(targets)]
    start = pd.Timestamp(f"{now:%Y-%m-%d} {_hhmm(parse_cutoff(wait_from))}", tz=TZ)
    todo = [t for t in at if t >= now]
    if now >= start and todo:
        return todo if len(todo) == len(at) else [now, *todo]  # late start: do not lose the present moment
    if last_check is not None and now - last_check < pd.Timedelta(minutes=min_gap_min):
        return []
    return [now]


def last_check_time(path: Path) -> pd.Timestamp | None:
    """Time of the latest check in the log, None if there is no log."""
    if not path.exists() or path.stat().st_size == 0:
        return None
    t = pd.to_datetime(pd.read_csv(path, dtype=str)["checked_at_local"], errors="coerce").max()
    return None if pd.isna(t) else t.tz_localize(TZ, ambiguous=True, nonexistent="shift_forward")


def wait_until(t: pd.Timestamp, sleep: Callable[[float], None] = time.sleep,
               clock: Callable[[], pd.Timestamp] = lambda: pd.Timestamp.now(tz=TZ)) -> None:
    while (left := (t - clock()).total_seconds()) > 0:
        sleep(min(left, 300))


# --------------------------------------------------------------------------- summary
def _hhmm(minutes: float) -> str:
    if pd.isna(minutes):
        return ""
    m = int(minutes)
    return f"{m // 60:02d}:{m % 60:02d}"


def parse_cutoff(cutoff: int | str) -> int:
    """Cut-off as minutes after local midnight: an int hour (11) or an "HH:MM" string ("11:11")."""
    if isinstance(cutoff, str) and ":" in cutoff:
        h, m = (int(x) for x in cutoff.split(":", 1))
    else:
        h, m = int(cutoff), 0
    if not (0 <= h < 24 and 0 <= m < 60):
        raise ValueError(f"invalid cut-off {cutoff!r}")
    return h * 60 + m


def _final_versions(g: pd.DataFrame, cutoff_min: int) -> pd.DataFrame:
    """Per delivery day of a versioned series: was the final version already there before the cut-off?

    `g`: relevant checks of one series. Returns one row per usable day (a check in the pre-cut-off
    window AND a later reference check): ok, and first_seen = first check that showed the final version.
    """
    rows = []
    for day, x in g.sort_values("checked").groupby("delivery"):
        pre = x[x["window"]]
        ref = x[(x["tod"] >= cutoff_min + REFERENCE_DELAY_MIN) & (x["fingerprint"] != "")]
        if pre.empty or ref.empty or (pre["avail"] & (pre["fingerprint"] == "")).any():
            continue
        final = ref["fingerprint"].iloc[-1]
        rows.append({"delivery": day, "ok": pre["fingerprint"].iloc[-1] == final,
                     "first_seen": x.loc[x["fingerprint"] == final, "tod"].min()})
    return pd.DataFrame(rows, columns=["delivery", "ok", "first_seen"])


def summarise(log_df: pd.DataFrame, cutoff: int | str, min_days: int = MIN_DAYS) -> pd.DataFrame:
    """Per (zone, series): when is the series published relative to the issue-time cut-off?

    Relevant observations: for delivery day D, the checks made on D-1 (checked date - delivery_day
    = 1 day). THE gas prices are about past gas days: for gas day G the relevant checks are the ones
    made on G+1 (delivery_day = checked date - 1, see `LEAD_DAYS`), i.e. "is yesterday's gas price
    known at today's cut-off?". Error rows are ignored (they say nothing about publication);
    status "empty" counts as not published.

    A day is valid only if it has a check in the last `PRE_WINDOW_MIN` minutes before the cut-off.
    The Elia series are overwritten in place, so for them a day also needs a reference check at least
    `REFERENCE_DELAY_MIN` minutes after the cut-off, and it counts as "before" only if the values seen
    before the cut-off are identical (same fingerprint) to the last ones seen that day.

    Columns:
        earliest_available      earliest time of day of an "available" relevant check (any version)
        latest_not_published    latest time of day of a "not published" relevant check
        final_version_by        Elia only: latest time of day, over the valid days, of the first check
                                that showed the final version (precision = spacing of the checks)
        n_days                  delivery days with at least one relevant non-error check
        n_days_pre_cutoff       of which valid days (see above)
        n_days_before_cutoff    of which days on which the (final) data was there before the cut-off
        verdict                 see below

    Verdict (cut-off = `cutoff`, an hour or "HH:MM" local; "before" means strictly earlier). The issue
    time is 11:00 (D-29) but the live job runs at 11:11, so read the log at both cut-offs: the Elia
    "day-ahead 11AM" run is issued AT 11:00 and is expected to fail the strict 11:00 reading.
        only errors         every check failed: the check itself is broken
        insufficient data   fewer than `min_days` valid days
        after cut-off       never there before the cut-off, or (except Elia, compared by version) ever not
                            published at a check at/after it
        before cut-off      there before the cut-off on EVERY valid day
        mixed               otherwise: before the cut-off on some days only -> not safe
    Only "before cut-off" allows using the series as a same-time feature (D-16).
    """
    out_cols = ["zone", "series", "earliest_available", "latest_not_published", "final_version_by", "n_days",
                "n_days_pre_cutoff", "n_days_before_cutoff", "verdict"]
    if log_df.empty:
        return pd.DataFrame(columns=out_cols)
    cut = parse_cutoff(cutoff)
    d = log_df.copy()
    d["checked"] = pd.to_datetime(d["checked_at_local"], errors="coerce")
    d["tod"] = d["checked"].dt.hour * 60 + d["checked"].dt.minute
    d["delivery"] = pd.to_datetime(d["delivery_day"], errors="coerce")
    d["status"] = d["status"].astype(str).str.strip()
    d["fingerprint"] = d["fingerprint"].fillna("").astype(str) if "fingerprint" in d else ""
    lead = d["series"].map(LEAD_DAYS).fillna(DEFAULT_LEAD_DAYS)
    d = d[(d["delivery"] - d["checked"].dt.normalize()).dt.days == lead]
    failed = d["status"].str.startswith("error")
    broken = d[failed].groupby(["zone", "series"]).size().index
    d = d[d["status"].isin(["available", "not_published", "empty"])].copy()
    d["avail"] = d["status"] == "available"
    d["pre"] = d["tod"] < cut
    d["window"] = d["pre"] & (d["tod"] >= cut - PRE_WINDOW_MIN)

    rows = []
    for (zone, series), g in d.groupby(["zone", "series"], sort=True):
        final_by = float("nan")
        if series.startswith(VERSIONED_PREFIX):
            v = _final_versions(g, cut)
            n_valid, n_ok, final_by = len(v), int(v["ok"].sum()), v["first_seen"].max()
            late_missing = False  # the version comparison covers it; an odd empty answer must not decide
        else:
            last = g[g["window"]].sort_values("checked").groupby("delivery")["avail"].last()
            n_valid, n_ok = len(last), int(last.sum())
            late_missing = bool((~g["avail"] & ~g["pre"]).any())
        if n_valid < min_days:
            verdict = "insufficient data"
        elif late_missing or n_ok == 0:
            verdict = "after cut-off"
        elif n_ok == n_valid:
            verdict = "before cut-off"
        else:
            verdict = "mixed"
        rows.append({"zone": zone, "series": series,
                     "earliest_available": _hhmm(g.loc[g["avail"], "tod"].min()),
                     "latest_not_published": _hhmm(g.loc[~g["avail"], "tod"].max()),
                     "final_version_by": _hhmm(final_by), "n_days": g["delivery"].nunique(),
                     "n_days_pre_cutoff": n_valid, "n_days_before_cutoff": n_ok, "verdict": verdict})
    seen = {(r["zone"], r["series"]) for r in rows}
    rows += [{"zone": z, "series": s, "earliest_available": "", "latest_not_published": "", "final_version_by": "",
              "n_days": 0, "n_days_pre_cutoff": 0, "n_days_before_cutoff": 0, "verdict": "only errors"}
             for z, s in broken if (z, s) not in seen]
    return pd.DataFrame(rows, columns=out_cols).sort_values(["zone", "series"], ignore_index=True)


def summary_markdown(summary: pd.DataFrame, cutoff: int | str, min_days: int = MIN_DAYS) -> str:
    """Markdown table of `summarise()` output (no `tabulate` dependency)."""
    lines = [f"# Publication-time summary (D-16) — cut-off {_hhmm(parse_cutoff(cutoff))} Brussels",
             "", (f"Generated {pd.Timestamp.now(tz=TZ):%Y-%m-%d %H:%M} Brussels. Minimum {min_days} delivery days "
                  f"with a check in the {PRE_WINDOW_MIN} min before the cut-off for a verdict. See `energy_forecast.pubtimes.summarise` for the rules."),
             ""]
    cols = list(summary.columns)
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("|" + "|".join("---" for _ in cols) + "|")
    for _, r in summary.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines) + "\n"
