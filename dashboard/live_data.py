"""Data behind the dashboard: read the published results and shape them. No model, no score computed twice.

Sources, all public, written by GitHub Actions and never changed here:
  release `live-accuracy`  live_hours.csv, live_days.csv, live_accuracy.md  (energy_forecast.live_accuracy)
  release `forecasts`      forecast_<D>.json, for a day the scoring job has not picked up yet
  reports/leaderboard.csv  backtest error, for comparison
"""

from __future__ import annotations

import io
import re
from collections.abc import Iterable
from datetime import date

import pandas as pd
import requests

RELEASES = "https://github.com/henrideq007/Energy_prediction/releases/download"
TZ = "Europe/Brussels"
TARGETS = {"price_da": "Price", "gen_total": "Total production", "gen_solar": "Solar", "gen_wind": "Wind"}
ISSUE_HOUR = 11   # forecast.issue_hour_local in config.yaml
BASELINES = ["MAE_naive_day", "MAE_naive_week", "MAE_tso_forecast"]
VALUES = ["forecast", "p10", "p90", "actual"]


# --------------------------------------------------------------------------- download
def fetch(path: str) -> str | None:
    """Text of a release file, or None when it does not exist (yet). Any other failure is raised."""
    r = requests.get(f"{RELEASES}/{path}", timeout=20)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    r.encoding = "utf-8"
    return r.text


def parse_hours(text: str | None) -> pd.DataFrame:
    if not text:
        return pd.DataFrame({"hour_utc": pd.to_datetime([], utc=True), "target": [], "delivery_day": [],
                             **{c: pd.Series(dtype=float) for c in VALUES}})
    df = pd.read_csv(io.StringIO(text))
    return df.assign(hour_utc=pd.to_datetime(df["hour_utc"], utc=True), **{c: df[c].astype(float) for c in VALUES})


def parse_days(text: str | None) -> pd.DataFrame:
    return pd.read_csv(io.StringIO(text)) if text else pd.DataFrame(columns=["delivery_day", "target", "MAE", "n_hours"])


def forecast_hours(payload: dict) -> pd.DataFrame:
    """Rows of one forecast file, in the shape of live_hours.csv (no real value yet)."""
    rows = pd.DataFrame(payload["hours"])
    hour = pd.to_datetime(rows["delivery_hour_local"], utc=True)
    parts = [pd.DataFrame({"hour_utc": hour, "target": t, "delivery_day": payload["delivery_day"],
                           "forecast": rows[f"{t}_pred"], "p10": rows.get(f"{t}_p10"), "p90": rows.get(f"{t}_p90"),
                           "actual": float("nan")}) for t in TARGETS if f"{t}_pred" in rows]
    out = pd.concat(parts, ignore_index=True)
    return out.assign(**{c: out[c].astype(float) for c in VALUES})


def days_to_look_up(hours: pd.DataFrame, today: date) -> list[str]:
    """Days up to tomorrow that the scoring job, which runs a few times a day, has not read yet (two weeks back at most)."""
    known = set(hours["delivery_day"])
    first = max(pd.Timestamp(max(known)) if known else pd.Timestamp(today), pd.Timestamp(today) - pd.Timedelta(days=13))
    return [str(d.date()) for d in pd.date_range(min(first, pd.Timestamp(today)), pd.Timestamp(today) + pd.Timedelta(days=1))
            if str(d.date()) not in known]


def add_forecasts(hours: pd.DataFrame, payloads: Iterable[dict]) -> pd.DataFrame:
    new = [forecast_hours(p) for p in payloads]
    return pd.concat([f for f in [hours, *new] if not f.empty], ignore_index=True) if new else hours


def check_complete(hours: str | None, days: str | None, summary: str | None) -> None:
    """The job replaces its three files one by one: a missing one means "try again", not "never scored"."""
    if len({f is None for f in (hours, days, summary)}) > 1:
        raise RuntimeError("the published record is being updated")


# --------------------------------------------------------------------------- one delivery day
def forecast_notes(payload: dict | None, target: str) -> list[str]:
    """What a reader must know about how this forecast was made."""
    if not payload:
        return []
    notes, eve = [], pd.Timestamp(payload["delivery_day"]) - pd.Timedelta(days=1)
    issued = pd.Timestamp(payload["generated_utc"]).tz_convert(TZ)
    if not (issued.date() == eve.date() and issued.hour == ISSUE_HOUR):
        notes.append(f"Issued on {issued:%d %b at %H:%M}, outside the 11:00 to 12:00 window: this day is not scored.")
    if payload.get("fallback"):
        notes.append("Gas or carbon prices were missing that morning: made with the fallback models, which do without them.")
    if target == "price_da" and payload.get("estimated_inputs"):
        notes.append("Some forecasts of neighbouring countries were missing: the price model used those of an earlier week.")
    if target == "price_da" and not payload.get("range_calibrated"):
        notes.append("The P10 to P90 range of this day was not calibrated: it is too narrow.")
    return notes


def day_view(hours: pd.DataFrame, day: str, target: str) -> pd.DataFrame:
    """The hours of one day and target in time order, with Brussels wall-clock time and forecast error."""
    g = hours[(hours["delivery_day"] == day) & (hours["target"] == target)].sort_values("hour_utc")
    local = g["hour_utc"].dt.tz_convert(TZ)
    hour = local.dt.strftime("%H:%M")
    hour = hour.where(~hour.duplicated(), hour + " (2)")   # the 25-hour day has 02:00 twice
    # `clock` is Brussels time labelled as UTC: the chart then reads the same in every reader's time zone
    return g.assign(clock=local.dt.tz_localize(None).dt.tz_localize("UTC"), hour=hour,
                    error=g["forecast"] - g["actual"]).reset_index(drop=True)


def cheapest_window(view: pd.DataFrame, length: int = 3) -> tuple[str, float] | None:
    """(label, mean forecast) of the cheapest `length` hours in a row."""
    mean = view["forecast"].rolling(length).mean()
    if mean.isna().all():
        return None
    last = int(mean.idxmin())
    # the end is the label of the next hour, so that 02:00 (2) stays distinct on the 25-hour day
    end = view["hour"].iloc[last + 1] if last + 1 < len(view) else "00:00"
    return f"{view['hour'].iloc[last - length + 1]}–{end}".replace(":00", "") + " h", float(mean.iloc[last])


def day_score(days: pd.DataFrame, day: str, target: str) -> pd.Series | None:
    """The published score of the day, or None while the day is not scored."""
    g = days[(days["delivery_day"] == day) & (days["target"] == target)]
    return None if g.empty else g.iloc[0]


# --------------------------------------------------------------------------- since the start
def overall(days: pd.DataFrame, target: str) -> dict[str, float]:
    """Average of the daily scores, weighted by the scored hours of each day.

    A baseline can be missing on some days: `<baseline>_days` counts those it has, and `<baseline>_model` is the error
    of the model on these same days, the only fair comparison.
    """
    g = days[days["target"] == target]

    def mean(c: str, s: pd.DataFrame) -> float:
        s = s.dropna(subset=[c]) if c in s else s.iloc[:0]
        return float((s[c] * s["n_hours"]).sum() / s["n_hours"].sum()) if len(s) else float("nan")

    out: dict[str, float] = {"n_days": len(g), **{c: mean(c, g) for c in ("MAE", "Bias", "InRange", *BASELINES)}}
    for c in BASELINES:
        shared = g[g[c].notna()] if c in g else g.iloc[:0]
        out[f"{c}_days"], out[f"{c}_model"] = len(shared), mean("MAE", shared)
    return out


def number(x: float, digits: int, unit: str = "", sign: str = "") -> str:
    return "–" if pd.isna(x) else f"{x:{sign},.{digits}f} {unit}".rstrip()


def backtest_mae(leaderboard: pd.DataFrame, target: str) -> float:
    """Backtest error of the best model that can run at the issue time (rule of energy_forecast.train.pick_best)."""
    g = leaderboard[(leaderboard["target"] == target) & ~leaderboard["model"].isin(["tso_forecast", "elia_11am"])]
    return float(g["MAE"].min())


def updated_at(summary: str | None) -> str | None:
    m = re.search(r"Updated (\d{4}-\d{2}-\d{2} \d{2}:\d{2})", summary or "")
    return m.group(1) if m else None
