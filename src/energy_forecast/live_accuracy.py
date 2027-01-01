"""Live track record: each issued forecast against what really happened (Phase 5, 30-day live trial).

    forecasts/forecast_<D>.json  (written by `predict` before the auction, never changed here)
      + ENTSO-E prices and production
      -> forecasts/live/live_hours.csv   one row per delivery hour and target
         forecasts/live/live_days.csv    one row per delivery day and target
         forecasts/live/live_accuracy.md summary against the naive baselines and the backtest

Rules that keep the record honest:
  - only forecasts issued inside the live window (D-1 11:00-12:00, D-29) count; the others are listed;
  - a day without a forecast is reported as missed, it does not silently disappear from the average;
  - a day is scored once every hour is published, never on part of it, so that a half-published day cannot
    look better or worse than it was (after `SETTLE_DAYS`, up to 4 hours may be missing for good);
  - ENTSO-E revises production, so values are downloaded again until `SETTLE_DAYS` after delivery.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from energy_forecast.config import Config
from energy_forecast.metrics import direction_accuracy, peak_hour_hit
from energy_forecast.models.registry import TSO_COLUMN
from energy_forecast.predict import issue_window
from energy_forecast.train import pick_best

log = logging.getLogger(__name__)

TRIAL_DAYS = 30      # Phase 5 exit criterion
SETTLE_DAYS = 7      # ENTSO-E production is still revised in the days after delivery
GIVE_UP_DAYS = 30    # stop asking for a value that was never published
MIN_HOURS = 20       # same threshold as metrics.peak_hour_hit
FORECAST_FILE = re.compile(r"forecast_(\d{4}-\d{2}-\d{2})\.json")   # not the *_off_schedule test runs
KEYS = ["hour_utc", "target"]
OBSERVED = ["actual", "naive_day", "naive_week", "tso_forecast", "actual_asof"]
PARTS = ["own", "elia"]   # the two halves of the averaged wind and solar forecasts (D-38), when the file has them
HOURS_CSV, DAYS_CSV, REPORT_MD = "live_hours.csv", "live_days.csv", "live_accuracy.md"
Fetch = Callable[[Config, pd.Timestamp, pd.Timestamp], pd.DataFrame]


# --------------------------------------------------------------------------- issued forecasts
def load_forecasts(cfg: Config, folder: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(hours, issues): the hourly forecasts of every file, and one row per file with its issue time."""
    hours, issues = [], []
    for f in sorted(folder.glob("forecast_*.json")):
        name = FORECAST_FILE.fullmatch(f.name)
        if not name:
            continue
        payload = json.loads(f.read_text(encoding="utf-8"))
        day = name.group(1)
        issued = pd.Timestamp(payload["generated_utc"])
        start, end = issue_window(cfg, date.fromisoformat(day))
        issues.append({"delivery_day": day, "issued": issued.tz_convert(cfg.tz), "on_time": start <= issued < end,
                       "fallback": bool(payload.get("fallback")), "gaps": bool(payload.get("estimated_inputs"))})
        rows = pd.DataFrame(payload["hours"])
        hour = pd.to_datetime(rows["delivery_hour_local"], utc=True)
        for t in cfg.all_targets:
            if f"{t}_pred" in rows:
                hours.append(pd.DataFrame({
                    "delivery_day": day, "hour_utc": hour, "target": t, "forecast": rows[f"{t}_pred"],
                    "p10": rows.get(f"{t}_p10", np.nan), "p90": rows.get(f"{t}_p90", np.nan),
                    **{c: pd.to_numeric(rows[f"{t}_{c}"]) if f"{t}_{c}" in rows else np.nan for c in PARTS}}))
    if not issues:
        return pd.DataFrame(), pd.DataFrame()
    return pd.concat(hours, ignore_index=True), pd.DataFrame(issues)


def missed_days(cfg: Config, issues: pd.DataFrame, now: pd.Timestamp) -> list[str]:
    """Delivery days since the first on-time forecast that have none, once their auction has closed."""
    on_time = set(issues.loc[issues["on_time"], "delivery_day"])
    if not on_time:
        return []
    days = pd.date_range(min(on_time), now.tz_convert(cfg.tz).tz_localize(None).normalize() + pd.Timedelta(days=1))
    return [str(d.date()) for d in days if str(d.date()) not in on_time and now >= issue_window(cfg, d.date())[1]]


# --------------------------------------------------------------------------- what really happened
def _today(cfg: Config, now: pd.Timestamp) -> pd.Timestamp:
    return now.tz_convert(cfg.tz).tz_localize(None).normalize()


def days_to_fetch(cfg: Config, hours: pd.DataFrame, old: pd.DataFrame, now: pd.Timestamp) -> list[str]:
    """Delivery days whose real values are unknown, incomplete or may still be revised."""
    today, out = _today(cfg, now), []
    for day, g in hours.groupby("delivery_day"):
        d = pd.Timestamp(day)
        seen = old[old["delivery_day"] == day] if not old.empty else old
        if not seen.empty:
            asof = pd.to_datetime(seen["actual_asof"])
            settled = len(seen) >= len(g) and seen["actual"].notna().all() and (asof > d + pd.Timedelta(days=SETTLE_DAYS)).all()
            # a target with no value at all is a failed download, not a value ENTSO-E never published
            some = seen.groupby("target")["actual"].any().reindex(g["target"].unique(), fill_value=False).all()
            if settled or (some and today > d + pd.Timedelta(days=GIVE_UP_DAYS)):
                continue
        out.append(day)
    return out


def observe(cfg: Config, hours: pd.DataFrame, data: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """Add the real value and the baselines of the backtest to each forecast hour.

    Production counts only once its delivery day is over: the running hour is published in quarters.
    """
    price, today = cfg["targets"]["price"], _today(cfg, now)
    parts = []
    for target, g in hours.groupby("target", sort=False):
        g, t = g.copy(), pd.DatetimeIndex(g["hour_utc"])
        real = data[target] if target in data else pd.Series(np.nan, index=data.index)
        if target != price:
            real = real[real.index < today.tz_localize(cfg.tz)]

        def at(lag_h: int, s: pd.Series = real, t: pd.DatetimeIndex = t) -> np.ndarray:
            return s.reindex(t - pd.Timedelta(hours=lag_h)).to_numpy(float)

        g["actual"] = at(0)
        lag = cfg["forecast"]["min_lag_prices_h" if target == price else "min_lag_actuals_h"]
        g["naive_day"], g["naive_week"] = at(lag), at(168)
        fc = TSO_COLUMN.get(target)
        g["tso_forecast"] = data[fc].reindex(t).to_numpy(float) if fc in data else np.nan
        g["actual_asof"] = np.where(g["actual"].notna(), str(today.date()), None)
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def update_hours(cfg: Config, hours: pd.DataFrame, old: pd.DataFrame, now: pd.Timestamp, fetch: Fetch) -> pd.DataFrame:
    """All forecast hours with the newest known real values; a failed download never erases an earlier value."""
    out = hours.set_index(KEYS)
    seen = old.set_index(KEYS)[OBSERVED] if not old.empty else pd.DataFrame(columns=OBSERVED)
    days = days_to_fetch(cfg, hours, old, now)
    if days:
        start = (pd.Timestamp(min(days)) - pd.Timedelta(days=8)).tz_localize(cfg.tz).tz_convert("UTC")
        end = (pd.Timestamp(max(days)) + pd.Timedelta(days=1)).tz_localize(cfg.tz).tz_convert("UTC")
        log.info("Downloading real values %s -> %s for %d delivery day(s)", start, end, len(days))
        new = observe(cfg, hours[hours["delivery_day"].isin(days)], fetch(cfg, start, end), now).set_index(KEYS)[OBSERVED]
        seen = new if seen.empty else new.combine_first(seen)
    seen = seen.reindex(out.index)
    num = [c for c in OBSERVED if c != "actual_asof"]
    seen[num] = seen[num].astype(float)
    return out.join(seen).reset_index().sort_values(["delivery_day", "target", "hour_utc"], ignore_index=True)


# --------------------------------------------------------------------------- scores
def scored_hours(cfg: Config, hours: pd.DataFrame, issues: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """Hours that count: forecast issued on time, and the whole day published (see module docstring)."""
    known = hours.assign(ok=hours["actual"].notna()).groupby(["delivery_day", "target"])["ok"]
    n, share = known.transform("sum"), known.transform("mean")
    settled = pd.to_datetime(hours["delivery_day"]) + pd.Timedelta(days=SETTLE_DAYS) < _today(cfg, now)
    on_time = hours["delivery_day"].isin(issues.loc[issues["on_time"], "delivery_day"])
    return hours[on_time & hours["actual"].notna() & ((share == 1) | (settled & (n >= MIN_HOURS)))]


def _mae(g: pd.DataFrame, col: str) -> float:
    return float((g[col] - g["actual"]).abs().mean())


def score(g: pd.DataFrame, tz: str) -> dict:
    """Metrics of one target over some scored hours. rMAE uses only the hours where the weekly naive exists."""
    s = g.set_index("hour_utc").sort_index()
    grid = pd.date_range(s.index.min(), s.index.max(), freq="1h")   # a missing day must not create a fake move
    both, rng = s.dropna(subset=["naive_week"]), s.dropna(subset=["p10", "p90"])
    naive = _mae(both, "naive_week") if len(both) else np.nan
    return {"n_days": s["delivery_day"].nunique(), "n_hours": len(s), "MAE": _mae(s, "forecast"),
            "Bias": float((s["forecast"] - s["actual"]).mean()), "MeanActual": float(s["actual"].mean()),
            "MAE_naive_day": _mae(s, "naive_day"), "MAE_naive_week": naive, "MAE_tso_forecast": _mae(s, "tso_forecast"),
            **{f"MAE_{c}": _mae(s, c) for c in PARTS},
            "rMAE": _mae(both, "forecast") / naive if naive else np.nan,
            "DirAcc": direction_accuracy(s["actual"].reindex(grid), s["forecast"].reindex(grid)),
            "PeakHit": peak_hour_hit(s["actual"], s["forecast"], tz),
            "InRange": float(rng["actual"].between(rng["p10"], rng["p90"]).mean()) if len(rng) else np.nan}


def daily_scores(cfg: Config, scored: pd.DataFrame, issues: pd.DataFrame) -> pd.DataFrame:
    rows = [{"delivery_day": day, "target": t, **score(g, cfg.tz)} for (day, t), g in scored.groupby(["delivery_day", "target"])]
    if not rows:
        return pd.DataFrame(columns=["delivery_day", "target", "MAE"])
    return pd.DataFrame(rows).drop(columns="n_days").merge(issues[["delivery_day", "fallback"]], on="delivery_day")


def backtest_reference(cfg: Config, target: str) -> dict | None:
    """Backtest error of the model `train` picks for `target`: whole year, best and worst month."""
    reports = cfg.path("reports_dir")
    if not all((reports / f).exists() for f in ("leaderboard.csv", "backtest_fold_metrics.csv")):
        return None
    model = pick_best(cfg, target)
    board, folds = pd.read_csv(reports / "leaderboard.csv"), pd.read_csv(reports / "backtest_fold_metrics.csv")
    b = board[(board["target"] == target) & (board["model"] == model)]
    f = folds[(folds["target"] == target) & (folds["model"] == model)]
    if b.empty or f.empty:
        return None
    return {"model": model, "MAE": float(b["MAE"].iloc[0]), "rMAE": float(b["rMAE"].iloc[0]),
            "low": float(f["MAE"].min()), "high": float(f["MAE"].max())}


# --------------------------------------------------------------------------- report
def _num(x: float, digits: int) -> str:
    return "–" if pd.isna(x) else f"{x:,.{digits}f}"


def report(cfg: Config, scored: pd.DataFrame, days: pd.DataFrame, issues: pd.DataFrame, now: pd.Timestamp) -> str:
    """Markdown summary, also used as the text of the GitHub release."""
    on_time, missed = issues[issues["on_time"]], missed_days(cfg, issues, now)
    price = cfg["targets"]["price"]
    lines = ["# Live forecast accuracy", "",
             f"Updated {now.tz_convert(cfg.tz):%Y-%m-%d %H:%M} (Brussels). Forecasts issued on D-1 between 11:00 and 12:00, "
             "compared with the values published by ENTSO-E.", "",
             f"- **{len(on_time)} forecast(s) issued on time**, for a trial of {TRIAL_DAYS} days"
             + (f", first delivery day {on_time['delivery_day'].min()}." if len(on_time) else "."),
             "- Days without a forecast: " + (f"{len(missed)} ({', '.join(missed[-10:])})." if missed else "none.")]
    late = issues.loc[~issues["on_time"], "delivery_day"]
    if len(late):
        lines.append(f"- Issued outside the window, not counted: {', '.join(late)}.")
    spare = on_time.loc[on_time["fallback"], "delivery_day"]
    if len(spare):
        lines.append(f"- Made without gas and carbon prices (fallback models), counted: {', '.join(spare)}.")
    gaps = on_time.loc[on_time["gaps"], "delivery_day"]
    if len(gaps):
        lines.append(f"- Price made with an earlier week's values for missing neighbour forecasts, counted: {', '.join(gaps)}.")
    if scored.empty:
        return "\n".join([*lines, "", "No complete day to score yet."]) + "\n"

    lines += ["", "## Error since the start", "",
              "MAE = average error per hour, in €/MWh for the price and MW for production.", "",
              "| Target | Days | MAE | Bias | Latest known day | Same hour last week | TSO forecast (18:00) | rMAE | Backtest MAE (best to worst month) | Backtest rMAE | In the backtest's range |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in cfg.all_targets:
        g = scored[scored["target"] == t]
        if g.empty:
            continue
        m, ref, d = score(g, cfg.tz), backtest_reference(cfg, t), 1 if t == price else 0
        verdict = "–" if ref is None else "too early" if m["n_days"] < 7 else "yes" if m["MAE"] <= ref["high"] else "**no, worse**"
        back = "–" if ref is None else f"{_num(ref['MAE'], d)} ({_num(ref['low'], d)} to {_num(ref['high'], d)})"
        lines.append(f"| {t} | {m['n_days']} | **{_num(m['MAE'], d)}** | {m['Bias']:+,.{d}f} | {_num(m['MAE_naive_day'], d)} | {_num(m['MAE_naive_week'], d)} "
                     f"| {_num(m['MAE_tso_forecast'], d)} | {_num(m['rMAE'], 2)} "
                     f"| {back} | {_num(ref['rMAE'], 2) if ref else '–'} | {verdict} |")
    lines += ["", "- Latest known day, same hour last week, TSO forecast: MAE of these simple forecasts. The grid operator's (TSO) comes "
              "out around 18:00, too late for the auction: it is an upper reference.",
              "- rMAE: error divided by that of repeating the same hour last week; below 1 is better than that baseline.",
              "- Bias: negative = forecast too low on average.",
              "- In the backtest's range: MAE no higher than in the worst month of the backtest, judged from 7 days on. The backtest is that of "
              "the normal model `train` picks today, also for days made with the fallback models."]
    lines.append("- The backtest uses observed weather, the live forecast a weather forecast. Past weather forecasts put the averaged wind error near 250 MW "
                 "and solar near 173 MW over a year (reports/weather_forecast_cost): a live error a little above the backtest is expected.")
    lines += _averaging(cfg, scored)
    p = scored[scored["target"] == price]
    if not p.empty:
        m = score(p, cfg.tz)
        lines += ["", "## Price", "",
                  f"- Real price inside the P10-P90 range: {_num(100 * m['InRange'], 0)}% of hours (aim: 80%).",
                  f"- Direction of hour-to-hour moves right: {_num(100 * m['DirAcc'], 0)}%.",
                  f"- Most expensive hour found within one hour: {_num(100 * m['PeakHit'], 0)}% of days."]
    lines += ["", f"## Error per day (last {TRIAL_DAYS})", "", "| Delivery day | " + " | ".join(cfg.all_targets) + " | Price in P10-P90 |",
              "|---" * (len(cfg.all_targets) + 2) + "|"]
    for day, g in reversed(list(days.groupby("delivery_day"))[-TRIAL_DAYS:]):
        by = g.set_index("target")
        cells = [_num(by["MAE"].get(t, np.nan), 1 if t == price else 0) for t in cfg.all_targets]
        lines.append(f"| {day} | " + " | ".join(cells) + f" | {_num(100 * by['InRange'].get(price, np.nan), 0)}% |")
    lines += ["", f"Real values can still be revised for {SETTLE_DAYS} days after delivery. A dash means that the day is not fully published yet."]
    return "\n".join(lines).replace("| –% |", "| – |") + "\n"


def _averaging(cfg: Config, scored: pd.DataFrame) -> list[str]:
    """Is the average of our model and Elia's forecast better than each alone? Same hours for all three (D-38)."""
    rows = []
    for t in cfg.all_targets:
        g = scored[scored["target"] == t].dropna(subset=PARTS)
        if len(g):
            rows.append(f"| {t} | {g['delivery_day'].nunique()} | **{_num(_mae(g, 'forecast'), 0)}** | {_num(_mae(g, 'own'), 0)} | {_num(_mae(g, 'elia'), 0)} |")
    if not rows:
        return []
    return ["", "## Averaging with Elia (MAE, MW)", "", "| Target | Days | Issued (average) | Our model alone | Elia 11:00 alone |", "|---|---|---|---|---|", *rows]


def _fetch_entsoe(cfg: Config, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    from energy_forecast.data.entsoe_source import fetch_entsoe

    return fetch_entsoe(cfg, start, end)


def run(cfg: Config, now: pd.Timestamp | None = None, fetch: Fetch = _fetch_entsoe) -> str | None:
    """Update the track record from the files in forecasts/. Returns the report, or None without any forecast."""
    now = now or pd.Timestamp.now(tz="UTC")
    folder = cfg.path("forecasts_dir")
    hours, issues = load_forecasts(cfg, folder)
    if issues.empty:
        return None
    out = folder / "live"
    out.mkdir(exist_ok=True)
    old = pd.read_csv(out / HOURS_CSV, parse_dates=["hour_utc"]) if (out / HOURS_CSV).exists() else pd.DataFrame()
    hours = update_hours(cfg, hours, old, now, fetch)
    scored = scored_hours(cfg, hours, issues, now)
    days = daily_scores(cfg, scored, issues)
    text = report(cfg, scored, days, issues, now)
    values = ["forecast", "p10", "p90", *PARTS, *(c for c in OBSERVED if c != "actual_asof")]
    hours.assign(**hours[values].astype(float).round(2)).to_csv(out / HOURS_CSV, index=False)
    days.round(4).to_csv(out / DAYS_CSV, index=False)
    (out / REPORT_MD).write_text(text, encoding="utf-8")
    return text
