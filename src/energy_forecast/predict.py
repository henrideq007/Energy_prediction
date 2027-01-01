"""Live 24h forecast for delivery day D (default: tomorrow, Europe/Brussels).

Live flow:  ENTSO-E (last ~35 days + load forecast for D) + Elia wind/solar forecasts + Open-Meteo forecast
            -> clean -> features -> saved models -> forecasts/forecast_<D>.csv/.json

A live forecast is issued on D-1 between 11:00 (issue time, D-29) and 12:00 (SDAC gate closure), from
complete inputs, or not at all: every reason to refuse raises a `LiveForecastError`. Two gaps
are bridged, and the forecast file then says so: gas and carbon prices (D-35) and neighbour forecasts (D-39).
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping
from datetime import date

import joblib
import pandas as pd

from energy_forecast.calibration import apply_shifts, range_scale
from energy_forecast.config import Config
from energy_forecast.features import (BASELINE_ONLY_PREFIXES, baseline_frame, build_features,
                                      feature_options, source_before_delivery_day, without_gas)
from energy_forecast.models.gas_relative import COST
from energy_forecast.postprocess import apply_physical_limits, elia_values, finalise
from energy_forecast.validation import clean_and_validate

log = logging.getLogger(__name__)
NEIGHBOUR_FORECAST = re.compile(r"^nb_.+_(load_fc|fc_.+)$")   # family `nb_fc`, not the neighbours' actual values
NEIGHBOUR_FILL_WEEKS = 2   # a missing neighbour forecast is replaced by one at most this old (D-39)
HISTORY_DAYS = 35  # enough for 28-day rolling price features + weekly lags


class LiveForecastError(RuntimeError):
    """The live forecast cannot be issued honestly (wrong time, unusable model or missing input)."""


def _load_bundles(cfg: Config) -> dict:
    bundles = {}
    for f in sorted(cfg.path("models_dir").glob("*.joblib")):
        bundles[f.stem] = joblib.load(f)
    if not bundles:
        raise LiveForecastError("no trained models in models/ — run `energy-forecast train` first.")
    return bundles


# --------------------------------------------------------------------------- live checks
def issue_window(cfg: Config, day: date) -> tuple[pd.Timestamp, pd.Timestamp]:
    """[issue time, gate closure) on D-1, Brussels time."""
    eve = pd.Timestamp(day) - pd.Timedelta(days=1)
    fc = cfg["forecast"]
    start, end = (eve + pd.Timedelta(hours=fc[k]) for k in ("issue_hour_local", "gate_closure_hour_local"))
    return start.tz_localize(cfg.tz), end.tz_localize(cfg.tz)


def check_issue_window(cfg: Config, day: date, now: pd.Timestamp) -> None:
    start, end = issue_window(cfg, day)
    now = now.tz_convert(cfg.tz)
    if now < start:
        raise LiveForecastError(f"too early: it is {now:%Y-%m-%d %H:%M} Brussels, the forecast for {day} is issued "
                                f"from {start:%Y-%m-%d %H:%M}, once Elia's 11AM wind and solar run is due.")
    if now >= end:
        raise LiveForecastError(f"too late: it is {now:%Y-%m-%d %H:%M} Brussels, the auction for {day} closed at "
                                f"{end:%Y-%m-%d %H:%M}. A forecast made now would use information published after it.")


def check_bundles(bundles: Mapping[str, dict], targets: list[str]) -> None:
    """Every target has a model, and none reads a series published after the issue time (D-29)."""
    absent = [t for t in targets if t not in bundles]
    if absent:
        raise LiveForecastError(f"no trained model for {', '.join(absent)}. Run `energy-forecast train`.")
    late = [f"{t} ({b['model_name']})" for t, b in bundles.items()
            if any(f.startswith(BASELINE_ONLY_PREFIXES) for f in b["features"])]
    if late:
        raise LiveForecastError(f"these models need the TSO forecast published around 18:00: {', '.join(late)}. "
                                "Run `energy-forecast train` to replace them.")


def missing_inputs(rows: pd.DataFrame, raw: pd.DataFrame, bundles: Mapping[str, dict], tz: str) -> dict[str, int]:
    """{model input: number of delivery hours without a value}; empty when every input is there.

    Same-time inputs are checked in the `raw` data too, so that cleaning cannot interpolate over a hole
    in tomorrow's forecasts. Exempt: a 24 h lag on the last hour of the 25-h autumn day, which points at
    day D itself and is never known at the issue time.
    """
    known = source_before_delivery_day(rows.index, 24, tz)
    out = {}
    for f in sorted({f for b in bundles.values() for f in b["features"]}):
        if f not in rows:
            out[f] = len(rows)
            continue
        gap = rows[f].isna()
        if f in raw:
            gap |= raw[f].reindex(rows.index).isna()
        if f.endswith("_lag24"):
            gap &= known
        if gap.any():
            out[f] = int(gap.sum())
    return out


def _hours_missing(gaps: Mapping[str, int], n_hours: int) -> str:
    return ", ".join(f"{c} ({n}/{n_hours} h)" for c, n in gaps.items())


def _failing_module(exc: BaseException) -> str:
    """Deepest module of this package in the traceback of `exc`, e.g. `weather`."""
    tb, name = exc.__traceback__, "unknown"
    while tb:
        mod = tb.tb_frame.f_globals.get("__name__", "")
        if mod.startswith("energy_forecast."):
            name = mod.rsplit(".", 1)[-1]
        tb = tb.tb_next
    return name


# --------------------------------------------------------------------------- forecast
def _features(cfg: Config, clean: pd.DataFrame) -> pd.DataFrame:
    """Feature matrix of every target, plus `fc_*` for a model trained as `tso_forecast`, which lists them (D-29)."""
    X = build_features(clean, **feature_options(cfg))
    b = baseline_frame(clean)
    return X.join(b[[c for c in b.columns if c not in X.columns]])


def fill_neighbour_gaps(df: pd.DataFrame, weeks: int = NEIGHBOUR_FILL_WEEKS) -> pd.DataFrame:
    """Missing neighbour forecasts replaced by the one 1, then 2, ... weeks earlier. Older data only: no leakage.

    Weeks are 168 h: in the week after a clock change the replacement is one local hour off."""
    out = df.copy()
    for c in (c for c in df.columns if NEIGHBOUR_FORECAST.match(c)):
        for w in range(1, weeks + 1):
            out[c] = out[c].fillna(df[c].shift(168 * w))
    return out


def predict_from_frame(cfg: Config, df: pd.DataFrame, day: date, strict: bool = False) -> pd.DataFrame:
    """Predict all hours of local `day` from a dataset that covers the history before it.

    `strict` (live forecast): stop on an unusable model or on any missing input, instead of letting the
    models cope with NaN. Only a missing gas or carbon price does not stop it: the fallback models, trained without
    these prices, take over (D-35), and `out.attrs["fallback"]` says so. A missing neighbour forecast
    is replaced by the one for the same hour a week or two earlier (D-39): `out.attrs["estimated_inputs"]`.
    """
    tz = cfg.tz
    bundles = _load_bundles(cfg)
    if strict:
        check_bundles(bundles, cfg.all_targets)
    clean, _ = clean_and_validate(df, price_col=cfg["targets"]["price"], drop_constant=not strict)
    X = _features(cfg, clean)
    d0 = pd.Timestamp(day).tz_localize(tz)
    d1 = (pd.Timestamp(day) + pd.Timedelta(days=1)).tz_localize(tz)  # calendar day: 23/25 h on DST days
    hours = pd.date_range(d0.tz_convert("UTC"), d1.tz_convert("UTC"), freq="1h", inclusive="left")
    rows = X.loc[X.index.isin(hours)]
    if rows.empty:
        raise ValueError(f"No feature rows for {day} — is the dataset long enough?")
    gaps = missing_inputs(rows.reindex(hours), df, bundles, tz)
    estimated = []
    neighbour_gaps = {c: n for c, n in gaps.items() if NEIGHBOUR_FORECAST.match(c)}
    if strict and neighbour_gaps:
        rows = _features(cfg, fill_neighbour_gaps(clean)).reindex(rows.index)
        gaps = missing_inputs(rows.reindex(hours), df, bundles, tz)
        estimated = sorted(set(neighbour_gaps) - set(gaps))
        if estimated:
            log.warning("neighbour forecasts missing, replaced by those of an earlier week for %s: %s", day,
                        _hours_missing({c: neighbour_gaps[c] for c in estimated}, len(hours)))
    gas_gaps = sorted(set(gaps) - set(without_gas(gaps)))
    use_fallback = bool(gas_gaps) and any("fallback" in b for b in bundles.values())
    if use_fallback:
        log.warning("%s missing for %s: using the fallback models trained without gas and carbon prices", ", ".join(gas_gaps), day)
        bundles = {t: b.get("fallback", b) for t, b in bundles.items()}
        gaps = missing_inputs(rows.reindex(hours), df, bundles, tz)
    if strict and gaps:
        raise LiveForecastError(f"{len(gaps)} input(s) missing for {day}: {_hours_missing(gaps, len(hours))}.")

    out = pd.DataFrame(index=rows.index)
    weights = cfg["models"].get("elia_average")
    out.attrs["elia_average"] = weights or {}
    out.attrs["estimated_inputs"] = estimated
    for target, b in bundles.items():
        Xt = rows.reindex(columns=b["features"])  # not strict: missing columns -> NaN (tree models cope)
        out[f"{target}_pred"] = finalise(pd.Series(b["model"].predict(Xt), index=rows.index), rows, target, b["model_name"], weights)
        if (weights or {}).get(target):   # our model alone, so that the live scores can tell whether averaging helps (D-38)
            out[f"{target}_elia"] = elia_values(rows, target)
            out[f"{target}_own"] = apply_physical_limits(pd.Series(b["model"].predict(Xt), index=rows.index), target)
        for q, p in _range(b, Xt).items():
            out[f"{target}_p{int(q * 100)}"] = apply_physical_limits(p, target)
        if "quantiles" in b:
            out.attrs["range_calibrated"] = bool(b.get("range"))
            if not b.get("range"):
                log.warning("%s: the P10-P90 range is not calibrated and holds fewer than 80%% of hours. Run `energy-forecast train`.", target)
        if target in clean:
            out[f"{target}_actual"] = clean.loc[rows.index, target]  # filled if already published
    out.index = out.index.tz_convert(tz)
    out.index.name = "delivery_hour_local"
    if use_fallback:
        out.attrs["fallback"] = f"models without gas and carbon prices ({', '.join(gas_gaps)} missing)"
    return out


def _range(bundle: dict, X: pd.DataFrame) -> dict[float, pd.Series]:
    """Quantile forecasts, the outer two moved by the calibration of the last training (D-36)."""
    out = {q: pd.Series(m.predict(X), index=X.index) for q, m in bundle.get("quantiles", {}).items()}
    cal = bundle.get("range")
    if cal:
        lo, hi = min(out), max(out)
        unit = range_scale(out[lo], out[hi], X.get(COST), cal["scale"])
        out[lo], out[hi] = apply_shifts(out[lo], out[hi], unit, cal["shifts"])
    return out


def predict_live(cfg: Config, day: date | None = None, allow_off_schedule: bool = False) -> pd.DataFrame:
    """Issue the forecast for `day`, or raise `LiveForecastError`.

    `allow_off_schedule` skips the time window for a test run. Its output is saved under a separate
    name, so it can never replace, or be mistaken for, a forecast issued before the auction.
    """
    from energy_forecast.data.build_dataset import build_dataset

    tz = cfg.tz
    day = day or (pd.Timestamp.now(tz=tz) + pd.Timedelta(days=1)).date()
    if not allow_off_schedule:
        check_issue_window(cfg, day, pd.Timestamp.now(tz=tz))
    check_bundles(_load_bundles(cfg), cfg.all_targets)  # before the slow downloads
    d0 = pd.Timestamp(day).tz_localize(tz).tz_convert("UTC")
    end = (pd.Timestamp(day) + pd.Timedelta(days=1)).tz_localize(tz).tz_convert("UTC")
    try:
        df = build_dataset(cfg, start=d0 - pd.Timedelta(days=HISTORY_DAYS), end=end,
                           weather_source="live", save=False, live=True)
    except Exception as exc:
        # only our own RuntimeErrors are quoted: other messages can hold a URL with the ENTSO-E token
        why = str(exc) if type(exc) is RuntimeError else type(exc).__name__
        raise LiveForecastError(f"a data source failed: {why} (in {_failing_module(exc)}).") from None
    out = predict_from_frame(cfg, df, day, strict=True)
    if not allow_off_schedule:
        check_issue_window(cfg, day, pd.Timestamp.now(tz=tz))  # the downloads may have run past noon
    save_forecast(cfg, out, day, suffix="_off_schedule" if allow_off_schedule else "")
    return out


def save_forecast(cfg: Config, out: pd.DataFrame, day: date, suffix: str = "") -> None:
    d = cfg.path("forecasts_dir")
    out.round(2).to_csv(d / f"forecast_{day}{suffix}.csv")
    payload = {"delivery_day": str(day), "generated_utc": pd.Timestamp.now(tz="UTC").isoformat(),
               "fallback": out.attrs.get("fallback"),   # null = the normal models
               "estimated_inputs": out.attrs.get("estimated_inputs", []),   # missing neighbour forecasts, taken from an earlier week (D-39)
               "range_calibrated": out.attrs.get("range_calibrated"),   # false = P10-P90 is too narrow (D-36)
               "elia_average": out.attrs.get("elia_average"),   # share of Elia's forecast in ours, per target (D-38)
               "hours": json.loads(out.round(2).reset_index().to_json(orient="records", date_format="iso"))}
    (d / f"forecast_{day}{suffix}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log.info("Saved forecast for %s to %s", day, d)
