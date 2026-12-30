"""Is the solar forecast biased in winter, and does a correction help?

Every variant starts from the LightGBM solar model of the live forecast, on the same inputs:
  base         the model as it is today
  offset       fitted on production - Elia's 11AM forecast, which is added back (only hours with an Elia forecast)
  cap_ratio    fitted on production / installed solar capacity (`cap_BE_solar`, yearly), multiplied back
  mix_offset   0.5 x base + 0.5 x offset
  recent       base x (real / forecast production of the 30 days known at the issue time)
  last_winter  base x (real / forecast production of the previous November-February), in those four months only

Rule, fixed before the first run. The variant with the lowest winter (November-February) MAE is chosen on
November 2024 - October 2025, among those that there
  1. lower the winter MAE by at least 2%,
  2. do not raise the MAE of the whole year,
  3. bring the winter bias closer to zero.
It is adopted only if the same three points hold on November 2025 - October 2026, and if it is also better in at
least three of the four winter months of that year. November-December 2026 is reported but decides nothing.
"""

from __future__ import annotations

import pandas as pd

from energy_forecast.features import SOLAR_FC, issue_time
from energy_forecast.models import get_model
from energy_forecast.postprocess import apply_physical_limits

TARGET = "gen_solar"
CAPACITY = "cap_BE_solar"
WINTER = (11, 12, 1, 2)
FITTED = ("base", "offset", "cap_ratio")
FACTOR_LIMITS = (0.5, 2.0)   # a correction factor never goes beyond these


def fit_predict(variant: str, X: pd.DataFrame, y: pd.Series, capacity: pd.Series, X_test: pd.DataFrame,
                seed: int = 42, model: str = "lightgbm", threads: int | None = None) -> pd.Series:
    """Forecast of X_test by one FITTED variant trained on X, y, within physical limits."""
    if variant == "base":
        shift, scale = pd.Series(0.0, index=capacity.index), pd.Series(1.0, index=capacity.index)
    elif variant == "offset":
        shift, scale = pd.concat([X[SOLAR_FC], X_test[SOLAR_FC]]), pd.Series(1.0, index=capacity.index)
    elif variant == "cap_ratio":
        shift, scale = pd.Series(0.0, index=capacity.index), capacity
    else:
        raise ValueError(f"unknown fitted variant {variant}")
    t = ((y - shift.reindex(y.index)) / scale.reindex(y.index)).dropna()
    m = get_model(model, TARGET, X.columns, random_state=seed)
    if threads:
        m.set_params(n_jobs=threads)   # LightGBM ignores OMP_NUM_THREADS
    m.fit(X.loc[t.index], t)
    p = pd.Series(m.predict(X_test), index=X_test.index) * scale.reindex(X_test.index) + shift.reindex(X_test.index)
    return apply_physical_limits(p, TARGET)


def recent_factor(y: pd.Series, p: pd.Series, tz: str, days: int = 30, min_days: int = 15) -> pd.Series:
    """Real / forecast production over the last `days` complete local days known when each hour is forecast.

    The day before the issue day (D-2) is the last complete one at D-1 11:00. NaN with fewer than `min_days` days.
    """
    day = y.index.tz_convert(tz).tz_localize(None).normalize()
    daily = pd.DataFrame({"y": y, "p": p}).groupby(day).sum()
    s = daily.asfreq("D").rolling(days, min_periods=min_days).sum()
    f = (s["y"] / s["p"]).clip(*FACTOR_LIMITS)
    last_known = issue_time(y.index, tz).tz_convert(tz).tz_localize(None).normalize() - pd.Timedelta(days=1)
    return pd.Series(f.reindex(last_known).to_numpy(), index=y.index)


def last_winter_factor(y: pd.Series, p: pd.Series, tz: str) -> pd.Series:
    """Real / forecast production of the previous November-February; 1 outside winter, NaN without that winter."""
    loc = y.index.tz_convert(tz)
    winter = loc.month.isin(WINTER)
    label = pd.Series(loc.year + (loc.month >= 11), index=y.index)   # winter 2026 = Nov 2025 - Feb 2026
    s = pd.DataFrame({"y": y, "p": p})[winter].groupby(label[winter]).sum()
    f = (s["y"] / s["p"]).clip(*FACTOR_LIMITS)
    return (label - 1).map(f).where(winter, 1.0)


def add_corrections(w: pd.DataFrame, tz: str) -> pd.DataFrame:
    """Add mix_offset, recent and last_winter to a frame with y, base and offset (one seed, hourly index)."""
    out = w.assign(mix_offset=(w["base"] + w["offset"]) / 2)
    for name, f in (("recent", recent_factor(w["y"], w["base"], tz)), ("last_winter", last_winter_factor(w["y"], w["base"], tz))):
        out[name] = apply_physical_limits(w["base"] * f, TARGET)
    return out


def summary(w: pd.DataFrame, variants: list[str], tz: str) -> pd.DataFrame:
    """MAE and bias (forecast - real) of each variant over the year and the winter, and per winter month, for one period."""
    loc = w.index.tz_convert(tz)
    winter = loc.month.isin(WINTER)
    rows = {}
    for v in variants:
        e = w[v] - w["y"]
        rows[v] = {"MAE": e.abs().mean(), "bias": e.mean(), "winter_MAE": e[winter].abs().mean(), "winter_bias": e[winter].mean(),
                   **{f"MAE_{m:02d}": e[loc.month == m].abs().mean() for m in WINTER if (loc.month == m).any()}}
    return pd.DataFrame(rows).T


def passes(s: pd.DataFrame, confirm: bool = False) -> pd.Series:
    """The rule of the module docstring on one `summary`; `confirm` adds the three-of-four-months condition."""
    b = s.loc["base"]
    ok = (s["winter_MAE"] <= 0.98 * b["winter_MAE"]) & (s["MAE"] <= b["MAE"]) & (s["winter_bias"].abs() < abs(b["winter_bias"]))
    if confirm:
        months = [c for c in s.columns if c.startswith("MAE_")]
        ok &= (s[months] < b[months]).sum(axis=1) >= 3
    return ok.drop("base")


def days_above_elia(w: pd.DataFrame, tz: str, ratio: float = 1.3) -> pd.DataFrame:
    """Winter days on which `base` is at least `ratio` times Elia's 11AM forecast: daily MWh of both and of the real production."""
    h = w[["y", "base", "elia_11am"]].dropna()
    d = h.groupby(h.index.tz_convert(tz).normalize()).sum()
    return d[d.index.month.isin(WINTER) & (d["base"] >= ratio * d["elia_11am"])]
