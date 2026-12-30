"""Live results dashboard: each forecast, its range, the real values and the error.

Run locally:  pip install -r dashboard/requirements.txt && streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import live_data as ld
import pandas as pd
import streamlit as st

REPO = "https://github.com/henrideq007/Energy_prediction"
ROOT = Path(__file__).resolve().parents[1]

st.set_page_config(page_title="Belgian power forecast: live results", page_icon="⚡", layout="wide")


@st.cache_data(ttl=600, show_spinner="Loading the published results")
def fetch(path: str) -> str | None:
    return ld.fetch(path)


def fetch_forecast(day: str) -> dict | None:
    text = fetch(f"forecasts/forecast_{day}.json")
    return json.loads(text) if text else None


def load() -> tuple[pd.DataFrame, pd.DataFrame, str | None]:
    published = [fetch(f"live-accuracy/{f}") for f in ("live_hours.csv", "live_days.csv", "live_accuracy.md")]
    try:
        ld.check_complete(*published)
    except RuntimeError:
        fetch.clear()   # do not keep the gap for ten minutes
        raise
    hours = ld.parse_hours(published[0])
    today = pd.Timestamp.now(tz=ld.TZ).date()
    new = [fetch_forecast(d) for d in ld.days_to_look_up(hours, today)]
    return ld.add_forecasts(hours, [p for p in new if p]), ld.parse_days(published[1]), published[2]


# --------------------------------------------------------------------------- charts
dark = st.context.theme.type == "dark"
FORECAST, REAL = ("#338ced", "#e76624") if dark else ("#257de0", "#f47230")
INK, GRID = ("#9c9c9c", "#303030") if dark else ("#666666", "#e7e7e7")
AXIS = {"gridColor": GRID, "domainColor": GRID, "tickColor": GRID, "labelColor": INK, "titleColor": INK}


def clock_axis(title: str | None = None) -> alt.X:
    return alt.X("clock:T", scale=alt.Scale(type="utc"), title=title, axis=alt.Axis(format="%H:%M", tickCount=8, grid=False))


def forecast_chart(view: pd.DataFrame, unit: str, digits: int) -> alt.LayerChart:
    names = {"forecast": "Forecast", "actual": "Real value"}
    lines = view.melt(id_vars=["clock", "hour"], value_vars=list(names), var_name="series").dropna(subset=["value"])
    lines["series"] = lines["series"].map(names)
    shown = [n for n in names.values() if n in set(lines["series"])]
    y = alt.Y("value:Q", title=unit, axis=alt.Axis(tickCount=6))
    color = alt.Color("series:N", title=None, scale=alt.Scale(domain=shown, range=[FORECAST, REAL][:len(shown)]),
                      legend=alt.Legend(orient="top", symbolType="stroke", labelColor=INK))
    layers = []
    if view["p10"].notna().any():
        layers.append(alt.Chart(view).mark_area(color=FORECAST, opacity=0.15).encode(
            x=clock_axis(), y=alt.Y("p10:Q", title=unit), y2="p90:Q"))
    layers.append(alt.Chart(lines).mark_line(strokeWidth=2, strokeJoin="round").encode(x=clock_axis(), y=y, color=color))
    hover = alt.selection_point(on="pointerover", nearest=True, fields=["clock"], empty=False)
    number = f",.{digits}f"
    tips = [alt.Tooltip("hour:N", title="Hour"), alt.Tooltip("forecast:Q", title="Forecast", format=number)]
    if view["p10"].notna().any():
        tips += [alt.Tooltip("p10:Q", title="P10", format=number), alt.Tooltip("p90:Q", title="P90", format=number)]
    if view["actual"].notna().any():
        tips += [alt.Tooltip("actual:Q", title="Real value", format=number), alt.Tooltip("error:Q", title="Error", format="+" + number)]
    layers.append(alt.Chart(view).mark_rule(color=INK).encode(
        x=clock_axis(), opacity=alt.condition(hover, alt.value(0.6), alt.value(0)), tooltip=tips).add_params(hover))
    return alt.layer(*layers).properties(height=340).configure_axis(**AXIS).configure_view(stroke=None)


def error_chart(view: pd.DataFrame, unit: str, digits: int) -> alt.Chart:
    return alt.Chart(view.dropna(subset=["error"])).mark_bar(color=FORECAST, width=alt.RelativeBandSize(0.6), cornerRadiusEnd=3).encode(
        x=alt.X("hour:O", sort=None, title=None, axis=alt.Axis(labelAngle=0, labelOverlap=True)), y=alt.Y("error:Q", title=unit, axis=alt.Axis(tickCount=4)),
        tooltip=[alt.Tooltip("hour:N", title="Hour"), alt.Tooltip("error:Q", title="Forecast minus real", format=f"+,.{digits}f")],
    ).properties(height=170).configure_axis(**AXIS).configure_view(stroke=None)


def daily_chart(scored: pd.DataFrame, reference: float, unit: str, digits: int) -> alt.LayerChart:
    number = f",.{digits}f"
    bars = alt.Chart(scored).mark_bar(color=FORECAST, width=alt.RelativeBandSize(0.6), cornerRadiusEnd=3).encode(
        x=alt.X("delivery_day:O", title=None, axis=alt.Axis(labelAngle=0, labelOverlap=True)),
        y=alt.Y("MAE:Q", title=unit, axis=alt.Axis(tickCount=5)),
        tooltip=[alt.Tooltip("delivery_day:N", title="Delivery day"), alt.Tooltip("MAE:Q", title="Average error", format=number),
                 alt.Tooltip("MAE_naive_day:Q", title="Latest known day repeated", format=number),
                 alt.Tooltip("MAE_naive_week:Q", title="Same hour last week", format=number)])
    rule = alt.Chart(pd.DataFrame({"MAE": [reference]})).mark_rule(color=INK, strokeDash=[6, 4], strokeWidth=1.5).encode(
        y="MAE:Q", tooltip=[alt.Tooltip("MAE:Q", title="Backtest average", format=number)])
    return alt.layer(bars, rule).properties(height=240).configure_axis(**AXIS).configure_view(stroke=None)


# --------------------------------------------------------------------------- page
def show_day(hours: pd.DataFrame, days: pd.DataFrame, day: str, target: str, unit: str, digits: int) -> None:
    view, score = ld.day_view(hours, day, target), ld.day_score(days, day, target)
    if view.empty:
        st.info(f"No {ld.TARGETS[target].lower()} forecast for this day.")
        return
    for note in ld.forecast_notes(fetch_forecast(day), target):
        st.warning(note)
    cols = st.columns(4)
    if score is not None:
        cols[0].metric(f"Average error ({unit})", ld.number(score["MAE"], digits), border=True)
        cols[1].metric(f"Bias ({unit})", ld.number(score["Bias"], digits, sign="+"), border=True,
                       help="Average of forecast minus real value: negative means too low.")
    else:
        cols[0].metric(f"Average error ({unit})", "–", border=True,
                       help="Not scored yet. A day is scored once all its real values are published, and only if the forecast came out between 11:00 and 12:00.")
        cols[1].metric(f"Average forecast ({unit})", ld.number(view["forecast"].mean(), digits), border=True)
    peak = view.loc[view["forecast"].idxmax()]
    if target == "price_da":
        cheap = ld.cheapest_window(view)
        cols[2].metric("Cheapest 3 hours, forecast", cheap[0] if cheap else "–", border=True)
        cols[3].metric("Dearest hour, forecast", peak["hour"], border=True)
    else:
        cols[2].metric("Highest hour, forecast", peak["hour"], border=True)
        cols[3].metric(f"At that hour ({unit})", ld.number(peak["forecast"], digits), border=True)

    st.altair_chart(forecast_chart(view, unit, digits), width="stretch", theme=None)
    if target == "price_da":
        inside = "" if score is None or pd.isna(score["InRange"]) else f" On this day it held {score['InRange']:.0%} of them."
        st.caption(f"Shaded: the P10 to P90 range, meant to hold 80% of the real prices.{inside}")
    if view["actual"].notna().any():
        st.markdown("**Error per hour** (forecast minus real value)")
        st.altair_chart(error_chart(view, unit, digits), width="stretch", theme=None)
    else:
        st.caption("Real prices come out on the eve around 13:00, real production after the delivery day.")
    with st.expander("Values of this day"):
        names = {"hour": "Hour (Brussels)", "forecast": "Forecast", "p10": "P10", "p90": "P90", "actual": "Real value", "error": "Error"}
        st.dataframe(view[list(names)].rename(columns=names).dropna(axis=1, how="all").round(digits), hide_index=True, width="stretch")


def show_record(days: pd.DataFrame, target: str, unit: str, digits: int) -> None:
    st.subheader("Since the start")
    m = ld.overall(days, target)
    if not m["n_days"]:
        st.info(f"No day scored yet for {ld.TARGETS[target].lower()}.")
        return
    st.caption(f"Errors in {unit}, average per hour")
    reference = ld.backtest_mae(pd.read_csv(ROOT / "reports" / "leaderboard.csv"), target)
    cols = st.columns(5)
    cols[0].metric(f"Average error, {m['n_days']} day{'s' if m['n_days'] > 1 else ''}", ld.number(m["MAE"], digits), border=True)
    cols[1].metric("Backtest, one year", ld.number(reference, digits), border=True)

    def baseline(col, name: str, key: str, text: str) -> None:
        n = m[f"{key}_days"]
        if 0 < n < m["n_days"]:   # not the same days as the first tile: say so and give the comparable number
            name += f", {n} of {m['n_days']} days"
            text += f" On these {n} days the model's error is {ld.number(m[f'{key}_model'], digits, unit)}."
        col.metric(name, ld.number(m[key], digits), border=True, help=text)

    baseline(cols[2], "Repeat latest day", "MAE_naive_day", "Error of repeating the latest day known at 11:00.")
    baseline(cols[3], "Repeat last week", "MAE_naive_week", "Error of repeating the same hour one week earlier.")
    if target == "price_da":
        cols[4].metric("Prices in range", "–" if pd.isna(m["InRange"]) else f"{m['InRange']:.0%}", border=True,
                       help="Share of the real prices inside the P10 to P90 range. Aim: 80%.")
    else:
        baseline(cols[4], "Grid operator", "MAE_tso_forecast", "Its forecast comes out around 18:00, after the auction: an upper reference.")
    if m["n_days"] < 7:
        st.caption("Fewer than 7 days scored: too early to judge the model.")
    scored = days[days["target"] == target].sort_values("delivery_day")
    if m["n_days"] > 1:
        st.markdown(f"**Average error per delivery day** (last 30 scored; dashed line: backtest average, {reference:,.{digits}f} {unit})")
        st.altair_chart(daily_chart(scored.tail(30), reference, unit, digits), width="stretch", theme=None)
    with st.expander("Scores of every day"):
        names = {"delivery_day": "Delivery day", "MAE": "Average error", "Bias": "Bias", "MAE_naive_day": "Latest known day",
                 "MAE_naive_week": "Same hour last week", "MAE_tso_forecast": "Grid operator (18:00)",
                 "fallback": "Without gas and carbon prices"}
        st.dataframe(scored[list(names)].rename(columns=names).round(digits).iloc[::-1], hide_index=True, width="stretch")


def main() -> None:
    st.title("Belgian power forecast: live results")
    st.markdown("Every morning between 11:00 and 12:00, before the day-ahead auction, the model forecasts the 24 hours of the next day. "
                "This page compares each forecast with what really happened.")
    try:
        hours, days, summary = load()
    except Exception as exc:   # network or GitHub failure: say so instead of showing an empty record
        st.error(f"The published results could not be loaded from GitHub. Try again in a few minutes. ({type(exc).__name__})")
        st.stop()
    if hours.empty:
        st.info("No live forecast published yet.")
        st.stop()

    left, right = st.columns([1, 3])
    day = left.selectbox("Delivery day", sorted(hours["delivery_day"].unique(), reverse=True),
                         format_func=lambda d: f"{pd.Timestamp(d):%a %d %b %Y}")
    label = right.segmented_control("Forecast", list(ld.TARGETS.values()), default="Price", required=True)
    target = next(t for t, name in ld.TARGETS.items() if name == label)
    unit, digits = ("€/MWh", 1) if target == "price_da" else ("MW", 0)

    show_day(hours, days, day, target, unit, digits)
    show_record(days, target, unit, digits)
    if summary:
        with st.expander("Full accuracy summary, with missed days and baselines"):
            st.markdown(summary.replace("# Live forecast accuracy", "", 1))
    updated = ld.updated_at(summary)
    st.caption((f"Scores updated {updated} (Brussels time). " if updated else "")
               + f"Real values: ENTSO-E. Code, method and limits: [GitHub]({REPO}).")


main()
