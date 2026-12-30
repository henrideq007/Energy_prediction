# What do weather forecast errors cost?

**Almost nothing for the price, a lot for wind. The backtests use observed weather (ERA5), the live forecast uses predicted weather. With
real archived forecasts, the wind error rises by 27 to 39%, solar by 7 to 12%, total production by 1 to 2% and the price by 0 to 2%. The wind
model then no longer beats Elia's own 11:00 forecast. A plain average of our forecast and Elia's recovers part of it.**

Reproduce: `pip install icechunk xarray zarr`, `python scripts/run_weather_cost.py --download`, then `python scripts/run_weather_cost.py`
(about an hour on 4 cores). Dataset of 28 December 2026. All numbers: `summary.csv`, `forecast_quality.csv`.

## Where the difference comes from

`config.yaml` sets `weather.source: archive` (observed) for training and backtests, and `predict_live` asks for `weather_source="live"` (a
forecast). D-11 flagged this as optimistic without measuring it. All four live models read these columns.

## Method

Same walk-forward months and models as the leaderboard (price `xgboost_gas_ratio`, wind and solar LightGBM, total ridge), 2 seeds averaged.
Only the 16 weather columns change. Each delivery day D gets the 00:00 UTC run of D-1, out before the 11:00 issue time (09:00 UTC in summer): on nine dates checked,
GFS was public by 04:03 UTC and the ECMWF ensemble by 07:42. ICON-EU was not checked.

| Archive (dynamical.org, public, CC-BY-4.0) | Since | Used for |
|---|---|---|
| ECMWF ensemble, control run (3-hourly, interpolated) | Oct 2020 | forecast time and training |
| NOAA GFS (hourly) | May 2021 | forecast time and training |
| DWD ICON-EU (hourly, no wind at 100 m) | Feb 2026 | forecast time, temperature, sun and cloud only |

Average error against the observed weather, November 2025 to December 2026: wind at 100 m 2.5 to 3.8 km/h for ECMWF and 4.7 to 5.5 for GFS,
sunshine 17 to 20 and 25 to 30 W/m², temperature 0.4 to 0.9 and 0.6 to 1.2 °C.

## Result

MAE, November 2025 to October 2026. "Today live" = trained on observed weather, given a forecast.

| | Backtest (observed weather) | Today live, ECMWF | Today live, GFS | No weather at all | Elia 11:00 alone |
|---|---|---|---|---|---|
| Price (€/MWh) | 16.50 | 16.55 (+0.4%) | 16.88 (+2.3%) | 17.14 | |
| Wind (MW) | 207 | 262 (+27%) | 288 (+39%) | 259 | 255 |
| Solar (MW) | 168 | 181 (+7%) | 189 (+12%) | 189 | 175 |
| Total (MW) | 711 | 721 (+1.5%) | 725 (+2.0%) | 723 | |

- **Price:** with ECMWF the cost is within noise (-0.03 to +0.14 €/MWh, 95% interval over weeks); with GFS it is small but real (+0.15 to +0.63).
- **Wind:** the cost is clear over the year (+46 to +66 MW with ECMWF, 95% interval) and in November-December 2026 (+42 to +112). The backtest figure of 207 MW, below the 244 MW of the ENTSO-E 18:00
  forecast, was due to the observed weather. With forecasts, our weather columns bring nothing over a model without them: Elia's forecast, already an input, contains them.
- **Solar:** a smaller cost, but our small lead over Elia (6 MW, itself within noise) turns into a deficit. ICON-EU on its period: +12%, with a forecast 28 MW per hour lower on average, because
  its sunshine is about 11 W/m² below ERA5.

## What could be done

| MAE, year / Nov-Dec 2026 | Wind, ECMWF | Wind, GFS | Solar, ECMWF | Solar, GFS |
|---|---|---|---|---|
| Today live | 262 / 255 | 288 / 298 | 181 / 126 | 189 / 136 |
| Trained on the same forecasts | 259 / 248 | 257 / 246 | 184 / 132 | 186 / 133 |
| **Today live, averaged 50/50 with Elia** | **249 / 228** | **252 / 240** | **172 / 123** | **174 / 127** |
| Elia 11:00 alone | 255 / 220 | 255 / 220 | 175 / 126 | 175 / 126 |

- **Average with Elia: proposed.** For wind it is better than today with both weather models and in both periods (-14 and -26 MW with ECMWF, -36 and -58 with GFS, intervals clear of 0).
  For solar it is better in all four cases, clearly in three (-3 MW with ECMWF in Nov-Dec is within noise). It also makes the forecast much less sensitive
  to which weather model feeds it. No retraining.
- **Against Elia alone** the average is only slightly better over the year (wind -6 MW with ECMWF, interval -11 to -2; the others are within noise) and
  for wind it is worse in November-December 2026 (+9 to +21 MW). It is a safer forecast, not proof that we beat Elia.
- **The gain comes from averaging, not from our weather inputs:** a wind model without any weather, averaged with Elia, does as well (249 / 228 MW).
- **Training on forecasts: not proposed.** It repairs GFS, whose wind is 2 to 4 km/h too strong inland, but adds little with ECMWF, and
  it would tie training and the live job to one weather model.
- **Dropping weather: not proposed.** It costs 0.65 €/MWh on the price.

## Limits

- The live job lets Open-Meteo choose the weather model, and its past forecasts could not be read from the cloud. ECMWF and GFS stand in for it: a
  strong and a weaker model. The true live cost should be near this range, not necessarily inside it. The live scores will tell.
- The 50/50 weight was not tuned, but the idea came after seeing the first year of results. November-December 2026 is only two months.
- ECMWF cloud cover is missing from 1 April 2024 to 20 November 2025: observed cloud is kept there, which touches the first three weeks of the test year.
- "Trained on forecasts" keeps observed weather before October 2020 (ECMWF) or May 2021 (GFS).
- Naive baselines for the same year: `reports/leaderboard.csv`; every variant here is far better.
- The live job runs after 11:00 and may use a more recent run than 00:00 UTC, so a slightly better one.
