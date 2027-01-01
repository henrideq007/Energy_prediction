# 2026-12-30 — What do weather forecast errors cost?

Interactive; started from Henri's request to look for improvements. Branch `claude/project-thread-47yrx9`.

- **Confirmed:** training and backtests read ERA5 (observed), the live job a forecast (D-11 flagged it, nobody had measured it).
- **Access:** Open-Meteo's historical APIs are blocked from the cloud, and its public bucket keeps runs for three months only. The dynamical.org archives on
  S3 are reachable: ECMWF from Oct 2020, GFS from May 2021, ICON-EU from Feb 2026.
- **Result:** price and total barely affected, wind +27 to 39%, solar +7 to 12%. Tables in `reports/weather_forecast_cost/README.md`.
- **Next:** average wind and solar with Elia's 11AM run, in a separate pull request because it changes the live forecast.
- **Practical:** GFS averages reset every 6 hours of lead time and must be converted; 392 fits took about an hour; two seeds, because
  weekly variation is much larger than the difference between seeds.

## Follow-up the same day: average with Elia (D-38, Proposed)

`postprocess.finalise` averages wind and solar with Elia's 11AM forecast, then applies the physical limits; the backtest and the live job both
call it. Weights in `config.yaml` (`models.elia_average`), `{}` switches it off. Baselines are never mixed. The committed leaderboard is not re-run.
After review: each forecast file also stores our model alone (`gen_wind_own`, `gen_solar_own`) and the weights, backtest runs record the weights, and a
solar day at 0 throughout from Elia is treated as a gap. Still open: an "Elia 11AM alone" baseline in the leaderboard, a re-run of wind and solar after
acceptance, and scoring the `_own` columns in the live accuracy report.
