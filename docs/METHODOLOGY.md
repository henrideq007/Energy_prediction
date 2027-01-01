# Methodology

## 1. Problem definition

| Item | Choice |
|---|---|
| Market | Belgian bidding zone (BE), Single Day-Ahead Coupling (SDAC) |
| Targets | `price_da` (EUR/MWh) · `gen_total`, `gen_solar`, `gen_wind` (MW) |
| Horizon | 24 delivery hours of day **D** |
| Issue time | **D-1 at 11:00 Europe/Brussels** (before the 12:00 SDAC gate closure; D-29, was 10:00 in D-02) |
| Resolution | Hourly. Since 1 Oct 2025 SDAC clears 15-min products; we average to hourly for one consistent history. |

Why this setup: it is the decision a real market participant faces — "what bid do I submit for tomorrow before noon?" — and it forces honest features.

## 2. Information available at issue time (anti-leakage rules)

| Information | Known at D-1 11:00? | How it is used |
|---|---|---|
| Day-ahead prices up to D-1 (BE + FR/NL/DE-LU) | Yes (auction on D-2) | lags ≥ 24h, D-1 daily stats |
| Actual load / generation | Only up to ~D-1 10:00 | lags ≥ **48h** |
| TSO day-ahead load forecast for D (ENTSO-E A65) | Yes (due 2 h before gate closure) | same-time feature |
| Elia wind/solar "day-ahead 11AM" run for D | Yes (published 11:00) | same-time features (D-29) |
| ENTSO-E A69/A71 wind/solar/total-gen forecasts (`fc_*`) | **No** — it is Elia's 6PM run (D-29) | `tso_forecast` baseline only, never a feature |
| Weather forecast for D | Yes | same-time features (backtest proxy: see §4) |
| TTF gas / EUA carbon closes | Up to D-2 | shifted by 2 days |

`features.leakage_check()` and the unit tests enforce these rules on every run.

### Candidate features & publication lags (T45)

Two families, `nb_fc` and `elia_live`, are in the **price** models since D-33 (`config.yaml > features.price_families`).
The other Phase 1 candidate columns (D-24) are not in the feature matrix. `features.candidate_features()` builds them on request — `build_features(..., candidate_families=[...])` or
`energy-forecast backtest --candidates xch nb_actual ...` — with the lags of `config.yaml > candidate_features`.
For delivery hour t on day D the issue time D-1 11:00 lies 13 h (t = D 00:00) to 36 h (t = D 23:00; 37 h on
a 25-h day) before t. A lag h means the feature at t is the source value at t−h (column `<col>_lag<h>`);
lag 0 keeps `<col>`. `features.CANDIDATE_MIN_LAG_H` is a hard floor, independent of the config: a shorter
lag raises an error and `leakage_check()` flags any candidate column without its lag. Lagged candidate
values whose source hour t−h is not on a local date strictly before the delivery day are set to NaN (DST,
see below). Neighbour, Elia week-ahead, AGSI and JAO
publication times are not verified yet (T53), hence the conservative choices (D-30, accepted 2026-12-24).
Status: **tested one by one on the price model (T56)** — results and verdicts in
[`reports/ablation/README.md`](../reports/ablation/README.md); `nb_fc` + `elia_live` adopted (D-33).
The signals suggested by the EDA (`gas_load`, `gas_regime`, and the existing `res_share_fc`) are tested in
[`reports/ablation_signals/README.md`](../reports/ablation_signals/README.md): none is adopted.

| Family | Columns | Lags (h) | Rationale |
|---|---|---|---|
| `xch` | `xch_*` (DA scheduled exchanges, BE net position) | 48, 168 | may include intraday renominations → treated like actuals (D-05) |
| `nb_actual` | `nb_*_load_actual`, `nb_FR_gen_nuclear` | 48, 168 | same rule as BE actuals (D-05) |
| `nb_fc` | `nb_*_load_fc`, `nb_*_fc_*` | 24, 168 | forecast for D-1 is out by ~18:00 D-2; same-time only once T53 verifies publication < 11:00 |
| `fb` | `fb_BE_min_np`, `fb_BE_max_np` (JAO, from Jun 2022) | 24, 168 | same-time pending T53 |
| `unav` | `unav_*_nuclear_mw` + `nuc_BE_gap_proxy_lag48` | 0 (proxy: 48) | already rebuilt as known at the issue time (D-27). BE masked to NaN before 2022-01-01 (see below) |
| `cap` | `cap_BE_*` | 0 | yearly installed capacity, published before the year. Yearly values can be revised after the fact on ENTSO-E (the stored value is the latest, not necessarily the one known then) |
| `hydro_res` | `hydro_res_FR_mwh`, `hydro_res_CH_mwh` | 336 | weekly, see below |
| `wfr` | `wfr_<city>_temperature_2m` | 0 | weather, same treatment as `w_*` (same ERA5 optimism) |
| `elia_other` | `elia_*_weekaheadforecast` / `elia_*_dayaheadforecast` / `elia_*_measured` | 24 / 24 / 48, 168 | week-ahead: publication time unverified (D-16) → same-time pending T53/verification; latest DA run published after 11:00; measured = actuals |
| `elia_live` | `elia_other` without `elia_solar_weekaheadforecast` | as `elia_other` | that run stopped on 2026-10-25 (ods032 closed), so a live model cannot use it (T56) |
| `cmd` | `cmd_coal_api2` / `cmd_gas_storage_eu_pct` (AGSI, only with `AGSI_API_KEY`) | 0 / 48 | coal: closes already shifted by `commodities.publication_lag_days` (D-2 close), history ends Jan 2026. AGSI: gas day X is published ~18:00 CET on X+1 and revised later, but stamped X+2 00:00 UTC → lag 0 would use D-2 (published after the issue time) → lag 48 (floor 48) |
| `gas_load` | `sig_resload_x_gas` = residual load forecast (GW) × `ttf_gas` | 0 | EDA signal, built from default inputs only (`ttf_gas` is already stored with its 2-day lag); NaN before Oct 2020 (no Elia solar run) |
| `gas_regime` | `sig_gas_level` (bins at 25 / 50 / 100 €/MWh), `sig_gas_vs_90d` (gas ÷ its trailing 90-day mean) | 0 | EDA signal, `ttf_gas` only |
| — | `flag_*` | never | data-quality flags, never a feature |

**Hydro reservoirs.** The weekly value of week W is forward-filled from its stamp. Observed stamps
(Brussels time): FR Monday 01:00 ×210, Monday 00:00 ×175, Sunday 23:00 ×19; CH Monday 01:00 ×243,
Monday 00:00 ×164 — i.e. mostly Sunday 23:00 UTC; the earliest is Sunday 23:00 local, 1 h before Monday
00:00. Assumption: published at the latest at the end of the Thursday after W ends (Monday 00:00 of W +
264 h). Worst case, the first row using a value is the last hour of its day (issue = t − 37 h), so
h ≥ 264 + 1 + 37 = **302 h** (`features.hydro_min_safe_lag_h`), valid for any stamp from Sunday 23:00 on.
Simulated hour by hour over 2024–2025 with stamps at Sunday 23:00 / Monday 00:00 / Monday 01:00, the exact
minimum is 290 h. We use **336 h** (14 days).

**BE nuclear unavailability.** ENTSO-E has no BE outage messages before 2022, so `unav_BE_nuclear_mw` is
exactly 0 for every hour of 2019–2021: 0 means "unknown", not "no outage". It is set to NaN before
2022-01-01 (`valid_from`; first non-zero value: 2022-01-27; January 2022 zeros are consistent with
capacity − generation ≈ 0). Caveat: the series still looks under-recorded in H1 2022 (e.g.
Feb–Mar 2022: capacity − generation ≈ 1 GW while `unav_BE` ≈ 0; quarterly correlation 0.14 in Q1 2022 vs
0.8–0.98 in most later quarters), possibly outages announced before the first stored message — to be
checked on the raw messages (data side). `nuc_BE_gap_proxy_lag48 = cap_BE_nuclear − gen_nuclear(t−48 h)` covers the full
history; it also absorbs modulation and closures within a year (capacity is yearly).

**DST note.** Lags are row shifts on the UTC grid. On the 25-h autumn day, 23:00 − 24 h is 00:00 of the
same day D, which is not known at the D-1 issue time. For candidate features this is **handled by masking**:
`candidate_features()` sets a lagged value to NaN whenever the local date of t − h is not strictly before
the delivery date of t (1 row per year for 24 h lags, none for 48/168/336 h; tested hour by hour over 2025).
The default feature `price_da_lag24` is still affected (1 h/year) — follow-up, not changed here.

## 3. Pipeline

1. **Collect** — `energy-forecast fetch` → ENTSO-E (prices, load, generation, TSO forecasts), Open-Meteo (weather), Yahoo Finance (TTF), optional EUA CSV.
2. **Clean & validate** — `energy-forecast validate`:
   - continuous UTC hourly grid (avoids DST bugs), duplicates dropped
   - physically impossible values → NaN (price outside SDAC limits, negative load…)
   - gaps ≤ 3h interpolated, longer gaps left as NaN
   - price spikes & negative prices are **flagged, never removed** (they are real and are what we want to predict)
3. **Features** — calendar & Belgian holidays, price lags, actuals lags, D-1 price stats, rolling means, TSO forecasts, weather, residual load forecast, CCGT short-run marginal cost (gas/0.5 + 0.37 × CO2).
4. **Split** — chronological only. Walk-forward backtest: expanding training window, one month of test per fold, model refit each fold.
5. **Models** — baselines first, then linear, then tree ensembles (see `models/registry.py`).
   Every forecast then goes through `postprocess.apply_physical_limits`, the same in the backtest and live (D-37): production
   is never negative, and `gen_solar` is 0 in the hours when the sun stays below the horizon (position of the sun computed
   for the middle of Belgium, no data needed). `gen_total` is forecast by its own model and is not touched.
   Before that, wind and solar are averaged 50/50 with Elia's 11AM forecast (`models.elia_average`, D-38). With the observed weather of the
   backtest this makes wind look slightly worse (207 → 216 MW); with real weather forecasts it is better (262 → 249 with ECMWF, 288 → 252 with GFS).
   The baseline `elia_11am` is Elia's forecast alone: a yardstick for wind and solar, never trained nor averaged.
6. **Evaluate** — MAE (primary), RMSE, sMAPE, rMAE vs weekly naive, direction accuracy (hour-to-hour price moves), peak-hour hit rate.
   The backtest also splits them by market period (`split.backtest.periods`, `backtest_period_metrics.csv`), with the
   bias and the MAE as % of the mean level; `energy-forecast periods` redoes the split from saved predictions.
   Reading of the current run: `reports/market_periods.md`.
7. **Explain** — SHAP values of LightGBM: which drivers move the price.
8. **Deploy** — train on all history, predict tomorrow with live data, serve via FastAPI.

**Live forecast: complete and on time, or not issued.** `energy-forecast predict` stops with
`FORECAST NOT ISSUED: <reason>` (exit code 2, nothing saved) when:
- it is not between 11:00 and 12:00 Brussels on D-1 (checked at the start and again before saving);
- a data source fails;
- a target has no model, or its model reads `fc_*` (published ~18:00 on D-1);
- any model input has no value for any hour of D. Tomorrow's forecasts are checked before cleaning, so a
  hole is not interpolated. One exception: 24 h lags at the last hour of the 25-h autumn day.
The daily job tries at 11:11, 11:26 and 11:41. A retry keeps the ENTSO-E series that are already complete (downloaded less than
60 minutes before) and asks again for the others; weather, fuel prices and Elia are always read again.

`--off-schedule` skips only the time check, for tests, and saves under `forecast_<D>_off_schedule.*`.
The live run downloads the neighbour forecasts (D-33) and no other candidate source (D-24). Because of the rule above, a
missing neighbour or Elia value also stopped the price forecast: in 2026 to 20 December, 4 days had such a gap after cleaning, which
would have stopped 7 of 354 forecasts through the 24, 48 and 168 h lags. It happened on 1 January 2027 (no forecast for 2 January):
ENTSO-E had no German load, solar and total generation forecast for that day. Since D-39, a missing **neighbour** forecast is replaced
by the one for the same hour a week earlier, or two weeks if that one is missing too; the forecast file lists these inputs in
`estimated_inputs`. Without a value in those two weeks the run still refuses, as it does for every other input.
Measured cost: `reports/missing_neighbours/README.md`. Measured wind for D-2 has a single source, `ods031`, refreshed
in the morning: a late refresh also stops the forecast. The week-ahead and latest day-ahead wind of D-1 come from `ods086` live but
from `ods031` in training; whether the two agree has not been checked. Wind and solar for D come from Elia's near-real-time
datasets (`docs/DATA_SOURCES.md`).

**Live accuracy.** `energy-forecast score` compares each issued forecast with the values ENTSO-E publishes afterwards
(`src/energy_forecast/live_accuracy.py`; `live-accuracy.yml` runs it several times a day and publishes the release
`live-accuracy`). Same baselines and metrics as the backtest. Rules:
- only forecasts issued between 11:00 and 12:00 on D-1 count; days without one are listed as missed (and reported to Henri
  as a GitHub issue the same afternoon, `missing-forecast.yml`);
- a day is scored once all its hours are published (7 days after delivery, up to 4 may stay missing for good); production only
  after the delivery day is over. Unlike in the backtest, gaps in the real values are not interpolated;
- production is downloaded again until 7 days after delivery, because ENTSO-E revises it;
- the live MAE is set against the backtest of the same model: its year, best month and worst month. "In the backtest's range" means
  no higher than the worst month, from 7 scored days on. It is a reading aid, not a statistical test.

Check on past forecasts: `python scripts/replay_live_accuracy.py --predictions DIR` writes the predictions of a backtest (365 days,
run `20261225-0853-b5c8`; since D-38 wind and solar have their own runs, named in `reports/leaderboard.md`) as live files, scores them against `dataset.parquet` and stops unless MAE and rMAE equal the leaderboard.

**EDA (T11).** `python scripts/run_eda.py` runs the descriptive analysis in `src/energy_forecast/eda.py`
on `dataset_clean.parquet` (in Europe/Brussels local time) and writes `reports/eda/eda_summary.md`
plus figures in `reports/eda/`: price regimes (pre-crisis 2019 → Jun 2021, crisis Jul 2021 → Jun 2023,
post-crisis Jul 2023 →; fixed calendar cut points, not estimated change points), hourly profiles by
season and weekday/weekend, negative prices (per year, hour × month, conditional on the Elia 11AM
wind/solar forecasts), the merit order (price vs residual load forecast = `load_forecast` − Elia
11AM wind and solar, with a flagged `fc_*` fallback before Oct 2020) and same-hour correlations with
the core drivers. Gas statistics use `ttf_gas`, which is not TTF for most of the history (IMF monthly proxy to Sep 2021, THE VTP daily after, D-25); gas–price correlations are reported on daily means from Oct 2021 only. The report opens with the key insights. It is descriptive only: the `fc_*` series it
mentions remain baseline-only (D-16/D-29), and any driver it suggests still needs an ablation (D-15).
`notebooks/01_eda.py` uses the same functions interactively.

## 4. Known limitations / honesty notes

- **Weather in backtests**: the ERA5 archive is *observed* weather, while the live job reads a forecast. Measured with archived forecasts (ECMWF and
  GFS, Nov 2025 - Oct 2026): MAE +0 to 2% for the price, +1 to 2% for total production, +7 to 12% for solar, **+27 to 39% for wind** (207 → 262-288 MW, so
  no longer better than Elia's 11:00 forecast, 255). Read the wind and solar leaderboard as optimistic, and expect live scores above it.
  `reports/weather_forecast_cost/README.md`.
- **Regime changes**: the 2021-2023 energy crisis and the Belgian nuclear phase-down (several reactors closed 2022-2025; Doel 4 & Tihange 3 extended) change price dynamics. Consider training from 2023+ or adding regime features.
- **15-min MTU**: since Oct 2025, intra-hour price shape is lost by hourly averaging. Possible extension: predict 96 quarter-hours.
- **EUA carbon**: no free API → manual CSV for now.

- **P10-P90 price range** (D-36): calibrated on the latest months so that it holds 80% of hours *on average*. Over Nov 2025 - Oct 2026
  this gave 79%, between 67% and 92% depending on the month: a sudden change of regime is only followed after some weeks.
  `reports/range_calibration/README.md`.

## 5. Model selection rule

A model is promoted to production only if, on the walk-forward backtest:
1. its rMAE < 1 (beats weekly naive) **and** it beats `naive_day`;
2. for production targets, it beats `tso_forecast` (otherwise just use the TSO forecast).
   Proposed change, already in `train` (D-32): `tso_forecast` is only a reference, since it is published ~18:00
   on D-1 and cannot be issued live, so the best model usable at 11:00 is used instead;
3. its error is stable across months and market periods (check `backtest_fold_metrics.csv` and `backtest_period_metrics.csv`).

## 6. Reproducibility and noise

A backtest number depends on the code, the dataset, the seed, the model libraries and the operating system.
- **Libraries**: scikit-learn, LightGBM and XGBoost are pinned in `pyproject.toml` (D-34). With the same data and seed,
  XGBoost 3.2.0 and 3.5.0 give predictions that differ by 4 €/MWh on average per hour, about as much as a change of seed, for a similar MAE.
- **Dataset**: `data-latest` is overwritten every week, and sources revise their history. Each line of
  `reports/experiments.jsonl` records the dataset fingerprint, seed and versions. Different fingerprint = numbers not
  directly comparable. The old file itself is not kept, so the fingerprint shows a change but cannot undo it.
- **Seed noise**: over 6 seeds, the 12-month price MAE of XGBoost has a standard deviation of about 0.1 €/MWh (range up
  to 0.5). The seed does not give the same random draws on Windows and Linux. Do not read a single-seed difference
  below about 0.3 €/MWh as a result: compare several seeds, as `scripts/run_ablation.py --seeds 42 43 44` does.

Price XGBoost, recorded run `20261122-1954-8772` against the data of 20 Dec 2026 (6 seeds per case, Linux):

| MAE, €/MWh | XGBoost 3.2.0 | XGBoost 3.5.0 |
|---|---|---|
| Data of Nov 2026 | 18.11 (recorded run on Windows, seed 42: 17.99) | 18.16 |
| Data of 20 Dec 2026 | 18.27 | 18.34 |

The data effect (+0.17) comes from 28-31 Oct 2026. The November file held 0 MW for the Elia solar forecast on these
four days, because the forecast was not yet published when the data were downloaded. With the real forecast the model
predicts prices far too low there, so the error rises: the wrong input had hidden a model weakness. The gas series also
changed (THE and IMF, now mostly Yahoo TTF). All data changes outside these four days, gas included, net to about
-0.03 over the year, with larger opposite moves in single months. Every gas price used is dated D-2
or earlier, so it is known at 11:00 on D-1 in both files.
