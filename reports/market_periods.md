# Do the models hold up when the market changes? (T55)

## Update, 25 Dec 2026: run `20261225-0853-b5c8`, with the gas-relative price model (D-35)
Same data and inputs as the run below, one more price model. `backtest_period_metrics.csv` holds this run for price and total; its
wind and solar rows were re-run on 31 Dec with the Elia average (D-38).

| Price, MAE in €/MWh | `calm_winter` | `spring_negative` | `rising_gas` | Bias, October 2026 |
|---|---|---|---|---|
| `xgboost_gas_ratio` | 9.79 | 17.82 | 21.41 | −14.2 |
| XGBoost | 10.30 | 19.72 | 23.61 | −20.6 |
| Ridge | 14.72 | 21.26 | 23.16 | −5.2 |

- **It is the best model in every period.** Its lead on ridge in July-October (1.7) is within noise (95% interval −0.3 to +3.9,
  `gas_models.block_ci` on the hourly predictions, blocks of 7 days).
- **October is still forecast too low**, by less than before.

## Earlier update, same day: run `20261225-0019-7069`, with the price inputs of D-33
The price models now also use the neighbour forecasts and other Elia runs (D-33). Data of 20 Dec 2026, pinned libraries;
`backtest_period_metrics.csv` held this run in commit `c489594`. Production is unchanged. Price, MAE in €/MWh (previous run
`20261225-0023-aec6`, without D-33, in brackets):

| Period | XGBoost | LightGBM | Ridge |
|---|---|---|---|
| `calm_winter` | 10.30 (10.55) | 10.36 (10.54) | 14.72 (15.44) |
| `spring_negative` | 19.72 (19.98) | 19.58 (19.64) | 21.26 (21.94) |
| `rising_gas` | 23.61 (24.47) | 24.25 (25.10) | 23.16 (24.28) |

- **The new inputs help in every period**, for the three models, and most in July-October. Random forest does not gain.
- **Ridge is level with XGBoost in July-October**: 0.5 €/MWh better, within noise (95% interval −1.6 to +2.5, blocks of 7 days).
- **The low bias in October shrinks but stays large**: −20.6 for XGBoost (−23.8 before).

## Earlier update, same day: run `20261225-0023-aec6`, without D-33
The ranking was re-run on the data of 20 Dec 2026 with the pinned libraries, and `backtest_period_metrics.csv` held
that run in commit `2833140`. The rest of this page describes the November run, kept as written. Price, MAE in €/MWh (November run in brackets):

| Period | XGBoost | LightGBM | Ridge |
|---|---|---|---|
| `calm_winter` | 10.55 (10.49) | 10.54 (10.57) | 15.44 (15.38) |
| `spring_negative` | 19.98 (19.88) | 19.64 (19.85) | 21.94 (22.45) |
| `rising_gas` | 24.47 (23.43) | 25.10 (23.79) | 24.28 (24.05) |

- **XGBoost no longer leads ridge in July-October**: the difference is +0.2 €/MWh (95% interval −1.9 to +2.4, blocks of
  7 days). It was −0.6 in the November run, already within noise.
- **The low bias in October is a little larger**: −23.8 for XGBoost (−20.4 before). November's data had a solar forecast
  of 0 MW on 28-31 Oct, which hid part of it (`docs/METHODOLOGY.md` section 6).
- **Solar improves in the same period** with the corrected forecast: LightGBM 180 MW (198 before), level with
  `tso_forecast` (187) within noise. The other readings below still hold.

# November run

Real data, run `20261122-1954-8772` (the leaderboard run until 25 Dec 2026): 12 monthly walk-forward folds, Nov 2025 to Oct 2026. No model
was refitted: the split uses the hourly predictions saved by that run, which reproduce every recorded monthly MAE.
Full table, by period and by month: `backtest_period_metrics.csv` as of commit `f22c597`. Command: `python -m energy_forecast periods`; it needs the
`predictions_<target>.parquet` files of the run in `reports/`, which are not in git (`backtest` writes them). The intervals,
the within-day deviation and the gas, negative-price and nuclear figures were computed separately from the same files and
the dataset of that run.

| Period | Months | Gas, monthly mean (€/MWh) | Mean price (€/MWh) | Negative hours |
|---|---|---|---|---|
| `calm_winter` | Nov 2025 – Feb 2026 | 29–36 | 91.5 | 0.1% |
| `spring_negative` | Mar – Jun 2026 | 45–51 | 93.8 | 7.5% |
| `rising_gas` | Jul – Oct 2026 | 52–84 | 142.2 | 2.9% |

The periods are whole calendar months in `config.yaml`. They follow the gas and negative-price tables of the EDA, not the
model errors, but they were drawn after the year was known.

## Price (€/MWh)

| Period | XGBoost MAE | LightGBM MAE | Ridge MAE | `naive_day` MAE | Weekly naive MAE | XGBoost rMAE | XGBoost / `naive_day` | XGBoost MAE, % of price | XGBoost bias |
|---|---|---|---|---|---|---|---|---|---|
| `calm_winter` | **10.49** | 10.57 | 15.38 | 17.45 | 21.63 | 0.485 | 0.60 | 11.5% | −0.7 |
| `spring_negative` | 19.88 | **19.85** | 22.45 | 34.48 | 40.65 | 0.489 | 0.58 | 20.2% | −6.8 |
| `rising_gas` | **23.43** | 23.79 | 24.05 | 34.44 | 46.92 | 0.499 | 0.68 | 16.5% | −7.7 |

Bias = mean of forecast minus actual; negative means too low. Percentages use the mean absolute price.

**Holds up**
- XGBoost and LightGBM beat both naive baselines in every period, and their error stays near half that of the weekly naive.

**Does not hold up**
- **The error nearly doubled between winter and spring** (10.5 → 19.9). The step came in March (9.6 in February, 16.3 in
  March), when gas jumped from 36 to 51 and daily price swings widened (mean within-day standard deviation 18 €/MWh in
  winter, 51 in spring). The pooled 17.99 describes neither regime: monthly MAE was 9.5–11.4 until February and 16.3–27.9
  after.
- **The tree models tend to forecast too low from May on**, and most clearly in October, the month with the highest prices.
  It is not a steady H2 effect: July went the other way, and without October the H2 bias is −3.4, within noise.
- **The lead over simpler models shrinks in H2.** Against `naive_day` the MAE ratio goes from 0.60 to 0.68. Against ridge
  the gain falls from 4.9 to 0.6 €/MWh, which is within noise (95% interval −2.5 to +1.3). rMAE hides this, because the
  weekly naive also gets worse when prices trend.

Month by month (€/MWh):

| 2026 | Jan | Feb | Mar | Apr | May | Jun | Jul | Aug | Sep | Oct |
|---|---|---|---|---|---|---|---|---|---|---|
| XGBoost MAE | 11.3 | 9.6 | 16.3 | 18.5 | 17.7 | 27.2 | 23.3 | 18.4 | 24.2 | 27.9 |
| Ridge MAE | 17.6 | 12.7 | 18.0 | 21.8 | 18.0 | 32.3 | 24.7 | 18.7 | 25.0 | 27.8 |
| XGBoost bias | −3.7 | +5.2 | −3.5 | −1.3 | −9.4 | −13.2 | +4.6 | −4.9 | −10.1 | −20.4 |
| Ridge bias | +2.2 | −1.8 | −1.3 | +0.4 | −5.6 | −18.5 | +4.4 | +2.5 | −0.3 | −6.3 |

XGBoost bias over H2: −7.7, 95% interval −12.7 to −2.4. Ridge averages zero there only because its months offset each other.
Intervals resample blocks of 7 consecutive days.

## Production (MAE in MW)

| Target | Model | `calm_winter` | `spring_negative` | `rising_gas` |
|---|---|---|---|---|
| Wind | LightGBM | **268** | **184** | **170** |
| | `tso_forecast` | 307 | 222 | 203 |
| Solar | LightGBM | 108 | 219 | 198 |
| | XGBoost | **108** | 223 | 199 |
| | `tso_forecast` | 110 | **206** | **187** |
| Total | ridge | 731 | 676 | 741 |
| | LightGBM | 701 | 811 | 739 |
| | XGBoost | 684 | 853 | 761 |
| | `tso_forecast` | **546** | **523** | **628** |

`tso_forecast` is published around 18:00 on D-1, after our 11:00 issue time: it is a reference, not a usable model (D-29).
Every model shown beats `naive_day` and the weekly naive in every period (naive rows in the CSV).

- **Wind holds up**: LightGBM beats the TSO reference in all three periods, but it uses observed weather and the TSO does not.
- **Solar is steady**: LightGBM matches the TSO reference in winter and is 6–7% behind it afterwards.
- **Total production breaks on the nuclear outage.** Belgian nuclear output fell from about 2,070 MW to zero in the first
  days of April. In April the tree models forecast about 1,300 MW too high; ridge was 130 MW too high. Output came back in October. Without April,
  LightGBM (619) and ridge (639) are close again over that spring. This supports ridge for the live total (D-32, Proposed).

## Limits
- One year, so each period is a single episode. Season, gas level and the nuclear outage change together; the split shows
  where errors rise, not which factor causes them.
- Weather is ERA5 (observed), so all errors are optimistic, in every period.
- Candidate follow-up, not tested: does a price model trained relative to the gas level, or a mix with ridge, reduce the
  low bias seen in May, June and October? It needs its own backtest (D-15).
