# Do the models hold up when the market changes? (T55)

Real data, run `20261122-1954-8772` (the leaderboard run): 12 monthly walk-forward folds, Nov 2025 to Oct 2026. No model
was refitted: the split uses the hourly predictions saved by that run, which reproduce every recorded monthly MAE.
Full table: `backtest_period_metrics.csv`. Command: `python -m energy_forecast periods`.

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
- **The error doubled in March, before the main gas rise**, when daily price swings widened (mean within-day standard
  deviation 18 → 51 €/MWh). The pooled 17.99 describes neither half of the year: expect about 10 in a calm market and
  20–23 in a volatile one.
- **The tree models forecast too low once prices climb.** Over Jul–Oct XGBoost is 7.7 €/MWh too low on average (95%
  interval, resampling days: 4.3 to 11.3). In October alone it is 20.4 too low.
- **The lead over simpler models shrinks in H2.** Against `naive_day` the MAE ratio goes from 0.60 to 0.68. Against ridge
  the gain falls from 4.9 to 0.6 €/MWh, and that last gap is within noise (interval −2.3 to +1.1). Ridge has no average
  bias over H2. rMAE hides this, because the weekly naive also gets worse when prices trend.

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

- **Wind holds up**: LightGBM beats the TSO reference in all three periods.
- **Solar is steady**: LightGBM matches the TSO reference in winter and is 6–7% behind it afterwards.
- **Total production breaks on the nuclear outage.** Belgian nuclear output fell from about 2,070 MW to zero in the first
  days of April. In April the tree models forecast about 1,300 MW too high; ridge was 130 MW too high. Without April,
  LightGBM (619) and ridge (639) are close again over that spring. This supports ridge for the live total (D-32, Proposed).

## Limits
- One year, so each period is a single episode. Season, gas level and the nuclear outage change together; the split shows
  where errors rise, not which factor causes them.
- Weather is ERA5 (observed), so all errors are optimistic, in every period.
- Candidate follow-up, not tested: does a price model trained relative to the gas level, or a mix with ridge, reduce the
  low bias of H2? It needs its own backtest (D-15).
