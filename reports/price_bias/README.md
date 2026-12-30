# Does the price model run too low, and can past errors correct it?

**It ran too low in October 2026, but not lastingly, and none of the eight corrections tested helps enough to adopt. The price model stays as it is.**

The question came from October 2026 (about 15 €/MWh too low in the monthly backtest) and from the first live forecast scored, 30 December (about 6 too low, one day).
Reproduce: `python scripts/run_price_bias.py --jobs 4` (dataset of 27 December 2026, about 50 minutes on 4 cores). Live price model, D-33 inputs, seed 42.

## The bias
Bias = forecast minus real, in €/MWh. The live model is retrained every Sunday, so this replay retrains every week too.

| Period | MAE | Bias | Bias 16:00-21:00 |
|---|---|---|---|
| Nov 2024 - Oct 2025 | 14.0 | -0.9 | -1.9 |
| Nov 2025 - Oct 2026 | 15.9 | -2.1 | -1.9 |
| 1 Nov - 27 Dec 2026 | 25.3 | -0.6 | +1.6 |

- **Slightly low on average, and not steady.** Monthly bias goes from -11.0 (October 2026) to +5.8 (July 2026), negative in 16 of 26 months. One month
  says nothing about the next (correlation -0.07).
- **October did not last:** -1.5 in November and +0.4 in December 2026. There is no lasting evening bias either.
- **Part of October came from the monthly backtest.** With weekly retraining, as live, its bias is -11.0 instead of -15.4.
  Over Nov 2025 - Oct 2026 the MAE is 15.9 instead of 16.4 with monthly retraining (one seed): the leaderboard, on monthly folds, probably makes the live setup look slightly worse than it is.
- **Yesterday's error says little about today's:** the correlation of daily mean errors is 0.21 from one day to the next, and about 0 from two days on.
  This is why corrections from recent errors have little to work with.

## Corrections tested
Definitions and the rule, both committed before the run (`c81823e`), are in `src/energy_forecast/price_bias.py`. A variant had to lower the MAE by 1% without a larger bias on the
selection year, then lower it by 1% and in 7 of 12 months on the next year, and do no harm in November-December 2026.

MAE in €/MWh; in brackets, change against today's model.

| Variant | Nov 2024 - Oct 2025 (select) | Nov 2025 - Oct 2026 (confirm) | Nov - Dec 2026 |
|---|---|---|---|
| **Today's model, weekly retraining** | 14.00 | 15.92 | 25.29 |
| + mean error of the last 7 days (`mean7`) | 14.72 (+0.72) | 16.34 (+0.42) | 27.30 (+2.01) |
| + mean error of the last 28 days (`mean28`) | 14.26 (+0.26) | 16.05 (+0.13) | 25.95 (+0.66) |
| + half of the 7-day error (`half7`) | 14.07 (+0.07) | 15.80 (-0.12) | 25.91 (+0.62) |
| + half of the 28-day error (`half28`) | 14.03 (+0.04) | 15.87 (-0.05) | 25.44 (+0.15) |
| + half of the 7-day error, per part of the day (`block7`) | 14.14 (+0.14) | 15.89 (-0.02) | 25.86 (+0.57) |
| + mix of past errors, weights learned (`learned`) | **13.83 (-0.16)** | 15.88 (-0.04) | 25.95 (+0.66) |
| **Today's model, monthly retraining** | 14.30 | 16.42 | 25.51 |
| recent hours count more in training (`recency`) | 14.45 (+0.15) | 16.70 (+0.28) | 27.67 (+2.16) |
| trained on the last 3 years only (`window3y`) | 14.52 (+0.22) | 16.80 (+0.38) | 31.26 (+5.75) |

- **`learned` is the only one to pass the selection year, and it fails both checks after it:** a gain of 0.3% where 1% was needed, 6 months of 12, and a higher error in November-December.
- All six help in October 2026 itself (22.7 → 21.3 to 22.1) and raise the error in November-December. Over the 26 months, five lose more elsewhere than they
  gain in October; `learned` ends slightly better (-0.05 €/MWh), far below the 1% required.
- Forgetting older years does not help, and is clearly worse in the expensive last two months.

95% intervals (blocks of 7 days) and evening bias are in `summary.csv`, the 26 months in `monthly.csv`; the script prints the correlations.

## Limits
- One seed. The six corrections share the same forecasts, so seed noise mostly cancels between them; for the two training changes, read differences under about 0.3 as noise (`docs/METHODOLOGY.md`, section 6).
- October 2026 was already known when the list was written; November-December was not.
- Observed weather (D-11). A bias coming from live weather forecasts cannot show here: only the live scores can tell.
- The larger problem in the last two months is the size of the errors (MAE 25), not their direction.
