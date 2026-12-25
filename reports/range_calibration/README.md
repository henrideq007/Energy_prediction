# Making the P10-P90 price range hold 80% of hours

**Result:** after calibration the range holds 79% of hours over Nov 2025 - Oct 2026, against 66% before. It is closer to 80% in every
one of the 12 months except May. The price is a wider range: 50 €/MWh on average instead of 38. The point forecast does not change.

`python scripts/run_range_calibration.py` (LightGBM quantile models, seed 42, data of 20 Dec 2026, D-33 inputs) → `results.csv`.

## Why it was too narrow
The P10 and P90 models were used exactly as fitted. They know the errors on the prices they were trained on, not the larger errors on
new months, and nothing checked the difference.

## The fix (D-36)
At every training, the two models first forecast the latest 6 complete months and the current one, each month from the data
before it. That shows how far outside the range prices really fell. Both ends then move outwards by the same multiple of the range's
own width, the one that puts 80% of these hours inside. Uncertain hours therefore move more than calm ones.
Method: conformalised quantile regression (Romano, Patterson and Candès, 2019). Code: `src/energy_forecast/calibration.py`.

## How it was chosen
18 variants: shift counted in €/MWh, in gas-plant cost or in range width; measured on 3, 6 or 12 months; one shift for both ends
or one per end. Every month is calibrated on earlier months only. Both rules were fixed before the results were seen:
1. **Choice, on Nov 2024 - Oct 2025:** among the variants that hold 77-83% of hours, the lowest pinball loss (the usual score for a
   range: it penalises misses and needless width). The best variants are close: 3.44 to 3.53, against 3.64 without calibration.
2. **Check, once, on Nov 2025 - Oct 2026:** adopt if closer to 80% at no worse pinball loss.

| Check year, ideal in brackets | Inside (80%) | Below P10 / above P90 (10% each) | Mean width, €/MWh | Pinball loss | Month by month |
|---|---|---|---|---|---|
| Before | 66% | 14% / 20% | 37.7 | 4.15 | 56-80% |
| **Calibrated** | **79%** | 9% / 13% | 49.6 | **3.98** | 67-92% |
| July-October, before | 62% | | | 4.95 | |
| **July-October, calibrated** | **78%** | | | **4.66** | |

**Fallback models** (no gas or carbon price that day): 63% → 78%, pinball loss 4.67 → 4.44, with the same settings. For them the rule would have
picked a shift in €/MWh (77%, 4.41); the difference is small, so one setting serves both.

## Limits
- **80% is an average, not a promise for each day.** June 2026 held 67% and May 92%. When the market changes quickly, the range follows
  with a delay of weeks.
- **Prices still escape upwards more often** (13%) than downwards (9%), because the model was too low while gas was rising.
- Observed weather makes the backtest errors, hence the range, slightly optimistic (`docs/METHODOLOGY.md`, section 4).
- Live training runs weekly and includes the current month; the backtest calibrates once a month, on complete months only.
