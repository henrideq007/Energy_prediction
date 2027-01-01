# When a neighbour's forecast is missing (D-39)

On 1 January 2027 no forecast was issued for 2 January: ENTSO-E had no German load, solar and total generation forecast for
1 January, which the price model reads (D-33). Question: what does the price forecast lose if these values are estimated instead?

`python scripts/check_missing_neighbours.py`, real data, 12 monthly walk-forward folds (Nov 2025 - Oct 2026), model `xgboost_gas_ratio`,
one seed. The gap is applied to **every** day of the year. Normal inputs: MAE 16.42 €/MWh, 66% of hours inside the raw P10-P90.

| Missing | Replacement | MAE, €/MWh | Change | Worst month |
|---|---|---|---|---|
| The three German series, previous day | **one week earlier** | **16.42** | **0.00** | +0.10 |
| | left blank | 16.50 | +0.08 | +0.45 |
| The same gap, seen 7 days later | **one week earlier** | 16.47 | +0.05 | +0.15 |
| Every neighbour, previous day | **one week earlier** | 16.49 | +0.07 | +0.94 |
| | left blank | 17.46 | +1.03 | +4.96 |
| Every neighbour, both days the model reads | **two weeks earlier** | 16.83 | +0.40 | +1.34 |
| | left blank | 19.02 | +2.60 | +7.58 |
| Model trained without neighbour forecasts | none needed | 16.80 | +0.38 | +0.99 |

**Chosen:** the same hour one week earlier, two at most. It costs the least, or close to it, in every case and needs no retraining.
Hours inside the raw P10-P90 stay at 66-67% with the replacement, so the range is not narrower than usual on such days.

Limits:
- A first run compared blanks, last week's values for the German gap and the model without neighbours on the same year; the rule was chosen after seeing it.
- One seed: changes below about 0.1 €/MWh are noise.
- A yearly average hides holidays: a holiday can be replaced by a working day, or the reverse.

All cases: `results.csv`.
