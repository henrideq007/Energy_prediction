# Do the price models get better when gas rises if they learn the price relative to gas, or are mixed with ridge?

**Relative to gas: yes.** A model of price ÷ running cost of a gas plant lowers the error by about 1.5 €/MWh over the year (8%), and by
about 2 €/MWh in July-October 2026. It holds for XGBoost and LightGBM, with and without the D-33 data; in the calm winter without D-33 the gain is
within noise.
**Mixing with ridge: little or nothing.** A half-half mix helps in July-October but costs as much in the calm winter, so the year is unchanged.
Learning the share of ridge from earlier months gains 0.2 to 0.3 €/MWh, and passes the rule only with D-33.

Real data (`dataset_clean.parquet` sha256 `5a2634938132`, release of 20 Dec 2026). 12 monthly walk-forward folds, Nov 2025 to Oct 2026,
expanding window, seeds 42, 43 and 44, pinned libraries (XGBoost 3.2.0, LightGBM 4.7.0), ERA5 weather (observed).

```bash
python scripts/publish_data.py restore
python scripts/run_gas_models.py --seeds 42 43 44     # about 65 minutes on 4 cores
```

**Without D-33** = the default features on `main`. **With D-33** = plus `nb_fc` and `elia_live`, the data PR 24 adds.

## Results, XGBoost
MAE in €/MWh. In brackets: change against XGBoost as it is today (negative = better) and its 95% interval, resampling blocks of 7 days.

| Model | Year, without D-33 | Jul-Oct, without D-33 | Year, with D-33 | Jul-Oct, with D-33 |
|---|---|---|---|---|
| XGBoost today | 18.36 | 24.62 | 17.93 | 23.79 |
| **Price ÷ gas cost** (`gas_ratio`) | **16.91** (-1.45 [-2.01, -0.92]) | **22.23** (-2.38 [-4.04, -0.94]) | **16.47** (-1.46 [-1.97, -0.98]) | **21.57** (-2.21 [-3.66, -0.90]) |
| Price − gas cost (`gas_spread`) | 17.85 (-0.52 [-0.96, -0.06]) | 23.74 (-0.88 [-1.87, +0.06]) | 17.55 (-0.38 [-0.81, +0.07]) | 23.31 (-0.48 [-1.27, +0.33]) |
| Half XGBoost, half ridge (`mix_ridge`) | 18.34 (-0.02 [-0.68, +0.56]) | 23.23 (-1.39 [-2.45, -0.43]) | 17.74 (-0.19 [-0.80, +0.38]) | 22.26 (-1.53 [-2.64, -0.54]) |
| Ridge share learned on earlier months (`mix_ridge_past`) | 18.18 (-0.18 [-0.38, +0.01]) | 23.84 (-0.78 [-1.17, -0.44]) | 17.69 (-0.24 [-0.47, -0.01]) | 22.90 (-0.89 [-1.28, -0.55]) |
| Half price ÷ gas cost, half ridge (`mix_gas_ratio_ridge`) | 17.68 (-0.68 [-1.48, +0.05]) | 22.19 (-2.43 [-4.11, -1.05]) | 17.07 (-0.86 [-1.64, -0.14]) | 21.25 (-2.54 [-4.17, -1.19]) |

Same months, whole year: ridge 20.59 (19.75 with D-33), `naive_day` 28.87, `seasonal_naive_week` 36.51. The gas-relative XGBoost has
rMAE 0.463 (0.503 today), direction accuracy 0.834 (0.833) and peak-hour hit 0.830 (0.809).
LightGBM agrees on the error: `gas_ratio` changes the year by -1.48 without D-33 and -1.43 with it. Its peak-hour hit does not
improve (0.816 → 0.808 without D-33). All variants, periods and metrics are in the CSV files.

By market period, change for `gas_ratio`:

| | Calm winter | Spring, negative prices | Rising gas |
|---|---|---|---|
| XGBoost, without D-33 | -0.16 [-0.59, +0.33] | -1.77 [-2.46, -1.10] | -2.38 [-4.04, -0.94] |
| XGBoost, with D-33 | -0.48 [-0.91, -0.03] | -1.67 [-2.45, -0.89] | -2.21 [-3.66, -0.90] |

## Rule, fixed and committed before the first run (`e5a84f2`)
PASS only if, for both boosting models: the mean monthly MAE goes down and most months improve (D-15), July-October improves, and the
mean still improves without October 2026.

| Variant | Without D-33 | With D-33 | Months improved, XGBoost / LightGBM (without · with D-33) |
|---|---|---|---|
| `gas_ratio` | **PASS** | **PASS** | 10 / 11 · 12 / 11 of 12 |
| `gas_spread` | PASS | PASS | 10 / 9 · 7 / 10 |
| `mix_ridge` | FAIL | FAIL | 6 / 6 · 6 / 6 |
| `mix_ridge_past` | FAIL | PASS | 5 / 4 · 7 / 8 |
| `mix_gas_ratio_ridge` | PASS | FAIL | 7 / 7 · 6 / 6 |
| `mix_gas_spread_ridge` | FAIL | FAIL | 5 / 6 · 6 / 6 |

## Reading
- **Not a fit to October.** Without October 2026 the mean monthly gain of `gas_ratio` is still -1.08 (XGBoost) and -1.10 (LightGBM), or
  -1.18 for both with D-33. All three seeds give a yearly gain of 1.3 to 1.6 €/MWh.
- **It adds to D-33.** The gain is the same with those data, so the two improvements add up: 18.36 → 16.47 for XGBoost.
- **October is better but not solved.** XGBoost was 24.5 €/MWh too low on average that month; the gas-relative model is still 16.1 too low
  (14.3 with D-33). Its October MAE goes from 30.8 to 25.5.
- **It is the relative price that helps, not the weighting.** Dividing by cost also gives less weight to the expensive 2022 crisis. A
  control with those weights on the ordinary price (`gas_weight`) does not improve XGBoost: +0.26 [-0.32, +0.82] over the year.
- **Ridge's advantage is mostly explained.** In July-October the gas-relative XGBoost beats ridge by 2.0 €/MWh [0.05, 4.2] without D-33;
  with D-33 the 1.6 lead is within noise, and so is LightGBM's lead (1.2 without D-33, 0.6 with it). Adding ridge to it does not help over the year (+0.77 [+0.22, +1.27] without D-33).
- **Mixing two tree models** (`mix_trees`, control) gives 18.28 without D-33: 0.09 better than XGBoost alone, 0.21 better than LightGBM alone.
  Averaging alone explains little of the gain.

## How it works
Cost = `ccgt_srmc` = gas ÷ 0.5 + 0.37 × carbon, already a default feature. Its gas and carbon closes date from D-2 or earlier, known at the
11:00 issue time. The daily value changes at 00:00 UTC, so the first one or two local hours of a day use the close before. The target and every price feature are divided by that cost, and the forecast is multiplied back.
Code: `src/energy_forecast/models/gas_relative.py`.

## Limits
- One year and one episode of rising gas. The ideas came from errors seen on these same months, so the gain may be somewhat optimistic.
- `gas_weight` was added after the first results. Its first version was wrong (weights so small that the trees could not split) and was
  replaced before this page was written; the other variants were not touched.
- Observed weather makes every error optimistic, for all models alike.
- The P10-P90 range is still too narrow (see below).

## Adoption (D-35, accepted by Henri on 25 Dec 2026)
`xgboost_gas_ratio` with the D-33 data is the price model from the first retrain after the merge. The full ranking (run `20261225-0853-b5c8`,
seed 42) gives 16.39 €/MWh, against 17.94 for XGBoost and 19.75 for ridge; `train` picks the first of that ranking.
Two checks, `python scripts/check_gas_switch.py` (seed 42, D-33 data, `switch_checks.csv`):

**P10-P90 range.** The two quantile models now also work on price ÷ gas cost. Rule fixed before the run: the lower pinball loss.

| Range models | Pinball loss | Hours inside (ideal 80%) | Below P10 / above P90 (ideal 10% each) | Mean width, €/MWh | Point forecast inside |
|---|---|---|---|---|---|
| Ordinary LightGBM | 4.58 | 65% | 13% / 22% | 40.4 | 93% |
| **Price ÷ gas cost** | **4.15** | 66% | 14% / 20% | 37.7 | 97% |

In July-October the loss also falls (5.58 → 4.95), but the narrower range holds slightly fewer hours (64% → 62%).
Better, but the range holds only two hours in three with either form. It should not be read as an 80% range until it is calibrated.
Calibration since done: `reports/range_calibration/README.md` (D-36).

**Fallback when the gas or carbon price is missing.** The model divides by that price, so `predict` then uses ordinary models trained without
gas and carbon, for all targets, and writes it in the forecast file. MAE over the year, normal → fallback: price 16.39 → 18.08 €/MWh, solar
169 → 170, wind 207 → 208, total 711 → 716 MW. Gas counts as missing after 10 days without a quote, carbon after 50.
Training leaves out the hours without a price; `backtest` stops if a test month has such hours.
