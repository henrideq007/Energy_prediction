# Which extra data improves the price model? (T56)

Real data, 2019-01 to 2026-12 (release `data-latest` of 2026-12-20, `dataset_clean.parquet` sha256 starts with `5a2634938132`). Test: 12 monthly walk-forward folds, Nov 2025 to
Oct 2026, expanding window. Each family is added alone to the default features, with the publication lags of D-30.
Weather is ERA5 (observed), as in the main backtest. Command:

```bash
python scripts/publish_data.py restore
python scripts/run_ablation.py --seeds 42 43 44 --families xch nb_actual nb_fc fb unav cap hydro_res wfr elia_other \
    elia_live cmd nb_fc+elia_other nb_actual+nb_fc+elia_other nb_fc+elia_live
```

Baseline MAE (mean of 3 seeds): XGBoost 18.38, LightGBM 18.49 €/MWh. Same months: `naive_day` 28.87,
`seasonal_naive_week` 36.51.

**Rule, fixed before the runs (D-15):** keep a family only if the mean fold MAE goes down and most folds improve, for both models.

Each cell: change in MAE in €/MWh (negative = better) [95% interval, resampling days] · folds improved · change without October 2026.
The change is the mean of the 12 monthly changes; the interval is for all test hours pooled (they differ by 0.01 at most).

| Family | Data | XGBoost | LightGBM | Verdict |
|---|---|---|---|---|
| `nb_fc` | Neighbour forecasts (load, wind, solar, generation) | -0.32 [-0.54, -0.12] · 8/12 · -0.14 | -0.34 [-0.55, -0.16] · 7/12 · -0.14 | **Keep** |
| `elia_other` | Other Elia runs (week-ahead, latest day-ahead, measured) | -0.31 [-0.47, -0.15] · 9/12 · -0.20 | -0.29 [-0.49, -0.11] · 10/12 · -0.25 | **Keep** |
| `elia_live` | `elia_other` without the closed solar week-ahead run | -0.30 [-0.47, -0.14] · 9/12 · -0.20 | -0.35 [-0.53, -0.16] · 9/12 · -0.25 | **Keep** (usable live) |
| `nb_actual` | Neighbour actual load, FR nuclear generation | -0.10 [-0.25, +0.03] · 8/12 · +0.01 | -0.04 [-0.17, +0.09] · 8/12 · -0.00 | Drop (passes the rule, see below) |
| `unav` | Nuclear unavailability BE, FR | -0.03 [-0.18, +0.13] · 6/12 · +0.04 | -0.15 [-0.30, -0.01] · 7/12 · -0.08 | Drop |
| `hydro_res` | Hydro reservoirs FR, CH | -0.06 [-0.17, +0.07] · 5/12 · +0.01 | -0.15 [-0.26, -0.04] · 9/12 · -0.12 | Drop |
| `cap` | BE installed capacity | +0.05 [-0.06, +0.16] · 7/12 · +0.03 | -0.14 [-0.25, -0.03] · 8/12 · -0.15 | Drop |
| `wfr` | French temperature | -0.06 [-0.21, +0.08] · 5/12 · -0.03 | -0.09 [-0.25, +0.07] · 8/12 · -0.11 | Drop |
| `xch` | Scheduled cross-border exchanges | -0.06 [-0.19, +0.07] · 5/12 · +0.02 | -0.04 [-0.16, +0.09] · 6/12 · +0.01 | Drop |
| `fb` | JAO flow-based net position | +0.17 [+0.03, +0.34] · 4/12 · +0.16 | -0.02 [-0.15, +0.12] · 6/12 · -0.01 | Drop |
| `cmd` | Coal price | +0.35 [+0.08, +0.63] · 7/12 · +0.47 | -0.05 [-0.16, +0.06] · 6/12 · -0.01 | Drop |
| `nb_fc+elia_other` | nb_fc + elia_other | -0.38 [-0.61, -0.18] · 9/12 · -0.17 | -0.45 [-0.67, -0.23] · 7/12 · -0.23 | Keep (not usable live) |
| `nb_fc+elia_live` | **nb_fc + elia_live** | -0.45 [-0.67, -0.24] · 9/12 · -0.23 | -0.34 [-0.56, -0.13] · 7/12 · -0.15 | **Adopted (D-33)** |
| `nb_actual+nb_fc+elia_other` | nb_fc + elia_other + nb_actual | -0.40 [-0.66, -0.17] · 9/12 · -0.18 | -0.28 [-0.51, -0.07] · 8/12 · -0.09 | No gain over the pair |

## Reading
- `nb_fc` and `elia_other` are the only families whose interval stays below zero for both models.
- **Solar week-ahead run.** Elia closed its dataset (ods032): no value after 2026-10-25, and the successor has none. A live model
  cannot use it, so `elia_live` (same family without that column) was tested after the first results. It keeps the gain, and
  `nb_fc + elia_live` was adopted (D-33): about 2% lower MAE than the baseline.
- `nb_actual` passes the rule, so `summary.csv` (which applies it mechanically) says KEEP. It is still not proposed, a
  judgement made after seeing the results: both intervals include zero, the gain vanishes without October 2026, and adding it
  to `nb_fc + elia_other` makes LightGBM worse.
- October 2026 is the hardest month (highest error) and carries much of the gain. The adopted pair still helps without it, by
  roughly half as much.
- `cmd` is a weak test: the coal series is missing for 82% of the test hours (Yahoo history ends in Dec 2025).
- `wfr` uses observed weather, so its result is optimistic; it is dropped anyway.

## Confirmation on the training versions (2026-12-25)
The runs above use XGBoost 3.5.0; the laptop, CI and the weekly retrain use 3.2.0. Same test with XGBoost 3.2.0 and scikit-learn
1.9.1, 3 seeds: 18.36 → 17.93, change −0.43 [−0.64, −0.22], better in 10 of 12 months, −0.29 without October. The four
abnormal days of 28 to 31 October account for only 0.02 of the 0.43. LightGBM is 4.7.0 in both environments and was not re-run.
Command: `python scripts/run_ablation.py --seeds 42 43 44 --models xgboost --families nb_fc+elia_live`; by month in
`confirmation_xgboost320_folds.csv`.

## Limits
- The families were chosen on the same 12 months that measure them, so the combined gains are slightly optimistic.
- **Baseline drift.** With the usual seed (42) the XGBoost baseline is 18.34, against 17.99 in the recorded run
  `20261122-1954-8772`. A separate check attributes most of it to corrected Elia solar forecasts for 28 to 31 October 2026 (stored
  as 0 MW in the November file) and to chance. All comparisons above are within one dataset and one environment.
- Publication times of the neighbour forecasts and Elia runs are assumed (D-30), with a conservative 24 h lag, until T53.
- Only the price target was tested.
