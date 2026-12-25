# Do the signals suggested by the EDA improve the price model?

**No signal is adopted.** Residual load × gas fails the rule. The gas regime passes it alone, but its gain is small and uncertain, and it
fails on top of the data families already proposed (D-33). The renewable share is already a default feature, with no measurable effect.

Same method, months, models, seeds and rule as the data families ([`reports/ablation/README.md`](../ablation/README.md)): 12 monthly
walk-forward folds, Nov 2025 to Oct 2026, seeds 42, 43 and 44, `dataset_clean.parquet` sha256 `5a2634938132`, ERA5 weather (observed),
XGBoost 3.5.0, LightGBM 4.7.0. The baseline is identical to that run: XGBoost 18.38, LightGBM 18.49 €/MWh. Same months:
`naive_day` 28.87, `seasonal_naive_week` 36.51.

```bash
python scripts/publish_data.py restore
python scripts/run_ablation.py --seeds 42 43 44 --out ablation_signals --families gas_load gas_regime base-res_share_fc \
    nb_fc+elia_other nb_fc+elia_other+gas_regime nb_fc+elia_live+gas_regime
```

**Rule, fixed before the runs (D-15):** keep a signal only if the mean fold MAE goes down and most folds improve, for both models.

Each cell: effect of having the signal on MAE in €/MWh (negative = better) [95% interval, resampling days] · folds improved · effect
without October 2026.

| Signal | Definition | XGBoost | LightGBM | Verdict |
|---|---|---|---|---|
| `gas_load` | Residual load forecast × gas price | -0.12 [-0.39, +0.15] · 6/12 · +0.02 | -0.10 [-0.39, +0.18] · 7/12 · +0.02 | Drop |
| `gas_regime` | Gas price level (bins at 25, 50, 100 €/MWh) and gas price ÷ its 90-day mean | -0.07 [-0.18, +0.05] · 8/12 · -0.02 | -0.08 [-0.19, +0.04] · 8/12 · -0.04 | Drop (passes the rule, see below) |
| `res_share_fc` | (Wind + solar forecast) ÷ load forecast, tested by removing it | -0.03 [-0.15, +0.11] · 8/12 · -0.07 | -0.01 [-0.13, +0.11] · 6/12 · -0.03 | Drop by the rule; left in the default features |

Everything is known at the 11:00 issue time: the signals use the load forecast, the Elia 11AM wind and solar runs, and `ttf_gas`, which is
already stored with its 2-day publication lag.

In the CSV files, the `base-res_share_fc` rows show the MAE of the model without the column, while `dMAE` is still the effect of having it.

## Reading
- **Residual load × gas** moves single months a lot in both directions (from -1.6 to +1.0 €/MWh). February, March, June and October
  2026 improve for both models; January, July, August and September get worse. Without October 2026 the mean gain is gone.
- **Gas regime** passes the rule alone, so `summary.csv`, which applies it mechanically, says KEEP. It is not proposed, a judgement made
  after seeing the results, as for `nb_actual`:
  - both intervals include zero, and LightGBM improves with only one seed of three (XGBoost with all three);
  - on top of the proposed pair `nb_fc + elia_live` it changes MAE by -0.04 (XGBoost, 6/12 folds) and -0.08 (LightGBM, 7/12), so it
    fails the majority condition. On top of `nb_fc + elia_other`, XGBoost gains
    (-0.08, 7/12) but LightGBM gets worse (+0.04, 4/12).
- **Renewable share** was already in the default features, so adding it would test nothing. It is a ratio of columns the model already has.
  Removing it would simplify the model at no measurable cost, but would change the default features, so it is left as is.

## Limits
- The bins at 25, 50 and 100 €/MWh come from the EDA, which had seen the test months. That favours `gas_regime`, which is dropped anyway.
- Only these definitions were tested. Another gas signal could behave differently, for example a model of price relative to gas
  (suggested in [`reports/market_periods.md`](../market_periods.md)).
- The `nb_fc + elia_live` reference comes from `reports/ablation/fold_metrics.csv`, not from this folder.
- Gas prices are daily throughout this dataset. The EDA set the bins on an earlier version, with a monthly proxy before October 2021.
- Only the price target was tested.
- The runs used XGBoost 3.5.0, as the data-family runs did; the project now pins 3.2.0. Not repeated there, because the effects are within the noise.
