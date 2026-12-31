# Backtest leaderboard — run `20261231-1135-adb5` (data: synthetic)

Walk-forward, expanding window, monthly folds. Lower MAE/RMSE/rMAE is better; rMAE < 1 means the model beats the weekly seasonal-naive baseline.

Averaged with Elia's 11AM forecast, except the baselines (D-38). Elia's share: gen_wind 0.5, gen_solar 0.5

## gen_solar

| model | MAE | RMSE | rMAE | sMAPE % | DirAcc | PeakHit |
|---|---|---|---|---|---|---|
| ridge | 34.51 | 52.05 | 0.055 | 40.0 | 0.724 | 0.978 |
| lightgbm | 39.02 | 58.12 | 0.062 | 40.2 | 0.722 | 0.978 |
| tso_forecast | 216.04 | 374.66 | 0.346 | 41.4 | 0.655 | 0.772 |
| naive_day | 587.75 | 1008.98 | 0.941 | 56.3 | 0.503 | 0.543 |
| seasonal_naive_week | 618.87 | 1060.34 | 0.990 | 57.8 | 0.488 | 0.554 |

## gen_total

| model | MAE | RMSE | rMAE | sMAPE % | DirAcc | PeakHit |
|---|---|---|---|---|---|---|
| lightgbm | 161.49 | 210.60 | 0.484 | 1.6 | 0.813 | 0.761 |
| ridge | 161.84 | 202.50 | 0.485 | 1.6 | 0.808 | 0.848 |
| tso_forecast | 238.96 | 303.28 | 0.717 | 2.3 | 0.758 | 0.707 |
| seasonal_naive_week | 333.47 | 434.46 | 1.000 | 3.2 | 0.569 | 0.565 |
| naive_day | 560.57 | 683.05 | 1.681 | 5.5 | 0.568 | 0.522 |

## gen_wind

| model | MAE | RMSE | rMAE | sMAPE % | DirAcc | PeakHit |
|---|---|---|---|---|---|---|
| lightgbm | 114.72 | 144.52 | 0.181 | 33.8 | 0.856 | 0.750 |
| tso_forecast | 116.43 | 177.07 | 0.183 | 13.8 | 0.887 | 0.685 |
| ridge | 123.48 | 158.69 | 0.195 | 35.9 | 0.834 | 0.761 |
| naive_day | 584.20 | 741.15 | 0.921 | 87.0 | 0.502 | 0.130 |
| seasonal_naive_week | 634.50 | 795.21 | 1.000 | 91.0 | 0.488 | 0.174 |

## price_da

| model | MAE | RMSE | rMAE | sMAPE % | DirAcc | PeakHit |
|---|---|---|---|---|---|---|
| lightgbm | 9.64 | 13.47 | 0.427 | 14.7 | 0.710 | 0.402 |
| ridge | 14.26 | 20.67 | 0.631 | 22.5 | 0.698 | 0.348 |
| naive_day | 21.40 | 36.88 | 0.947 | 27.9 | 0.530 | 0.239 |
| seasonal_naive_week | 22.59 | 39.31 | 1.000 | 30.0 | 0.527 | 0.272 |
