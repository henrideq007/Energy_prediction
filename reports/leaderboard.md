# Backtest leaderboard — run `20261225-0853-b5c8` (data: real)

Walk-forward, expanding window, monthly folds. Lower MAE/RMSE/rMAE is better; rMAE < 1 means the model beats the weekly seasonal-naive baseline.

## gen_solar

| model | MAE | RMSE | rMAE | sMAPE % | DirAcc | PeakHit |
|---|---|---|---|---|---|---|
| tso_forecast | 167.93 | 353.29 | 0.277 | 18.4 | 0.940 | 0.921 |
| lightgbm | 169.22 | 358.47 | 0.279 | 69.8 | 0.915 | 0.890 |
| xgboost | 172.43 | 362.29 | 0.284 | 66.6 | 0.917 | 0.910 |
| ridge | 214.12 | 388.62 | 0.353 | 70.8 | 0.905 | 0.885 |
| naive_day | 492.92 | 1039.23 | 0.812 | 32.1 | 0.901 | 0.715 |
| seasonal_naive_week | 606.70 | 1251.14 | 1.000 | 38.1 | 0.886 | 0.688 |

## gen_total

| model | MAE | RMSE | rMAE | sMAPE % | DirAcc | PeakHit |
|---|---|---|---|---|---|---|
| tso_forecast | 565.68 | 839.45 | 0.435 | 8.8 | 0.796 | 0.641 |
| ridge | 711.00 | 891.79 | 0.547 | 11.2 | 0.796 | 0.726 |
| lightgbm | 745.39 | 953.10 | 0.573 | 11.7 | 0.782 | 0.751 |
| xgboost | 764.70 | 975.12 | 0.588 | 12.1 | 0.776 | 0.737 |
| seasonal_naive_week | 1300.80 | 1697.34 | 1.000 | 19.8 | 0.701 | 0.471 |
| naive_day | 1307.56 | 1647.44 | 1.005 | 20.2 | 0.711 | 0.545 |

## gen_wind

| model | MAE | RMSE | rMAE | sMAPE % | DirAcc | PeakHit |
|---|---|---|---|---|---|---|
| lightgbm | 206.57 | 285.68 | 0.153 | 22.9 | 0.711 | 0.677 |
| xgboost | 210.04 | 287.56 | 0.156 | 23.8 | 0.709 | 0.688 |
| tso_forecast | 243.58 | 340.10 | 0.180 | 26.6 | 0.743 | 0.710 |
| ridge | 253.51 | 332.13 | 0.188 | 33.0 | 0.704 | 0.649 |
| naive_day | 1258.80 | 1646.41 | 0.932 | 90.3 | 0.535 | 0.184 |
| seasonal_naive_week | 1350.62 | 1745.73 | 1.000 | 94.5 | 0.511 | 0.159 |

## price_da

| model | MAE | RMSE | rMAE | sMAPE % | DirAcc | PeakHit |
|---|---|---|---|---|---|---|
| xgboost_gas_ratio | 16.39 | 27.85 | 0.449 | 26.7 | 0.839 | 0.827 |
| xgboost | 17.94 | 29.22 | 0.491 | 27.8 | 0.828 | 0.825 |
| lightgbm | 18.12 | 29.43 | 0.496 | 28.0 | 0.829 | 0.814 |
| random_forest | 19.27 | 31.11 | 0.528 | 29.4 | 0.843 | 0.792 |
| ridge | 19.75 | 31.51 | 0.541 | 30.7 | 0.844 | 0.814 |
| naive_day | 28.87 | 46.65 | 0.791 | 40.7 | 0.802 | 0.641 |
| seasonal_naive_week | 36.51 | 57.60 | 1.000 | 47.7 | 0.805 | 0.644 |
