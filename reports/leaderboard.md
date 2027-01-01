# Backtest leaderboard — three runs (data: real)

Walk-forward, expanding window, monthly folds. Lower MAE/RMSE/rMAE is better; rMAE < 1 means the model beats the weekly seasonal-naive baseline.
Runs: `20261225-0853-b5c8` for price and total production (data to 21 December 2026), `20261231-1116-553b` for wind and `20261231-1116-aaf3` for solar
(data to 28 December 2026), same test year. The backtest uses observed weather: with past weather forecasts, wind is near 250 MW and solar near 173
(`weather_forecast_cost/README.md`).


Averaged with Elia's 11AM forecast, except the baselines (D-38). Elia's share: gen_wind 0.5, gen_solar 0.5

## gen_solar

| model | MAE | RMSE | rMAE | sMAPE % | DirAcc | PeakHit |
|---|---|---|---|---|---|---|
| lightgbm | 165.47 | 352.81 | 0.273 | 17.7 | 0.932 | 0.921 |
| xgboost | 166.62 | 353.48 | 0.275 | 18.0 | 0.932 | 0.918 |
| tso_forecast | 167.93 | 353.29 | 0.277 | 18.2 | 0.937 | 0.921 |
| elia_11am | 174.81 | 371.79 | 0.288 | 18.5 | 0.935 | 0.910 |
| ridge | 175.33 | 361.01 | 0.289 | 20.4 | 0.934 | 0.912 |
| naive_day | 492.92 | 1039.23 | 0.812 | 31.8 | 0.893 | 0.715 |
| seasonal_naive_week | 606.69 | 1251.14 | 1.000 | 37.2 | 0.881 | 0.688 |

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
| lightgbm | 216.41 | 303.59 | 0.160 | 24.0 | 0.738 | 0.677 |
| xgboost | 216.86 | 303.23 | 0.161 | 24.4 | 0.740 | 0.685 |
| tso_forecast | 243.58 | 340.10 | 0.180 | 26.6 | 0.743 | 0.710 |
| ridge | 244.05 | 334.23 | 0.181 | 27.0 | 0.734 | 0.674 |
| elia_11am | 255.10 | 360.73 | 0.189 | 27.4 | 0.737 | 0.658 |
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
