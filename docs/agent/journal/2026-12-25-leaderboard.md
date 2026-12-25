# 2026-12-25 — Leaderboard re-run on current data

Interactive; asked by the coordinator while Henri was away. Branch `claude/project-thread-bpnvja`.

- **Run:** `python -m energy_forecast backtest`, all targets and models, run `20261225-0023-aec6`. Data of 20 Dec 2026
  (fingerprint `2b79aa56678c`), seed 42, XGBoost 3.2.0, LightGBM 4.7.0, scikit-learn 1.9.1. Default features, without D-33.
- **Result:** the model picked by `train` is the same for every target.

  | Target | Model | MAE, November run | MAE now |
  |---|---|---|---|
  | Price (€/MWh) | XGBoost | 17.99 | 18.39 |
  | Wind (MW) | LightGBM | 207.0 | 206.6 |
  | Solar (MW) | LightGBM | 175.4 | 169.2 |
  | Total (MW) | ridge | 716.1 | 711.0 |

- **How firm:** XGBoost leads LightGBM on price by 0.10, within noise (95% interval −0.36 to +0.18). Ridge leads LightGBM
  on total by 34 MW, also not certain (−98 to +22). Wind and solar leads over XGBoost are small but hold. Intervals
  resample blocks of 7 days, one seed.
- **By period:** `reports/market_periods.md`. In July-October, ridge is level with XGBoost on price.
- **Next:** if D-33 is enabled for price, the ranking runs again on top of this one (ablation thread).
