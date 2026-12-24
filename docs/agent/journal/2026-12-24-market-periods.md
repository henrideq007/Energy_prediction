# 2026-12-24 — T55: backtest metrics by market period

Interactive, started by Henri. Branch `claude/project-thread-8tux28`.

- **What changed:** `periods.py`, config `split.backtest.periods`, `backtest` writes `backtest_period_metrics.csv`, new
  command `periods` rebuilds it from saved predictions and refuses files that do not match `leaderboard.csv`.
- **Data:** hourly predictions of run `20261122-1954-8772` copied from Henri's laptop (they are not in git). No refit.
- **Results:** `reports/market_periods.md`. Price XGBoost MAE 10.5 / 19.9 / 23.4 €/MWh (calm winter / spring / rising
  gas), rMAE 0.49 / 0.49 / 0.50, bias −0.7 / −6.8 / −7.7 (October −20.4, July +4.6).
- **Suggested next step:** test a price model relative to the gas level, or a mix with ridge, against the low bias of May, June and
  October (D-15).
- **Reviewer verdict:** changes needed on the report wording and traceability, code correct. Fixed: monthly rows added,
  bias reading corrected, 7-day block intervals, optional period `end`, stale CSV removed.
