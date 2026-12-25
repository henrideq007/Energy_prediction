# 2026-12-25 — Price models when gas rises

Interactive, project thread. Branch `claude/project-thread-0hufaj`. Follow-up idea of `reports/market_periods.md` (T55).

- **What changed:** `models/gas_relative.py` (price relative to the gas-plant cost), registry names `*_gas_ratio|spread|weight` (in no config
  list), `gas_models.py` and `scripts/run_gas_models.py` (mixes, block intervals, rule).
- **Result:** `reports/gas_models/README.md`. Price ÷ gas cost passes: -1.45 €/MWh over the year, with or without D-33. Half-half mix with ridge: no gain over the year; share learned on earlier months: 0.2-0.3.
- **Accepted by Henri the same day (D-35)**, after PR #24 was merged. Second pull request: `config.yaml` model list, P10/P90 on the same scale,
  fallback models without gas and carbon (`train`, `predict`), full ranking, `scripts/check_gas_switch.py`. The range covers 66% of hours, not 80%.
- **Lesson:** sample weights must have mean 1; XGBoost's `min_child_weight` and the L2 penalties depend on their scale.
- **Reviewer verdict:** no leakage, figures reproduced from the cached fits; wording on the mix and a row-order guard asked for, both done. Second review: a missing carbon price stopped the retrain (fixed, tested); wording points done. **Not done:** no Drive update, no live run tested.
