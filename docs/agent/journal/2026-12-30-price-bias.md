# 2026-12-30 — Price forecasts running too low: can past errors correct them?

Interactive; Henri asked for improvements, the project coordinator picked this one. Branch `claude/project-thread-rlymj6`. Full reading: `reports/price_bias/README.md`.

- **Answer:** no lasting bias (-0.9, -2.1, -0.6 €/MWh over the two years and Nov-Dec 2026, weekly retraining). October 2026 was -11.0, November -1.5, December +0.4.
- **Tested:** six corrections from past errors, two training changes; rule committed before the run. None adopted; model and config unchanged.
- **Side result:** weekly retraining, as live, gives MAE 15.9 instead of 16.4 on monthly folds (Nov 2025 - Oct 2026, one seed).
- **Pitfall:** correct against a weekly replay, not the saved monthly predictions: over a quarter of the October bias came from the monthly refits.
