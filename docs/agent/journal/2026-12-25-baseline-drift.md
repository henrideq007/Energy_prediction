# 2026-12-25 — Why the price baseline moved from 17.99 to 18.34

Interactive, asked by Henri. Branch `claude/project-thread-bpnvja`.

- **Method:** November dataset and package versions read from Henri's laptop. XGBoost price backtest, 12 folds, for
  2 datasets x 2 environments x 6 seeds (24 runs, Linux). 18.34 reproduced exactly.
- **Results:** `docs/METHODOLOGY.md` section 6. Data +0.17 (standard error 0.03), library +0.06 (0.04), and the recorded
  Windows run is 0.12 below the 6-seed mean of its own data and versions.
- **Data effect:** putting the 0 MW solar forecast of 28-31 Oct back into the new data lowers the yearly MAE by 0.18.
- **Not proven:** that Windows alone explains 17.99 vs 18.30 at seed 42. The thread count does not matter (1, 2 and 4 give
  the same output); the random draws of the C++ library are the likely cause. It was not re-run on the laptop.
- **What changed:** pins in `pyproject.toml`, `backtest.provenance()` in `experiments.jsonl`, D-34 Proposed.
- **Left open:** re-run the leaderboard on current data. In the 20 Dec file the Elia solar forecast is still 0 MW on 8
  days of 2020-2023 with real production; the loader fix of 24 Dec does not reach cached years.
