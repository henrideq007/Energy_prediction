# 2026-12-28 — No solar production at night (D-37)

Interactive; Henri asked for it. Branch `claude/project-thread-e8hfts`.

- **Flaw:** the solar model of 27 Dec gives 36 to 60 MW between 21:00 and 01:00 for the night of 28 to 29 Dec. Over the last backtest year it gives
  2.2 MW on average in the dark hours, 34 MW at most.
- **Fix:** `postprocess.apply_physical_limits`, used by `predict` and `run_backtest`: 0 when the sun stays below the horizon for the
  whole hour. The saved models stay valid.
- **Check of the rule on 2019-2026:** 31,448 dark hours, real production never above 0.97 MW.
- **Effect** (saved D-35 predictions, Nov 2025 - Oct 2026; no new backtest run):

  | Solar model | MAE before | MAE after | sMAPE before | sMAPE after |
  |---|---|---|---|---|
  | LightGBM (live) | 169.2 | 168.2 | 70% | 18% |
  | XGBoost | 172.4 | 170.7 | 67% | 18% |
  | ridge | 214.1 | 196.2 | 71% | 24% |
  | `tso_forecast` | 167.9 | 167.9 | 18% | 18% |

- **Small cost:** direction accuracy 0.915 → 0.914 (LightGBM), 0.917 → 0.914 (XGBoost): the forecast is now flat in hours when the real
  value moves by a fraction of a MW.
- **Not changed:** the hours around sunrise and sunset (43 MW at 16:00 on 28 Dec), and `gen_total`, which has its own model.
- **Tests:** 306 (304 in the full run, then two added after review and run with the files they touch).
