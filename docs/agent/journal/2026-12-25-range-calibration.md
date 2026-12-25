# 2026-12-25 — P10-P90 price range calibrated (D-36)

Interactive, project thread. Branch `claude/project-thread-rq4enb`. Henri: fix the range before running the model live.

- **What changed:** `calibration.py` (shifts, folds, metrics), `train` measures the shift on the latest 6 months + the current one and saves it in the
  model file and its JSON, `predict` applies it, `config.yaml > models.range_calibration`, `scripts/run_range_calibration.py`.
- **Result:** 66% → 79% of hours over the backtest year, pinball loss 4.15 → 3.98; variant chosen on the year before
  (`reports/range_calibration/README.md`).
- **D-36 is Proposed:** the config block is in the same pull request, which waits for Henri anyway.
- **Not done:** no live run tested (ENTSO-E is unreachable from cloud sessions).
