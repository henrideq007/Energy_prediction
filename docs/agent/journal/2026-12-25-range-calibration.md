# 2026-12-25 — P10-P90 price range calibrated (D-36)

Interactive, project thread. Branch `claude/project-thread-rq4enb`. Henri: fix the range before running the model live.

- **What changed:** `calibration.py` (shifts, folds, metrics), `train` measures the shift on the latest 6 months + the current one and saves it in the
  model file and its JSON, `predict` applies it, `config.yaml > models.range_calibration`, `scripts/run_range_calibration.py`.
- **Result:** 66% → 79% of hours over the backtest year, pinball loss 4.15 → 3.98; variant chosen on the year before
  (`reports/range_calibration/README.md`).
- **D-36 is Proposed:** the config block is in the same pull request, which waits for Henri anyway.
- **Full training on the real data:** 446 s in a cloud container for the price alone. Shift 0.227 x width (fallback 0.259), measured on 4,849 h.
- **Reviewer verdict:** approve, no leakage, figures recomputed. Fixed after it: scale `cost` with models that have no cost, a month without data
  cutting the calibration short, `range_calibrated` in the forecast JSON plus a warning, wording.
- **Lesson:** two test files that fit models slow each other down badly; give each its own cores (`taskset`).
- **Not done:** no live run tested (ENTSO-E is unreachable from cloud sessions).
