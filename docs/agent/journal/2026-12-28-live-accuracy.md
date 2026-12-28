# 2026-12-28: live accuracy tracking (interactive, Henri's request)

- Found: `daily-forecast.yml` keeps the forecast files, but nothing compared them with the real values.
- Added `energy-forecast score` (`live_accuracy.py`) and the job `live-accuracy.yml`, approved by Henri on a decision card. The
  forecast job is not touched. Rules: `docs/METHODOLOGY.md`, "Live accuracy".
- Check (`scripts/replay_live_accuracy.py`): 365 days of backtest predictions replayed as live files give the leaderboard's MAE and rMAE for the four targets.
- Not tested: the ENTSO-E download inside the new job (unreachable from cloud sessions).
- Open: the forecast file does not name its model. The backtest reference assumes the model `train` picks today. Adding the name means
  changing `predict.py`, left alone before the first live run.
