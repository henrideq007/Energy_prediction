# 2026-12-30 — Is the solar forecast too high in winter?

Interactive; Henri asked for it. Branch `claude/project-thread-wnnjhr`. Full reading: `reports/solar_models/README.md`.

- **Trigger:** the live forecast for 30 December was 1.3 to 1.7 times Elia's around midday.
- **Answer:** no lasting winter bias (-23, +4, -30, -27 MW per hour over four winters, the last one to 26 December). On the 41 winter days when we were at
  least 1.3 times Elia, we were 7% above real production and Elia 27% below. On the 14 of them that we also forecast as dark (< 2,500 MWh): 33% too high, about 18 MW on average.
- **Tested:** five corrections, rule fixed before the run. None passes the selection year; the model and the config do not change.
- **Not covered:** the backtest uses observed weather, the live model a weather forecast. The daily live scores will show a bias from that.
- **Pitfall:** LightGBM ignores `OMP_NUM_THREADS`. For parallel fits, set `n_jobs=1` on the model, or four workers block each other.
