# 2026-12-30 — Dashboard of the live results (T24)

Interactive; Henri asked for it. Branch `claude/project-thread-2i2he2`.

- **What:** `dashboard/app.py` (Streamlit, as planned in Notion T24 and the review of 16 Nov). Per delivery day and target: forecast, P10-P90
  range, real values, error per hour, cheapest 3 hours in a row. Since the start: average error against the backtest and the naive baseline,
  error per day, the published summary.
- **Data:** read from the public releases `live-accuracy` and `forecasts`, 10-minute cache. Scores are those of `live_accuracy.py`, never
  recomputed. A forecast newer than the last scoring run is read from its own file.
- **Dependencies:** `dashboard/requirements.txt` only. Streamlit stays out of the root file, which the live forecast job installs.
  Consequence: CI skips the 3 tests that open the page; the data tests run. Both ran locally.
- **Checked:** on the real files of 30 and 31 Dec, light, dark and phone width. The chart of error per day appears from the second scored day; its
  layout was checked with made-up scores, which are not in the repository.
- **Review:** the `reviewer` found baselines averaged over other days than the model, unmarked fallback and uncalibrated days, and "nan" tiles.
  Fixed with tests, as well as a half-published record and days missed by the scoring job.
- **Known limit:** on the 25-hour day the line chart draws both 02:00 hours at the same place; the table and the error bars show both.
- **Hosting:** put online by Henri on Streamlit Community Cloud on 30 Dec: https://energyprediction-hpcqjfwasvj2fmlmevjcey.streamlit.app/
