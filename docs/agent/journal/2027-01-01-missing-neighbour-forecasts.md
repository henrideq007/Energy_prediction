# 2027-01-01 — No forecast for 2 January: missing German inputs

Interactive thread, branch `claude/project-thread-pmefn9`, opened by the coordinator.

- **Cause:** not our code. The publication log shows German load and total generation forecasts for 1 January still "not published" at 22:31 on
  31 December, when France and the Netherlands were complete; the live run also found no German solar forecast. On 1 January at 16:04 the
  German load forecast for 2 January was missing too, although it is normally out by 10:35 the day before.
- **Why it stopped everything:** the price model reads neighbour forecasts with 24 and 168 h lags (D-33) and a live run refused any hole.
- **Fix (D-39, Proposed):** reuse the same hour one week earlier, two at most. Comparison in `reports/missing_neighbours/README.md`.
- **Checked:** replay with the models of the release `models-latest` on 22 and 24 December with the same hole: forecast issued, production unchanged.
- **Not done:** no forecast was made afterwards for 2 January. 2 January stays a missed day in the live record.
- The last try of the day also met a weather download timeout (60 s, no retry). Not changed here: the first try would have succeeded.
