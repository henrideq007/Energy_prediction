# 2026-12-31 — Follow-up to the average with Elia (D-38)

Interactive thread, branch `claude/project-thread-47yrx9`. D-38 accepted by Henri (merged PR 41).

- **First averaged live forecast** (for 1 Jan 2027): issued at 11:23 Brussels. Wind checked against Elia's published 11AM run: equal to the mean to 0.01 MW.
- **Leaderboard:** wind and solar re-run for the same test year, price and total rows kept from run `20261225-0853-b5c8`. The wind baselines are identical to
  the earlier run; the solar ones differ only by the night rule (D-37), so the data agree. `run_backtest` rewrites the whole leaderboard with the targets it is given: the rows were merged by hand.
- **New baseline** `elia_11am` (wind and solar). It is never picked by `train` and never averaged.
- **Live report:** the average against our model alone and Elia alone, on the same hours. The forecast for 1 Jan has `_own` but not `_elia`, so it starts on 2 Jan at the earliest.
