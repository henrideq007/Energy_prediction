# 2026-12-24 — T20 (first part): make the live forecast trustworthy

Interactive, started by Henri. Branch `claude/project-thread-g30v1l`.

## Confirmed before the fix
- `daily-forecast.yml`: every scheduled run was skipped; none was created between 11:00 and 12:00 Brussels.
- `ods031` has no usable wind for tomorrow, only rows frozen at an older forecast (up to 707 MW off).
- Solar: `ods209` returned 0 for every hour of 2026-12-21 when read at 11:42 on 2026-12-20 (sum of nulls).
- `models-latest`: gen_solar and gen_total are `tso_forecast`, hence last week's values at 11:00.

## Done
- See METHODOLOGY §3 (live rules), DATA_SOURCES (Elia live data), D-32 (Proposed).
- Elia yearly cache: a year whose actuals stop before 31 December is downloaded again; the cached file is kept if that fails. Without this, the first run of
  January 2027 would have frozen 2026 at its last December download.

- `daily-forecast.yml` (Henri's approval on a decision card, 2026-12-24): requested every hour, waits for 11:11, retries at
  11:26 and 11:41, fails visibly after a refusal. Still switched off.

## Checked
- Workflow gate and wait loop run with a simulated clock (starts from 05:59 to 17:30), not yet on GitHub.
- Replay of 2 to 18 Dec 2026 on `data-latest`, with later data blanked and models trained up to 30 Nov: 17 of 17 days
  issued, 24 hours, four targets. (One-off script, no accuracy claim.)
- Same replay without tomorrow's wind: refused, naming the wind input.
- Elia queried live at 21:47 Brussels: wind and solar complete for 2026-12-25.

## Still open
- One real run between 11:00 and 12:00 on GitHub Actions, after a retrain.
- THE gas yearly cache (`commodities.gas_from_the`) has the same end-of-year problem as the Elia one (not changed).

## Added 2026-12-26
- One hourly cron line gave 3 starts on 25 Dec (daily-forecast and publication-times alike). `daily-forecast.yml` now has one
  line per hour. Expected to restore most starts, from the 14-line history of publication-times; not proven until merged.
