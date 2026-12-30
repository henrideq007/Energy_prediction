# 2026-12-30 — Warn when a daily forecast is missing

Interactive; Henri asked for improvements on 2026-12-30.

- **Before:** a missed day appeared only in the live accuracy summary. GitHub reports failed runs, but says nothing when it
  starts no run in time or when a run ends without publishing.
- **Change:** `missing-forecast.yml` looks at the release `forecasts` after 12:10 Brussels. If the forecast of the next day is not there, it opens
  one issue assigned to Henri with the reason the job gave. It runs after each run of the forecast job and on six schedule lines.
- **Choices:** a day is reported once, even after its issue is closed; the day before is checked too, in case no check ran in time; an
  error while reading GitHub fails the run instead of counting as a missing forecast; silent while `DAILY_FORECAST_ENABLED` is off.
- **Checked:** unit tests; read-only against the real repository: nothing missing today, and the right issue text when the forecast of
  31 Dec is hidden from the script. Not checked: that the notification reaches Henri (needs the merge, then "Run workflow" with "test" ticked),
  and the reason on a real refusal (no live run has failed yet).
- **Limit:** if GitHub Actions itself is down all day, the warning comes only once it is back. GitHub also switches
  off schedules after 60 days without activity in the repository, which would stop both the forecast and this check.
- **Review:** the `reviewer` agent asked for a safer check against duplicate issues and for ignoring runs of forks; both done.
