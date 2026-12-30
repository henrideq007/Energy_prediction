# 2026-12-30 — Gas and weather caches at the end of the year

Interactive; Henri asked for it. Branch `claude/project-thread-y5igjw`.

- **Flaw, gas:** `gas_from_the` reused the file of any past year, whatever its last day. The published 2026 file stops on 26 Dec, and the next
  weekly refresh is on Sunday 3 Jan 2027: 27-31 Dec would never have been downloaded. Yahoo normally covers the trading days among them, so
  the loss was Sunday 27 Dec for certain, and more on days when Yahoo has no close.
- **Flaw, weather (same cause):** the archive is read up to 6 days ago. On 3 Jan the job would have saved 2026 up to 28 Dec as a complete
  year, so 29-31 Dec would have been missing from the dataset from 10 Jan on, once the live tail no longer reaches back to them.
- **Flaw, JAO (found in review):** the same freeze per month. Nov 2026 stops on 4 Nov, so `fb_BE_*` is missing from 5 to 30 Nov in the
  dataset; December would have stopped on 28 Dec. Candidate columns only: no model uses them.
- **Fix:** a JAO month is reused only if it holds its last day, which also repairs November at the next weekly run. A gas year is final only once it holds 31 Dec, and a new download is merged over the known days. A weather year is
  saved and reused only when the request covers 1 Jan to 31 Dec, and saved only if the last day has no gap.
- **Not affected:** the daily live forecast, which starts from an empty cache each morning. Elia already had this check.
- **Check:** the published caches of 2019-2025 are complete (gas from Oct 2021), so nothing already trained on was hit. With the real files only
  2026 and 2027 are asked again. THE is not reachable from the cloud session: the request itself is unchanged, and the 2025 file shows it
  returns 31 Dec. The first real proof is the weekly run of 3 Jan (gas), then 10 Jan (weather).
- **Tests:** `tests/test_year_end_cache.py`, 4 tests that fail on the old code.
