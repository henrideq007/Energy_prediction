# 2026-12-30 — Live job: keep the ENTSO-E downloads between tries

Interactive; Henri asked for it on 2026-12-30.

- **Problem:** the first two live runs (29 and 30 Dec) succeeded on the first try but took 15 and 11 minutes, nearly all of it
  ENTSO-E (18 series, 30-140 s each). A refused try started the downloads from zero, so three tries only just fit before noon.
- **Change:** in a live run, `_cached_fetch` keeps a chunk downloaded less than 60 minutes ago when it holds every hour the models
  read over the last 8 days (forecast load: through D; prices and TSO forecasts: through D-1; actuals: through D-2).
  Anything short or with a hole is downloaded again. A retry then takes seconds plus what was missing.
- **Not done, on purpose:** stopping early when Elia is not published. Elia was absent at 11:05 and there at 11:20 on 27 and
  28 Dec: stopping at 11:11 would only delay the ENTSO-E downloads, while reading Elia last finds it there.
- **Check on real files:** the 18 series read live, in the cache of the 27 Dec run (11:30-12:00 Brussels), all pass the check.
  Actual load of France, not read live, has a hole and is rejected, as it should be.
- **Left as is:** if ENTSO-E needs more than 48 minutes on the first try, there is still no forecast that day.
- **Review:** the `reviewer` found two cases where an incomplete download was kept (the hours around the autumn clock change, missing offshore
  wind forecast). Both fixed with tests. 342 tests pass.
