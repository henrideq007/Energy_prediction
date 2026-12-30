# Is the solar forecast too high in winter?

**Not over whole winters: only on some very dark days, by a few tens of MW. None of the five corrections tested helps enough to adopt. The solar model stays as it is.**

The question came from the first live forecast (30 December 2026), which was 1.3 to 1.7 times Elia's own around midday.
Reproduce: `python scripts/run_solar_models.py --seeds 42` (dataset of 27 December 2026, about 15 minutes on 4 cores).

## Bias of the live model in winter

Walk-forward monthly backtest, live inputs, LightGBM. Bias = forecast minus real, average per hour, November to February.

| Winter months of | Bias (MW) | MAE (MW) | Elia 11AM bias | Elia 11AM MAE |
|---|---|---|---|---|
| Nov 2023 - Feb 2024 | -23 | 73.7 | -6 | 72.9 |
| Nov 2024 - Oct 2025 | +4 | 104.4 | +33 | 117.9 |
| Nov 2025 - Oct 2026 | -30 | 106.2 | -21 | 109.7 |
| 1 Nov - 26 Dec 2026 | -27 | 121.6 | -22 | 126.0 |

The bias is small and changes sign, and in three of the four winters it is too **low**, not too high. The last one is not complete.

**Dark days.** On the 41 winter days since November 2023 when our forecast was at least 1.3 times Elia's (`days_above_elia.csv`),
real production was 134 GWh; we forecast 144 (7% too high) and Elia 98 (27% too low). We were closer than Elia on 22 of the 41 days, and above
the real value on 28.

**The weak spot** is the subset like 30 December: well above Elia *and* dark by our own forecast (below 2,500 MWh for the day). That is
14 of the 41 days. There we were 33% too high in total, above the real value on 11, and closer than Elia on only 3. In MW it is small, about 18 MW
averaged over the day. The group was picked after seeing the results and is too small to build a correction on. Over all 60 winter days that we
forecast below 2,500 MWh, the total is 3% too low.

## Corrections tested

Definitions and the rule, both fixed before the first run, are in `src/energy_forecast/solar_models.py`. A correction had to lower the winter MAE by 2%
without raising the MAE of the year, and bring the winter bias closer to zero, first on the selection year, then on the next one.

| Variant | Select: winter MAE | Select: year MAE | Confirm: winter MAE | Confirm: year MAE |
|---|---|---|---|---|
| today's model | 104.4 | 165.6 | 106.2 | 168.1 |
| fitted on the gap to Elia's forecast (`offset`) | 105.8 | 167.2 | 107.6 | 165.4 |
| relative to installed capacity (`cap_ratio`) | 129.8 | 204.1 | 107.7 | 209.0 |
| mean of today's model and `offset` (`mix_offset`) | 104.4 | 164.1 | 105.9 | 164.1 |
| scaled by the last 30 known days (`recent`) | 109.1 | 172.0 | 107.6 | 164.0 |
| scaled by the previous winter (`last_winter`) | 108.0 | 166.8 | 107.0 | 168.4 |

Nothing passes the selection year, so nothing could be adopted whatever the second year says. Scaling by the previous winter makes the
selection year worse because the bias does not repeat. `mix_offset` lowers the MAE of both years by 1 to 2.4%, but not in winter.

## Limits

- One random seed (42): no variant came near the 2% threshold in the selection year, so more seeds were not run.
- The backtest uses observed weather (ERA5, D-11); the live model gets a weather forecast. A bias coming from that difference cannot show
  here. Only the live scores can tell.
- `cap_ratio` uses a yearly capacity figure that jumps every 1 January, which may be why it does badly.
