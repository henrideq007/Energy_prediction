# Project state (agent memory)

> Read at the start of every run. Rewrite the "Current" sections at the end of every run.
> Keep it short (< 80 lines). History goes to `docs/agent/journal/`, not here.

_Last updated: 2027-01-01 by agent (missing neighbour forecasts; live results dashboard; year-end gas and weather caches; winter solar bias tested; price bias tested; cost of weather forecast errors)_

## Current phase
**Phase 3 — Features & split: started.** T45 (candidate publication lags) on main via PR #8 (2026-11-28); D-30
accepted 2026-12-24. Phase 2 EDA = T11, on main via PR #7 (merged 2026-12-02).
Phase 1 still open on one exit criterion: publication times (pubtimes log ready, T53 in Backlog).

## What is true right now
- **Price model = `xgboost_gas_ratio` (D-35, accepted 2026-12-25):** XGBoost on price ÷ running cost of a gas plant
  (`models/gas_relative.py`, `reports/gas_models/README.md`). P10/P90 on the same scale. If gas or carbon is missing, `predict` switches
  to fallback models trained without them and writes it in the forecast JSON. Live from the first retrain after the merge.
- **Current ranking (run `20261225-0853-b5c8`, D-33 inputs):** price `xgboost_gas_ratio` 16.39, XGBoost 17.94, LightGBM 18.12, random
  forest 19.27, ridge 19.75 €/MWh. The "Leaderboard" line below is the same data without D-33; production is identical.
- **P10-P90 calibrated at every training (D-36, Proposed; active once Henri merges):** 66% → 79% of hours over the year, 67-92% by month
  (`calibration.py`, `reports/range_calibration/README.md`). Models trained before it give the raw, too narrow range.
- **Solar at night (D-37, Accepted):** `postprocess.py` sets `gen_solar` to 0 when the sun is below the horizon,
  in the backtest and live, without retraining.
- **Winter solar (2026-12-30, `reports/solar_models/README.md`):** no lasting bias (-23, +4, -30, -27 MW over four winters, the last to 26 Dec), five corrections tested,
  none adopted. A bias from live weather forecasts: see the next line.
- **Weather forecast errors (2026-12-30, `reports/weather_forecast_cost/README.md`):** the backtest uses observed weather. With archived ECMWF / GFS
  forecasts: price +0.4 / +2.3%, wind +27 / +39% (207 → 262 / 288 MW; Elia's 11AM run alone 255), solar +7 / +12%, total +1.5 / +2%. Wind and solar
  leaderboards are optimistic. D-38 (Accepted, live since the forecast for 1 Jan 2027): wind and solar
  averaged 50/50 with Elia's 11AM run. Leaderboard rows re-run on 31 Dec with it: wind LightGBM 216 MW, solar 165 (new baseline `elia_11am`: 255 and 175).
  The live report compares the average with each half (`_own`, `_elia` in the forecast files).
- **Price bias (2026-12-30, `reports/price_bias/README.md`):** October 2026 ran 11 €/MWh too low with weekly retraining (15 on monthly folds), Nov -1.5, Dec +0.4: not lasting.
  Six corrections from past errors and two training changes tested, none adopted. Weekly retraining, as live: MAE 15.9 vs 16.4 on monthly folds (one seed).
- `dataset.parquet`: 68,784 h × 92 columns, 2019-01-01 → 2026-11-05; core columns < 2% missing. `dataset_clean.parquet`
  (EDA input) 68,759 h to 2026-11-04.
- **Issue time = D-1 11:00 Brussels** (D-29). Wind/solar same-time features = Elia "day-ahead 11AM" run.
  ENTSO-E `fc_*` (6PM run) are **baseline-only** (`tso_forecast`); `features.leakage_check()` rejects them.
- Sources D-23..D-28 (`docs/DATA_SOURCES.md`): `ttf_gas` = Yahoo TTF daily from 2019 in the 2026-12-20
  data, THE as filler (the IMF monthly proxy before Oct 2021 only affects older versions, incl. the EDA); `eua_carbon` = EEX + ETC ratio.
- **Earlier leaderboard, without D-33: run `20261225-0023-aec6`** (Nov 2025 → Oct 2026, data of 20 Dec, pinned versions, default features): price
  XGBoost MAE 18.39 €/MWh, rMAE 0.50 (LightGBM 18.49, level within noise; naive_day 28.87); wind LightGBM 207 MW beats
  `tso_forecast` 244; solar LightGBM 169 (`tso_forecast` 168), total ridge 711 (`tso_forecast` 566, 18:00 run = upper
  bound, T50). Models picked by `train` unchanged from the November run. Jul-Oct price: ridge is level with XGBoost.
- **Candidate families (T45, on main, D-30 Accepted):** `features.candidate_features` + hard floors
  `CANDIDATE_MIN_LAG_H`, config `candidate_features` (10 families), opt-in only (`backtest --candidates FAMILY ...`).
  Lags: xch / nb actuals 48+168 h; nb forecasts, fb_BE, Elia week-ahead & latest day-ahead 24+168 h (until T53);
  Elia measured 48+168 h; hydro_res 336 h; unav 0 h (BE NaN before 2022 + proxy `nuc_BE_gap_proxy_lag48`);
  cap_BE, wfr, coal 0 h; AGSI 48 h; DST mask on 25-h autumn day. Since D-33 the price models use `nb_fc` + `elia_live` (`features.price_families`); all families 77 candidate
  cols, `leakage_check` empty.
- **Ablation (T56, 2026-12-24, `reports/ablation/README.md`, `scripts/run_ablation.py`):** 12 folds, 3 seeds, XGBoost +
  LightGBM. D-33 (accepted, confirmed on XGBoost 3.2.0: 18.36 → 17.93, 3 seeds): `nb_fc` + `elia_live` (−0.45 / −0.34 €/MWh). `elia_live` = `elia_other` without the solar
  week-ahead run Elia stopped on 2026-10-25. `nb_actual` passes the rule only through Oct 2026 → not proposed. Drop the rest.
- **EDA signals (2026-12-25, `reports/ablation_signals/README.md`):** residual load × gas and gas regime dropped; `res_share_fc`
  (already a default feature) has no measurable benefit but stays. `run_ablation.py` can now remove a default column (`base-<col>`).
- **Baseline drift explained (2026-12-25, `docs/METHODOLOGY.md` 6):** price XGBoost 17.99 → 18.34 = data +0.17 (Nov file had
  0 MW solar forecast on 28-31 Oct), XGBoost 3.5.0 +0.06 (within noise), luck of the draw +0.12. Reference on the 20 Dec data, 3.2.0: 18.27
  (6 seeds). D-34 Accepted (Henri, 2026-12-25): pinned versions. Leaderboard re-run on 2026-12-25.
- **EDA (T11, on main)**: `src/energy_forecast/eda.py`, `scripts/run_eda.py` → `reports/eda/eda_summary.md`. Mean price
  39.8 / 187.6 / 87.6 €/MWh (pre / crisis / post); merit-order slope 8.1 / 34.9 / 18.3 €/MWh per GW;
  negative hours 71 (2019) → 519 (2025), 72% at 11–16h; H2 2026 rising-gas regime (gas 45 → 104, BE 112 → 248).
- **Publication-time check repaired (T53, 2026-12-24, branch `claude/project-thread-ojftqp`):** up to then the log had
  one usable day (GitHub starts crons 2-20 h late) and no solar row (ods087 discontinued → ods210). The new workflow asks
  for a run every hour and waits for 10:30 … 12:20; Elia rows carry a fingerprint, because the 11AM field is
  filled days ahead. No verdict exists yet: 10 valid days are needed after the merge.
- pytest: 154 passed locally on main (6d116f4, 2026-12-18). CI `test` **green again** on PR #9 (154 passed):
  fastapi 0.165.2 + opentelemetry-api 1.46.1 fixed the 1.46.0 incompatibility → no pin needed.
- Data sharing: release `data-latest` (dataset + raw cache), refreshed weekly by `fetch-data.yml`.
  `python scripts/publish_data.py restore` works in cloud sessions since PR #10 (T54).

- **Live forecast (branch `claude/project-thread-g30v1l`, 2026-12-24):** `predict` issues between 11:00 and 12:00 from
  complete inputs or stops; wind/solar for tomorrow from ods086/ods210; `tso_forecast` no longer picked by `train`
  (D-32 Proposed). `models-latest` must be retrained after the merge: the current solar/total models are refused.
  **Live since 29 Dec 2026** (`DAILY_FORECAST_ENABLED`): issued at 11:26 on 29 Dec and 11:22 on 30 Dec, first try. ENTSO-E
  takes 11-15 minutes, so a retry keeps the complete ENTSO-E downloads (`_cached_fetch(live=True)`). Elia is read last on
  purpose: tomorrow's solar appears between 11:05 and 11:20 on some days.
- **Missing neighbour forecasts (D-39, Proposed, 2027-01-01):** no forecast was issued for 2 January because ENTSO-E had no German load, solar and total
  generation forecast for 1 January. `predict` now reuses the same hour a week (or two) earlier and says so in `estimated_inputs`
  (`reports/missing_neighbours/README.md`). The daily job checks out `main` when it starts, from 06:00: a fix must be merged before.
- **Automatic merging (2026-12-25, PR #16):** `auto-merge.yml` merges ready `claude/*` and `agent/*` PRs minutes after CI passes.
  Open a PR as a draft until its review is done. Waiting for Henri: workflows, agent rules, `config/config.yaml`,
  `docs/DECISIONS.md`, label `hold`. Conflict or red tests: one comment on the PR, then merge main in and push.

- **Live accuracy (2026-12-28):** `energy-forecast score` + `live-accuracy.yml` (Henri approved the job, 2026-12-28) compare issued
  forecasts with ENTSO-E values → release `live-accuracy`. First price day scored on 29 Dec (30 Dec: MAE 12.0); no production day scored yet.
- **Missing forecast warning (2026-12-30, active once Henri merges):** `missing-forecast.yml` + `scripts/missing_forecast.py` open one
  GitHub issue assigned to Henri when a day has no file in the release `forecasts` after 12:10 Brussels, with the job's own reason.
- **Dashboard (T24, 2026-12-30):** `dashboard/` (Streamlit) shows the releases `forecasts` and `live-accuracy`; it computes no score itself.
  Own `requirements.txt`, so CI (which does not install streamlit) skips the 3 page tests: run them locally after a change. Online (Henri's Streamlit account,
  redeploys from `main`): https://energyprediction-hpcqjfwasvj2fmlmevjcey.streamlit.app/

- **Year-end caches (2026-12-30):** a past year of THE gas or Open-Meteo weather is reused only if it reaches 31 Dec; a past JAO
  month only if it reaches its last day (repairs `fb_BE_*` 5-30 Nov 2026). To check: after the
  weekly runs of 3 and 10 Jan 2027, the dataset has gas and weather for every day of 27-31 Dec 2026.

## Open questions (Henri decides)
- D-32: live solar = LightGBM, total = ridge instead of `tso_forecast`?
- Notion: T11, T45 and T52 still Needs review although PRs #7, #8 and #6 are merged → Done?
- D-30 / T45: (1) ID clash: Notion already has a "D-30" (physical post-processing, 2026-11-03) not in
  `docs/DECISIONS.md`; renumber one; (2) BE unav `valid_from` later than 2022-01-01 (H1 2022 looks under-recorded)?;
  (3) OK for `price_da_lag24` DST fix (changes results)?
- EDA: 2026-06-24 19–21h BE prices 553 / 887 / 933 €/MWh (dataset max): cross-check?
- Publication times unverified: Elia 11AM run, BE A65 load forecast (EDA residual load uses it), neighbours'
  A65/A69/A71, THE, JAO (T53, 10 days after the repaired check is merged).
- Elia 11AM run issued *at* 11:00 → cut-off 11:11 (live-job time) or another run? (no decision proposed yet)
- `config.yaml` comment on `commodities.publication_lag_days` still says D-1 10:00 (should be 11:00).
- Branch `agent/run-2026-11-30-nothing-to-do` is superseded by `agent/run-2026-12-04-nothing-to-do` (PR #9,
  carries its journals) → old branch can be deleted.

## Next tasks (agent Backlog, ready to promote — Henri decides; highest priority first)
1. [agent] After D-35 is merged: retrain `models-latest`, then one `predict --off-schedule` test run (the new inputs were never
   tested live: ENTSO-E is unreachable from the cloud).
2. EDA candidates: done, nothing to adopt (`reports/ablation_signals/README.md`).
3. T55 done, merged (PR #14): `reports/market_periods.md`. Price MAE ~10 in calm winter, ~20-23 since March; trees ~20 €/MWh
   too low in Oct 2026 and level with ridge in H2; follow-up done (D-35). Predictions of the leaderboard run exist only on Henri's laptop.
4. [agent] T53: pubtimes log analysis with `--summarise` at 11:00 and 11:11 (incl. A65) — High, ≥ 10 days after the
   repaired check is merged.
5. [agent] Low: `price_da_lag24` DST fix (T57, needs Henri's OK); BE nuclear unav H1 2022 vs raw A80 (T58).
6. Henri: promote one task to To do; T11/T45/T52 → Done; decide the D-30 ID clash; AGSI+ key;
   EEX 2026 auction xlsx → `data/raw/eex/`.

## Last run
2026-12-30 (interactive, started by the coordinator for Henri): price bias, journal `2026-12-30-price-bias.md`.
