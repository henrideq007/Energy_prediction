# Project state (agent memory)

> Read at the start of every run. Rewrite the "Current" sections at the end of every run.
> Keep it short (< 80 lines). History goes to `docs/agent/journal/`, not here.

_Last updated: 2026-12-18 by agent (scheduled run, nothing to do)_

## Current phase
**Phase 3 — Features & split: started.** T45 (candidate publication lags) on main via PR #8 (2026-11-28); D-30 still
"Proposed (agent, T45)". Phase 2 EDA = T11, on main via PR #7 (merged 2026-12-02).
Phase 1 still open on one exit criterion: publication times (pubtimes log ready, T53 in Backlog).

## What is true right now
- `dataset.parquet`: 68,784 h × 92 columns, 2019-01-01 → 2026-11-05; core columns < 2% missing. `dataset_clean.parquet`
  (EDA input) 68,759 h to 2026-11-04.
- **Issue time = D-1 11:00 Brussels** (D-29). Wind/solar same-time features = Elia "day-ahead 11AM" run.
  ENTSO-E `fc_*` (6PM run) are **baseline-only** (`tso_forecast`); `features.leakage_check()` rejects them.
- Sources D-23..D-28 (`docs/DATA_SOURCES.md`): `ttf_gas` = Yahoo/THE daily (Oct 2021 →) + IMF monthly proxy
  2019 → Sep 2021 (35% of hours, flagged — do not call it "TTF" in analyses); `eua_carbon` = EEX + ETC ratio.
- Backtest after D-29 (Henri, run `20261122-1954-8772`, Nov 2025 → Oct 2026): price XGBoost MAE 17.99 €/MWh,
  rMAE 0.49 (naive_day 28.87); wind LightGBM 207 MW beats `tso_forecast` 244; solar/total `tso_forecast` still best
  (but 18:00 run = upper bound, T50).
- **Candidate families (T45, on main, D-30 Proposed):** `features.candidate_features` + hard floors
  `CANDIDATE_MIN_LAG_H`, config `candidate_features` (10 families), opt-in only (`backtest --candidates FAMILY ...`).
  Lags: xch / nb actuals 48+168 h; nb forecasts, fb_BE, Elia week-ahead & latest day-ahead 24+168 h (until T53);
  Elia measured 48+168 h; hydro_res 336 h; unav 0 h (BE NaN before 2022 + proxy `nuc_BE_gap_proxy_lag48`);
  cap_BE, wfr, coal 0 h; AGSI 48 h; DST mask on 25-h autumn day. Default matrix unchanged; all families 77 candidate
  cols, `leakage_check` empty. No model metrics yet (ablation = T56).
- **EDA (T11, on main)**: `src/energy_forecast/eda.py`, `scripts/run_eda.py` → `reports/eda/eda_summary.md`. Mean price
  39.8 / 187.6 / 87.6 €/MWh (pre / crisis / post); merit-order slope 8.1 / 34.9 / 18.3 €/MWh per GW;
  negative hours 71 (2019) → 519 (2025), 72% at 11–16h; H2 2026 rising-gas regime (gas 45 → 104, BE 112 → 248).
  Candidate ablations (D-15): residual load × lagged gas, RES share, gas-level/regime feature.
- **Publication-time check repaired (T53, 2026-12-24, branch `claude/project-thread-ojftqp`):** up to then the log had
  one usable day (GitHub starts crons 2-20 h late) and no solar row (ods087 discontinued → ods210). The new workflow asks
  for a run every hour and waits for 10:30 … 12:20; Elia rows carry a fingerprint, because the 11AM field is
  filled days ahead. No verdict exists yet: 10 valid days are needed after the merge.
- pytest: 154 passed locally on main (6d116f4, 2026-12-18). CI `test` **green again** on PR #9 (154 passed):
  fastapi 0.165.2 + opentelemetry-api 1.46.1 fixed the 1.46.0 incompatibility → no pin needed.
- Data sharing: release `data-latest` (dataset + raw cache), refreshed weekly by `fetch-data.yml`.
  **Cloud caveat:** `python scripts/publish_data.py restore` fails in cloud sessions (`gh release download` →
  GraphQL). Workaround: `gh api -H 'Accept: application/octet-stream' repos/<owner>/<repo>/releases/assets/<id>` (T54).

- **Live forecast (branch `claude/project-thread-g30v1l`, 2026-12-24):** `predict` issues between 11:00 and 12:00 from
  complete inputs or stops; wind/solar for tomorrow from ods086/ods210; `tso_forecast` no longer picked by `train`
  (D-32 Proposed). `models-latest` must be retrained after the merge: the current solar/total models are refused.
  Never run end to end yet: ENTSO-E is unreachable from cloud sessions. Unknown: when `ods210` gets tomorrow's solar
  11AM values. It is not pre-filled like wind, so if it is late, `predict` refuses (the pubtimes log will tell).

## Open questions (Henri decides)
- D-32: live solar = LightGBM, total = ridge instead of `tso_forecast`?
- `daily-forecast.yml` (changed with Henri's approval, 2026-12-24): hourly request, waits for 11:11, retries at 11:26 and
  11:41. Still off: set `DAILY_FORECAST_ENABLED` after the retrain?
- Notion: T11, T45 and T52 still Needs review although PRs #7, #8 and #6 are merged → Done?
- No agent task in To do for nine runs in a row: promote one Backlog task (T54 or T53, see below).
- D-30 / T45: (1) accept D-30? — ID clash: Notion already has a "D-30" (physical post-processing, 2026-11-03) not in
  `docs/DECISIONS.md`; renumber one; (2) BE unav `valid_from` later than 2022-01-01 (H1 2022 looks under-recorded)?;
  (3) OK for `price_da_lag24` DST fix (changes results)?; (4) ablations to a separate reports dir?
- EDA: 2026-06-24 19–21h BE prices 553 / 887 / 933 €/MWh (dataset max): cross-check?
- Publication times unverified: Elia 11AM run, BE A65 load forecast (EDA residual load uses it), neighbours'
  A65/A69/A71, THE, JAO (T53, 10 days after the repaired check is merged).
- Elia 11AM run issued *at* 11:00 → cut-off 11:11 (live-job time) or another run? (no decision proposed yet)
- `config.yaml` comment on `commodities.publication_lag_days` still says D-1 10:00 (should be 11:00).
- Branch `agent/run-2026-11-30-nothing-to-do` is superseded by `agent/run-2026-12-04-nothing-to-do` (PR #9,
  carries its journals) → old branch can be deleted.

## Next tasks (agent Backlog, ready to promote — Henri decides; highest priority first)
1. [agent] T54: fix `publish_data.py restore` for cloud sessions (REST asset download) — Phase 1, High; no decision.
   Or T53: pubtimes log analysis with `--summarise` at 11:00 and 11:11 (incl. A65) — High; **ready now** (log covers
   15 days, 17 delivery days); closes Phase 1.
2. [agent] T56: ablation per candidate family (D-15) with `backtest --candidates` — Phase 3, High; needs D-30
   accepted + answer on separate reports dir. Include the EDA candidates (residual load × lagged gas, RES share).
3. T55 done, PR open: `reports/market_periods.md`. Price MAE ~10 in calm winter, ~20-23 since March; trees ~20 €/MWh
   too low in Oct 2026 and level with ridge in H2; follow-up idea there. Predictions of the leaderboard run exist only on Henri's laptop.
4. [agent] T53: pubtimes log analysis with `--summarise` at 11:00 and 11:11 (incl. A65) — High, ≥ 10 days after the
   repaired check is merged.
5. [agent] Low: `price_da_lag24` DST fix (T57, needs Henri's OK); BE nuclear unav H1 2022 vs raw A80 (T58).
6. Henri: promote one task to To do; T11/T45/T52 → Done; decide D-30 (+ ID clash); AGSI+ key;
   EEX 2026 auction xlsx → `data/raw/eex/`.

## Last run
2026-12-18 (scheduled): nothing to do (ninth run in a row) — 1 open agent PR (#9, docs-only, no change request,
no new review comment), 0 agent To do tasks; main 6d116f4 unchanged, local pytest 154 passed.
Journal 2026-12-18 + STATE added to PR #9. Notion: note on T54 only, no status changed. Drive not updated.
