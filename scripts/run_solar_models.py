"""Is the solar forecast biased in winter, and does a correction help? (variants and rule: energy_forecast/solar_models.py)

    python scripts/run_solar_models.py --seeds 42 43 44 --jobs 4

Writes summary.csv and days_above_elia.csv in reports/solar_models. Monthly fits are cached in reports/cache/ (git-ignored) per dataset file; delete
that folder after changing features or models.
"""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import pandas as pd

from energy_forecast import solar_models as sm
from energy_forecast.config import load_config
from energy_forecast.features import SOLAR_FC, feature_options, leakage_check, make_xy
from energy_forecast.split import walk_forward

FIRST = {"base": "2023-11", "offset": "2024-11", "cap_ratio": "2024-11"}   # base: one more winter, for last_winter
PERIODS = {"select": ("2024-11-01", "2025-11-01"), "confirm": ("2025-11-01", "2026-11-01"), "latest": ("2026-11-01", None)}
ORDER = ["base", "offset", "cap_ratio", "mix_offset", "recent", "last_winter"]
_DATA: dict = {}


def _load() -> tuple:
    if not _DATA:
        cfg = load_config()
        df = pd.read_parquet(cfg.path("processed_dir") / "dataset_clean.parquet")
        X, y = make_xy(df, sm.TARGET, **feature_options(cfg, sm.TARGET))
        assert not leakage_check(X)
        # the last day of the file is incomplete, and a month is scored on whole days
        day = y.index.tz_convert(cfg.tz).normalize()
        keep = day < day.max()
        _DATA.update(X=X[keep], y=y[keep], cap=df[sm.CAPACITY].reindex(y.index[keep]), elia=df[SOLAR_FC], tz=cfg.tz)
    return _DATA["X"], _DATA["y"], _DATA["cap"], _DATA["tz"]


def fit_month(job: tuple[str, str, int, Path]) -> Path:
    variant, month, seed, cache = job
    f = cache / f"{variant}_{month}_{seed}.parquet"
    if not f.exists():
        X, y, cap, tz = _load()
        fold = next(walk_forward(X.index, month, 1, tz=tz))
        p = sm.fit_predict(variant, X.loc[fold.train_idx], y.loc[fold.train_idx], cap, X.loc[fold.test_idx], seed,
                           threads=1)
        p.to_frame("p").to_parquet(f)
    return f


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--jobs", type=int, default=4, help="parallel fits, one thread each")
    ap.add_argument("--limit", type=int, help="only the first N fits, to time them")
    a = ap.parse_args()
    cfg = load_config()
    data = cfg.path("processed_dir") / "dataset_clean.parquet"
    cache = cfg.path("reports_dir") / "cache" / f"solar-{hashlib.sha256(data.read_bytes()).hexdigest()[:12]}"
    cache.mkdir(parents=True, exist_ok=True)
    X, y, _, tz = _load()
    last = str(y.index.max().tz_convert(tz).tz_localize(None).to_period("M"))
    jobs = [(v, str(m), s, cache) for s in a.seeds for v in sm.FITTED for m in pd.period_range(FIRST[v], last, freq="M")]
    with ProcessPoolExecutor(a.jobs, mp_context=get_context("spawn")) as pool:
        files = list(pool.map(fit_month, jobs[: a.limit]))
    if a.limit:
        return

    tables, high = [], []
    for seed in a.seeds:
        p = {v: pd.concat(pd.read_parquet(f)["p"] for f, j in zip(files, jobs) if j[0] == v and j[2] == seed) for v in sm.FITTED}
        w = sm.add_corrections(pd.DataFrame(p).assign(y=y), tz).assign(elia_11am=_DATA["elia"])
        high.append(sm.days_above_elia(w, tz).assign(seed=seed))
        dark = w[["y", "base", "elia_11am"]].dropna()
        dark = dark.groupby(dark.index.tz_convert(tz).normalize()).sum()
        dark = dark[dark.index.month.isin(sm.WINTER) & (dark["base"] < 2500)]
        print(f"seed {seed}: {len(dark)} winter days forecast below 2,500 MWh, total MWh:", dark.sum().round(0).to_dict())
        first = w[w.index < pd.Timestamp("2024-03-01", tz=tz)]
        print("winter 2023-24:", sm.summary(first, ["base", "elia_11am"], tz)[["winter_MAE", "winter_bias"]].round(1).to_dict("index"))
        for name, (start, end) in PERIODS.items():
            part = w.loc[(w.index >= pd.Timestamp(start, tz=tz)) & (w.index < pd.Timestamp(end or "2100-01-01", tz=tz))].dropna()
            tables.append(sm.summary(part, [*ORDER, "elia_11am"], tz).assign(period=name, seed=seed, hours=len(part)))
    t = pd.concat(tables).rename_axis("variant").reset_index()
    t = t.groupby(["period", "variant"], sort=False).mean().drop(columns="seed")
    out = cfg.path("reports_dir") / "solar_models"
    out.mkdir(exist_ok=True)
    t.round(3).to_csv(out / "summary.csv")
    high = pd.concat(high).rename_axis("day").reset_index()
    high["day"] = high["day"].dt.date
    high.round(0).to_csv(out / "days_above_elia.csv", index=False)
    print(t.round(1).to_string())
    print(high.round(0).to_string())
    for name in ("select", "confirm"):
        print(name, sm.passes(t.loc[name].drop("elia_11am"), confirm=name == "confirm").to_dict())


if __name__ == "__main__":
    main()
