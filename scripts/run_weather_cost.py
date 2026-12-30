"""How much accuracy do real weather forecasts cost, compared with the observed weather of the backtests?

    pip install icechunk xarray zarr                 # only for --download
    python scripts/run_weather_cost.py --download    # archived forecasts, about 15 minutes, to data/raw/weather_forecasts
    python scripts/run_weather_cost.py --seeds 42 43 --jobs 4

Method and results: reports/weather_forecast_cost/README.md. Monthly fits are cached in reports/cache/ (git-ignored) per
dataset file; delete that folder after changing features, models, the archives or weather_forecasts.py.
"""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from energy_forecast import weather_forecasts as wf
from energy_forecast.config import load_config
from energy_forecast.features import SOLAR_FC, WIND_FC, feature_options, leakage_check, make_xy
from energy_forecast.models import get_model
from energy_forecast.postprocess import apply_physical_limits
from energy_forecast.split import walk_forward

MODELS = {"price_da": "xgboost_gas_ratio", "gen_wind": "lightgbm", "gen_solar": "lightgbm", "gen_total": "ridge"}   # the live ones
SEEDLESS = ("ridge",)
ELIA = {"gen_wind": WIND_FC, "gen_solar": SOLAR_FC}      # Elia's own forecast, already an input of the models
# training weather -> weather given to the model at forecast time
TESTS = {"observed": ("observed", "ecmwf", "gfs", "icon"), "ecmwf": ("ecmwf",), "gfs": ("gfs",), "none": ("none",)}
MIX = ", averaged with Elia"
FIRST_MONTH, MONTHS = "2025-11", 14
PERIODS = {"backtest year (Nov 2025 - Oct 2026)": ("2025-11-01", "2026-11-01"), "Nov - Dec 2026": ("2026-11-01", "2027-01-01"),
           "ICON-EU period (11 Feb - 4 Dec 2026)": ("2026-02-11", "2026-12-05")}

ARCHIVES = {
    "gfs": ("dynamical-noaa-gfs", "noaa-gfs-forecast/v0.2.7.icechunk",
            ["temperature_2m", "wind_u_100m", "wind_v_100m", "downward_short_wave_radiation_flux_surface",
             "total_cloud_cover_atmosphere"]),
    "icon": ("dynamical-dwd-icon-eu", "dwd-icon-eu-forecast-5-day/v0.2.0.icechunk",
             ["temperature_2m", "downward_direct_short_wave_radiation_flux_surface",
              "downward_diffuse_short_wave_radiation_flux_surface", "total_cloud_cover_atmosphere"]),
    "ecmwf": ("dynamical-ecmwf-ifs-ens", "ecmwf-ifs-ens-forecast-15-day-0-25-degree/v0.1.0.icechunk",
              ["temperature_2m", "wind_u_100m", "wind_v_100m", "downward_short_wave_radiation_flux_surface",
               "total_cloud_cover_atmosphere"]),
}
MAX_LEAD_H = 48
_DATA: dict = {}


def download(name: str, locations: dict[str, list[float]], out: Path) -> None:
    """Every 00 UTC run of the archive, lead times 0-48 h, at the grid point nearest to each location."""
    import icechunk
    import xarray as xr

    bucket, prefix, variables = ARCHIVES[name]
    storage = icechunk.s3_storage(bucket=bucket, prefix=prefix, region="us-west-2", anonymous=True)
    store = icechunk.Repository.open(storage).readonly_session("main").store
    d = xr.open_zarr(store, chunks=None, consolidated=False)[variables]
    leads = (d["lead_time"].values / np.timedelta64(1, "h")).astype(int)
    leads = leads[leads <= MAX_LEAD_H]
    d = d.isel(lead_time=slice(0, len(leads)))
    if "ensemble_member" in d.dims:
        d = d.isel(ensemble_member=0)                # the control run
    d = d.isel(init_time=np.flatnonzero(pd.DatetimeIndex(d["init_time"].values).hour == 0))
    i = [int(abs(d["latitude"].values - la).argmin()) for la, _ in locations.values()]
    j = [int(abs(d["longitude"].values - lo).argmin()) for _, lo in locations.values()]
    n = d.sizes["init_time"]

    def read(job: tuple[str, int]) -> np.ndarray:
        v, k = job
        box = d[v].isel(init_time=slice(k, k + 10), latitude=slice(min(i), max(i) + 1), longitude=slice(min(j), max(j) + 1)).values
        return np.stack([box[:, :, a - min(i), b - min(j)] for a, b in zip(i, j)], axis=-1)

    jobs = [(v, k) for v in variables for k in range(0, n, 10)]
    with ThreadPoolExecutor(12) as pool:
        parts = list(pool.map(read, jobs))
    index = pd.MultiIndex.from_product([pd.DatetimeIndex(d["init_time"].values), leads, list(locations)],
                                       names=["init", "lead", "loc"])
    cols = {v: np.concatenate([p for p, job in zip(parts, jobs) if job[0] == v]).ravel() for v in variables}
    pd.DataFrame(cols, index=index).to_parquet(out)


def _load() -> dict:
    if not _DATA:
        cfg = load_config()
        df = pd.read_parquet(cfg.path("processed_dir") / "dataset_clean.parquet")
        src = cfg.path("raw_dir") / "weather_forecasts"
        gfs = wf.gfs_weather(pd.read_parquet(src / "gfs.parquet").reset_index(), cfg.tz)
        icon = wf.icon_weather(pd.read_parquet(src / "icon.parquet").reset_index(), cfg.tz)
        ecmwf = wf.ecmwf_weather(pd.read_parquet(src / "ecmwf.parquet").reset_index(), cfg["weather"]["locations"], cfg.tz)
        # ICON-EU has no 100 m wind in the archive: observed wind stays, so this only measures temperature, sun and cloud
        _DATA.update(cfg=cfg, observed=df, gfs=wf.with_weather(df, gfs), icon=wf.with_weather(df, icon),
                     ecmwf=wf.with_weather(df, ecmwf), gfs_raw=gfs, icon_raw=icon, ecmwf_raw=ecmwf)
        _DATA["none"] = df.drop(columns=[c for c in df if c.startswith("w_")])
    return _DATA


def _xy(weather: str, target: str) -> tuple[pd.DataFrame, pd.Series]:
    key = (weather, target)
    if key not in _DATA:
        d = _load()
        X, y = make_xy(d[weather], target, **feature_options(d["cfg"], target))
        assert not leakage_check(X)
        day = y.index.tz_convert(d["cfg"].tz).normalize()
        keep = day < day.max()                       # the last day of the file is incomplete
        _DATA[key] = (X[keep], y[keep])
    return _DATA[key]


def fit_month(job: tuple[str, str, str, int, Path]) -> Path:
    target, train, month, seed, cache = job
    f = cache / f"{target}_{train}_{month}_{seed}.parquet"
    if not f.exists():
        X, y = _xy(train, target)
        fold = next(walk_forward(X.index, month, 1, tz=_load()["cfg"].tz))
        model = get_model(MODELS[target], target, X.columns, random_state=seed)
        inner = getattr(model, "model", model)
        if "n_jobs" in inner.get_params():
            inner.set_params(n_jobs=1)
        model.fit(X.loc[fold.train_idx], y.loc[fold.train_idx])
        out = {}
        for test in TESTS[train]:
            Xt = _xy(test, target)[0].loc[fold.test_idx, X.columns]
            out[test] = apply_physical_limits(pd.Series(model.predict(Xt), index=fold.test_idx), target)
        pd.DataFrame(out).to_parquet(f)
    return f


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43])
    ap.add_argument("--jobs", type=int, default=4, help="parallel fits, one thread each")
    ap.add_argument("--limit", type=int, help="only the first N fits, to time them")
    a = ap.parse_args()
    cfg = load_config()
    src = cfg.path("raw_dir") / "weather_forecasts"
    if a.download:
        src.mkdir(parents=True, exist_ok=True)
        for name in ARCHIVES:
            download(name, cfg["weather"]["locations"], src / f"{name}.parquet")
        return
    data = cfg.path("processed_dir") / "dataset_clean.parquet"
    cache = cfg.path("reports_dir") / "cache" / f"weather-{hashlib.sha256(data.read_bytes()).hexdigest()[:12]}"
    cache.mkdir(parents=True, exist_ok=True)
    months = [str(m) for m in pd.period_range(FIRST_MONTH, periods=MONTHS, freq="M")]
    jobs = [(t, w, m, s, cache) for s in a.seeds for t, name in MODELS.items() if not (name in SEEDLESS and s != a.seeds[0])
            for w in TESTS for m in months]
    with ProcessPoolExecutor(a.jobs, mp_context=get_context("spawn")) as pool:
        files = list(pool.map(fit_month, jobs[: a.limit]))
    if a.limit:
        return
    d = _load()
    rows = []
    for target in MODELS:
        y = _xy("observed", target)[1]
        errors: dict[str, list[pd.Series]] = {}
        for (t, w, m, s, _), f in zip(jobs, files):
            if t == target:
                for test, p in pd.read_parquet(f).items():
                    name = f"trained on {w}, given {test}"
                    errors.setdefault(name, []).append((p - y.reindex(p.index)).rename(s))
                    if target in ELIA:
                        elia = d["observed"][ELIA[target]].reindex(p.index)
                        mix = wf.average_with(p, elia)                 # fixed weights, nothing tuned on the test months
                        errors.setdefault(name + MIX, []).append(mix - y.reindex(p.index))
                        errors.setdefault("Elia 11:00 forecast alone", []).append(elia - y.reindex(p.index))
        # absolute error of each seed, then the mean over seeds
        err = {k: pd.concat(v) for k, v in errors.items()}
        mae = pd.DataFrame({k: e.abs().groupby(level=0).mean() for k, e in err.items()})
        bias = pd.DataFrame({k: e.groupby(level=0).mean() for k, e in err.items()})
        base = "trained on observed, given observed"
        for period, (start, end) in PERIODS.items():
            lo, hi = (pd.Timestamp(x, tz=cfg.tz) for x in (start, end))
            sub = mae[(mae.index >= lo) & (mae.index < hi)].dropna()    # the same hours for every variant
            for k in sub:
                if "given icon" in k and (target == "gen_wind" or not period.startswith("ICON")):
                    continue                          # no archived ICON-EU wind at 100 m: nothing to measure for gen_wind
                g = sub[k] - sub[base]
                ci = wf.week_interval(g, cfg.tz)
                elia = {}
                if target in ELIA:
                    h = sub[k] - sub["Elia 11:00 forecast alone"]
                    low, high = wf.week_interval(h, cfg.tz)
                    plain = k.removesuffix(MIX)
                    if plain != k:                    # what averaging changes, for the same model and weather
                        h2 = sub[k] - sub[plain]
                        low2, high2 = wf.week_interval(h2, cfg.tz)
                        averaging = {"vs_not_averaged": h2.mean(), "vs_not_averaged_low": low2, "vs_not_averaged_high": high2}
                    else:
                        averaging = {}
                    elia = {**averaging, "vs_elia": h.mean(), "vs_elia_low": low, "vs_elia_high": high}
                rows.append({"target": target, "model": MODELS[target], "period": period, "variant": k, "hours": len(sub), "MAE": sub[k].mean(),
                             "bias": bias.loc[sub.index, k].mean(), "cost": g.mean(), "cost_low": ci[0], "cost_high": ci[1],
                             "cost_pct": 100 * g.mean() / sub[base].mean(), **elia})
    out = cfg.path("reports_dir") / "weather_forecast_cost"
    out.mkdir(exist_ok=True)
    res = pd.DataFrame(rows)
    res.round(3).to_csv(out / "summary.csv", index=False)
    start = pd.Timestamp("2025-11-01", tz=cfg.tz)
    q = pd.concat([wf.forecast_quality(d["observed"], d[f"{n}_raw"].loc[start:]).assign(source=n) for n in ARCHIVES])
    q.round(3).to_csv(out / "forecast_quality.csv", index=False)
    print(res.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
