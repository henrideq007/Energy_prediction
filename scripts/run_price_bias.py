"""Does the price model run too low for weeks in a row, and does a correction help? (variants and rule: energy_forecast/price_bias.py)

    python scripts/run_price_bias.py --jobs 4          # about 50 minutes on 4 cores; resumes where it stopped

Writes summary.csv and monthly.csv in reports/price_bias. Fits are cached in reports/cache/ (git-ignored) per dataset file; delete
that folder after changing features or models.
"""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import pandas as pd

from energy_forecast import price_bias as pb
from energy_forecast.config import load_config
from energy_forecast.features import feature_options, leakage_check, make_xy
from energy_forecast.gas_models import block_ci

STARTS = {"week": "2024-05-06", "month": "2024-11"}   # weekly: six more months, so that corrections have a past from the first day on
PERIODS = {"select": ("2024-11-01", "2025-11-01"), "confirm": ("2025-11-01", "2026-11-01"), "latest": ("2026-11-01", "2100-01-01")}
_DATA: dict = {}


def _load() -> dict:
    if not _DATA:
        cfg = load_config()
        df = pd.read_parquet(cfg.path("processed_dir") / "dataset_clean.parquet")
        X, y = make_xy(df, pb.TARGET, **feature_options(cfg, pb.TARGET))
        assert not leakage_check(X)
        folds = {"week": pb.weekly_folds(X.index, STARTS["week"], cfg.tz), "month": pb.monthly_folds(X.index, STARTS["month"], cfg.tz)}
        _DATA.update(X=X, y=y, tz=cfg.tz, folds={k: {f.name: f for f in v} for k, v in folds.items()})
    return _DATA


def fit(job: tuple[str, str, str, int, Path]) -> Path:
    refit, variant, fold, seed, cache = job
    f = cache / f"{refit}_{variant}_{fold}_{seed}.parquet"
    if not f.exists():
        d = _load()
        part = f.with_suffix(".part")
        pb.fit_predict(variant, d["X"], d["y"], d["folds"][refit][fold], seed).to_frame("p").to_parquet(part)
        part.replace(f)
    return f


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--jobs", type=int, default=4, help="parallel fits, one thread each")
    a = ap.parse_args()
    cfg = load_config()
    data = cfg.path("processed_dir") / "dataset_clean.parquet"
    cache = cfg.path("reports_dir") / "cache" / f"bias-{hashlib.sha256(data.read_bytes()).hexdigest()[:12]}"
    cache.mkdir(parents=True, exist_ok=True)
    d = _load()
    y, tz, cost = d["y"], d["tz"], d["X"][pb.COST]
    jobs = [(r, v, f, a.seed, cache) for r, vs in (("month", ("base", *pb.TRAININGS)), ("week", ("base",))) for v in vs for f in d["folds"][r]]
    with ProcessPoolExecutor(a.jobs, mp_context=get_context("spawn")) as pool:
        files = {}
        for i, (j, f) in enumerate(zip(jobs, pool.map(fit, jobs)), 1):
            files.setdefault(j[:2], []).append(f)
            print(f"{i}/{len(jobs)} {f.stem}", flush=True)
    p = {k: pd.concat(pd.read_parquet(f)["p"] for f in v) for k, v in files.items()}

    week = pb.corrections(y.reindex(p["week", "base"].index), p["week", "base"], cost.reindex(p["week", "base"].index), tz)
    month = pd.DataFrame({v: s for (r, v), s in p.items() if r == "month"})
    scored = week["base"][week.index >= pd.Timestamp(PERIODS["select"][0], tz=tz)]
    print("persistence of the error, weekly refits:", pb.persistence(scored - y.reindex(scored.index), tz))
    tables, monthly = [], []
    for refit, w in (("week", week), ("month", month)):
        w = w.assign(y=y.reindex(w.index))
        s = {}
        for name, (start, end) in PERIODS.items():
            part = w[(w.index >= pd.Timestamp(start, tz=tz)) & (w.index < pd.Timestamp(end, tz=tz))]
            s[name] = pb.summary(part, tz)
            ae = part.drop(columns="y").sub(part["y"], axis=0).abs()
            ci = {v: block_ci(ae[v] - ae["base"], tz) for v in ae if v != "base"}
            s[name] = s[name].join(pd.DataFrame(ci, index=["ci95_low", "ci95_high"]).T)
            tables.append(s[name].rename_axis("variant").reset_index().assign(refit=refit, period=name))
            err = part.drop(columns="y").sub(part["y"], axis=0)
            g = err.groupby(err.index.tz_convert(tz).strftime("%Y-%m"))
            monthly.append(pd.concat({"MAE": g.agg(lambda e: e.abs().mean()), "bias": g.mean()}, names=["metric", "month"]).assign(refit=refit))
        pick = pb.chosen(s["select"])
        print(refit, "chosen on the selection year:", pick, "| proposed:", bool(pick) and pb.confirmed(pick, s["confirm"], s["latest"]))
    out = cfg.path("reports_dir") / "price_bias"
    out.mkdir(exist_ok=True)
    t = pd.concat(tables).set_index(["refit", "period", "variant"]).round(3)
    t.to_csv(out / "summary.csv")
    m = pd.concat(monthly).set_index("refit", append=True).round(2)
    m.to_csv(out / "monthly.csv")
    print(t.to_string(), m.to_string(), sep="\n")


if __name__ == "__main__":
    main()
