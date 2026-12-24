"""The data-cache archive must round-trip and never write outside data/."""

import importlib.util
import json
import subprocess
import tarfile
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "publish_data", Path(__file__).resolve().parents[1] / "scripts" / "publish_data.py")
publish_data = importlib.util.module_from_spec(spec)
spec.loader.exec_module(publish_data)


def test_archive_round_trip(tmp_path):
    src = tmp_path / "src"
    (src / "data" / "raw" / "entsoe").mkdir(parents=True)
    (src / "data" / "raw" / "entsoe" / "price_BE.parquet").write_bytes(b"x")
    (src / "data" / "raw" / ".gitkeep").write_text("")
    (src / "data" / "external").mkdir(parents=True)
    (src / "data" / "external" / "eua_prices.csv").write_text("date,price\n")

    archive = publish_data.build_archive(src, tmp_path / "cache.tar.gz")
    names = tarfile.open(archive).getnames()
    assert "data/raw/entsoe/price_BE.parquet" in names
    assert not any(n.endswith(".gitkeep") for n in names)

    dst = tmp_path / "dst"
    publish_data.extract_archive(archive, dst)
    assert (dst / "data" / "raw" / "entsoe" / "price_BE.parquet").read_bytes() == b"x"
    assert (dst / "data" / "external" / "eua_prices.csv").exists()


def test_extract_ignores_paths_outside_data(tmp_path):
    evil = tmp_path / "evil.tar.gz"
    payload = tmp_path / "payload.txt"
    payload.write_text("pwned")
    with tarfile.open(evil, "w:gz") as tar:
        tar.add(payload, arcname="src/energy_forecast/evil.py")
        tar.add(payload, arcname="data/raw/ok.txt")
    dst = tmp_path / "dst"
    publish_data.extract_archive(evil, dst)
    assert (dst / "data" / "raw" / "ok.txt").exists()
    assert not (dst / "src").exists()


def test_eex_reports_are_not_published(tmp_path):
    src = tmp_path / "src"
    (src / "data" / "raw" / "eex").mkdir(parents=True)
    (src / "data" / "raw" / "eex" / "emission-spot-primary-market-auction-report-2025-data.xlsx").write_bytes(b"x")
    (src / "data" / "raw" / "elia").mkdir(parents=True)
    (src / "data" / "raw" / "elia" / "wind_ods031_2025.parquet").write_bytes(b"x")

    names = tarfile.open(publish_data.build_archive(src, tmp_path / "cache.tar.gz")).getnames()
    assert not any(n.startswith("data/raw/eex") for n in names)
    assert "data/raw/elia/wind_ods031_2025.parquet" in names


def _fake_gh(monkeypatch, tmp_path, assets: dict[str, bytes], fail: str | None = None) -> list[list[str]]:
    """Replace `gh` by a fake REST API serving `assets`; the download of `fail` errors half-way."""
    names = list(assets)
    calls: list[list[str]] = []

    def run(cmd, stdout=None, **kw):
        calls.append(cmd)
        url = cmd[-1]
        if "/releases/tags/" in url:
            body = json.dumps({"assets": [{"id": i, "name": n} for i, n in enumerate(names)]})
            return subprocess.CompletedProcess(cmd, 0, stdout=body, stderr="")
        name = names[int(url.rsplit("/", 1)[1])]
        stdout.write(assets[name] if name != fail else b"partial")
        return subprocess.CompletedProcess(cmd, int(name == fail), stderr=b"boom")

    monkeypatch.setattr(publish_data.shutil, "which", lambda _: "gh")
    monkeypatch.setattr(publish_data.subprocess, "run", run)
    monkeypatch.setattr(publish_data, "ROOT", tmp_path)
    monkeypatch.setattr(publish_data, "ARCHIVE", tmp_path / "data" / "processed" / "raw-cache.tar.gz")
    monkeypatch.setattr(publish_data, "extract_archive", lambda archive: None)
    return calls


def test_restore_uses_rest_only(monkeypatch, tmp_path):
    """`gh release ...` needs GraphQL, which cloud sessions refuse (T54)."""
    calls = _fake_gh(monkeypatch, tmp_path, {"raw-cache.tar.gz": b"c", "dataset.parquet": b"d", "notes.md": b"n"})
    publish_data.restore(require=True)
    assert all(c[:2] == ["gh", "api"] for c in calls)
    out = tmp_path / "data" / "processed"
    assert sorted(f.name for f in out.iterdir()) == ["dataset.parquet", "raw-cache.tar.gz"]
    assert (out / "dataset.parquet").read_bytes() == b"d"


def test_failed_download_keeps_the_previous_file(monkeypatch, tmp_path):
    _fake_gh(monkeypatch, tmp_path, {"raw-cache.tar.gz": b"c", "dataset.parquet": b"new"}, fail="dataset.parquet")
    out = tmp_path / "data" / "processed"
    out.mkdir(parents=True)
    (out / "dataset.parquet").write_bytes(b"old")
    with pytest.raises(SystemExit):
        publish_data.restore(require=True)
    assert (out / "dataset.parquet").read_bytes() == b"old"
    assert not list(out.glob("*.part"))


def test_restore_without_archive_fails_when_required(monkeypatch, tmp_path):
    _fake_gh(monkeypatch, tmp_path, {"dataset.parquet": b"d"})
    with pytest.raises(SystemExit):
        publish_data.restore(require=True)
