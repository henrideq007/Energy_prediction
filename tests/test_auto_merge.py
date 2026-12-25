"""Which pull requests may merge without Henri (scripts/auto_merge.py). No network: gh is faked."""

import copy
import importlib.util
import subprocess
from pathlib import Path

import pytest
import yaml

spec = importlib.util.spec_from_file_location(
    "auto_merge", Path(__file__).resolve().parents[1] / "scripts" / "auto_merge.py")
am = importlib.util.module_from_spec(spec)
spec.loader.exec_module(am)

REPO = "owner/repo"
HEAD, BASE = "a" * 40, "b" * 40
PR = {
    "number": 7, "state": "open", "merged": False, "draft": False, "labels": [], "user": {"login": "owner"},
    "base": {"ref": "main", "repo": {"full_name": REPO}},
    "head": {"ref": "claude/x", "sha": HEAD, "repo": {"full_name": REPO}},
}


def pr_with(**changes):
    pr = copy.deepcopy(PR)
    for path, value in changes.items():
        *parents, key = path.split("__")
        node = pr
        for parent in parents:
            node = node[parent]
        node[key] = value
    return pr


def test_claude_pull_request_is_a_candidate():
    assert am.is_candidate(PR, "Owner")


@pytest.mark.parametrize("changes", [
    {"state": "closed"},
    {"draft": True},
    {"labels": [{"name": "hold"}]},
    {"labels": [{"name": "Hold"}]},
    {"user__login": "stranger"},
    {"base__ref": "other"},
    {"head__ref": "feature/x"},
    {"head__repo": None},
    {"head__repo__full_name": "stranger/repo"},
])
def test_other_pull_requests_are_not(changes):
    assert not am.is_candidate(pr_with(**changes), "owner")


def check(id_, conclusion, name="test", app="github-actions"):
    return {"id": id_, "name": name, "conclusion": conclusion, "app": {"slug": app}}


@pytest.mark.parametrize("runs, passed", [
    ([], False),
    ([check(1, "success")], True),
    ([check(1, None)], False),
    ([check(1, "success"), check(2, "failure")], False),
    ([check(1, "failure"), check(2, "success")], True),
    ([check(1, "success", app="other")], False),
])
def test_ci_passed(runs, passed):
    assert am.ci_passed(runs) is passed


@pytest.mark.parametrize("file, held", [
    ({"filename": "src/energy_forecast/features.py"}, False),
    ({"filename": "docs/agent/STATE.md"}, False),
    ({"filename": ".github/workflows/ci.yml"}, True),
    ({"filename": "old.yml", "previous_filename": ".github/workflows/ci.yml"}, True),
    ({"filename": "CLAUDE.md"}, True),
    ({"filename": "docs/agent/RUNBOOK.md"}, True),
    ({"filename": "scripts/auto_merge.py"}, True),
    ({"filename": "config/config.yaml"}, True),
    ({"filename": "src/CLAUDE.md"}, True),
    ({"filename": ".mcp.json"}, True),
    ({"filename": "docs/DECISIONS.md"}, True),
])
def test_hold_reason(file, held):
    assert bool(am.hold_reason([file])) is held


def test_unlistable_pull_request_is_held():
    assert am.hold_reason([{"filename": "a"}] * am.MAX_FILES)


def test_failed_pull_request_is_retried_only_when_main_moves():
    statuses = [{"context": "auto-merge", "state": "failure", "description": f"Conflicts with main ({BASE[:7]})"}]
    assert am.already_failed(statuses, BASE)
    assert not am.already_failed(statuses, "c" * 40)
    assert not am.already_failed([], BASE)


@pytest.fixture
def github(monkeypatch):
    """Fake GitHub: records writes; `state` can be changed by a test."""
    state = {"pr": PR, "main": BASE, "statuses": [], "merge_error": False, "open": [], "files": {}, "writes": []}

    def fake(path, method="GET", **fields):
        if method != "GET":
            state["writes"].append((path, fields))
            if path.endswith("/merge") and state["merge_error"]:
                raise subprocess.CalledProcessError(1, "gh")
            return {}
        if path.startswith("git/ref"):
            return {"object": {"sha": state["main"]}}
        if path.startswith("pulls?"):
            return state["open"]
        if "/files" in path:
            return state["files"].get(path.split("/")[1], [])
        if "/check-runs" in path:
            return {"check_runs": [check(1, "success")]}
        if "/statuses" in path:
            sha = path.split("/")[1]
            return state["statuses"] if sha == HEAD else []
        return state["pr"]

    monkeypatch.setattr(am, "gh", fake)
    for key, value in {"NUMBER": "7", "HEAD": HEAD, "BASE": BASE, "RESULT": "success",
                       "GITHUB_REPOSITORY": REPO, "GITHUB_REPOSITORY_OWNER": "owner",
                       "GITHUB_SERVER_URL": "https://github.com", "GITHUB_RUN_ID": "1"}.items():
        monkeypatch.setenv(key, value)
    return state


def written(state):
    return [path for path, _ in state["writes"]]


def test_finish_merges_the_tested_commit(github):
    am.finish()
    assert github["writes"][0] == ("pulls/7/merge", {"sha": HEAD, "merge_method": "merge"})


@pytest.mark.parametrize("change", [
    {"main": "c" * 40},
    {"pr": pr_with(head__sha="d" * 40)},
    {"pr": pr_with(labels=[{"name": "hold"}])},
])
def test_finish_leaves_a_changed_situation_alone(github, change):
    github.update(change)
    am.finish()
    assert github["writes"] == []


@pytest.mark.parametrize("result", ["conflict", "failure"])
def test_finish_never_merges_a_failure_and_comments_once(github, monkeypatch, result):
    monkeypatch.setenv("RESULT", result)
    am.finish()
    assert written(github) == [f"statuses/{HEAD}", "issues/7/comments"]
    github["statuses"] = [{"context": "auto-merge", "state": "failure", "description": "x"}]
    github["writes"].clear()
    am.finish()
    assert written(github) == [f"statuses/{HEAD}"]


def test_refused_merge_is_reported(github):
    github["merge_error"] = True
    am.finish()
    assert written(github) == ["pulls/7/merge", f"statuses/{HEAD}", "issues/7/comments"]


def test_lost_merge_answer_is_not_reported_as_a_failure(github):
    github["merge_error"] = True
    github["pr"] = pr_with(merged=True)
    am.finish()
    assert written(github) == ["pulls/7/merge"]


@pytest.fixture
def output(monkeypatch, tmp_path):
    path = tmp_path / "output"
    path.touch()
    monkeypatch.setenv("GITHUB_OUTPUT", str(path))
    return path


def test_pick_skips_held_and_failed_pull_requests(github, output):
    held, failed, ready = pr_with(number=1, head__sha="1" * 40), PR, pr_with(number=9, head__sha="9" * 40)
    github["open"] = [held, failed, ready]
    github["files"] = {"1": [{"filename": "config/config.yaml"}]}
    github["statuses"] = [{"context": "auto-merge", "state": "failure", "description": f"x ({BASE[:7]})"}]
    am.pick()
    assert output.read_text() == f"number=9\nhead={'9' * 40}\nbase={BASE}\n"
    assert written(github) == [f"statuses/{'1' * 40}"]


def test_pick_marks_a_held_pull_request_once(github, output):
    github["open"] = [PR]
    github["files"] = {"7": [{"filename": "docs/DECISIONS.md"}]}
    github["statuses"] = [{"context": "auto-merge", "state": "pending", "description": "Waits for Henri"}]
    am.pick()
    assert output.read_text() == "" and github["writes"] == []


def test_no_auto_merge_job_is_named_like_the_ci_check():
    workflows = Path(__file__).resolve().parents[1] / ".github" / "workflows"
    assert am.CI_CHECK in yaml.safe_load((workflows / "ci.yml").read_text())["jobs"]
    assert am.CI_CHECK not in yaml.safe_load((workflows / "auto-merge.yml").read_text())["jobs"]


def test_marking_ready_or_removing_hold_starts_auto_merge_through_ci():
    workflows = Path(__file__).resolve().parents[1] / ".github" / "workflows"
    ci = yaml.safe_load((workflows / "ci.yml").read_text())
    auto = yaml.safe_load((workflows / "auto-merge.yml").read_text())
    # YAML 1.1 reads the key `on` as True
    assert {"opened", "synchronize", "reopened", "ready_for_review", "unlabeled"} <= set(ci[True]["pull_request"]["types"])
    assert auto[True]["workflow_run"]["workflows"] == [ci["name"]]
    assert "pull_request_target" not in auto[True]  # GitHub refuses to start it
