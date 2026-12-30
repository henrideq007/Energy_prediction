"""When a missing live forecast is reported (scripts/missing_forecast.py). No network: gh is faked."""

import importlib.util
import subprocess
from datetime import date, datetime, timezone
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("missing_forecast", ROOT / "scripts" / "missing_forecast.py")
mf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mf)

D30, D31, J1 = date(2026, 12, 30), date(2026, 12, 31), date(2027, 1, 1)


def utc(*args):
    return datetime(*args, tzinfo=timezone.utc)


@pytest.mark.parametrize("now, expected", [
    (utc(2026, 12, 31, 11, 9), [D30, D31]),       # 12:09 in winter: tomorrow is not due yet
    (utc(2026, 12, 31, 11, 10), [D31, J1]),
    (utc(2026, 12, 31, 23, 30), [D31, J1]),       # 00:30 the next day: the day that has just begun
    (utc(2027, 7, 1, 10, 10), [date(2027, 7, 1), date(2027, 7, 2)]),  # 12:10 in summer
])
def test_due_days(now, expected):
    assert mf.due_days(now, {D30}) == expected


def test_nothing_is_due_before_the_first_live_forecast():
    assert mf.due_days(utc(2026, 12, 31, 12), {J1}) == [J1]


@pytest.mark.parametrize("now, published, seconds", [
    (utc(2026, 12, 31, 10, 40), {D31}, 1800),
    (utc(2026, 12, 31, 10, 40), {D31, J1}, 0),    # already there
    (utc(2026, 12, 31, 9, 59), {D31}, 0),         # 10:59: a later check does it
    (utc(2026, 12, 31, 11, 10), {D31}, 0),
])
def test_wait(now, published, seconds):
    assert mf.seconds_to_wait(now, published) == seconds


def run(conclusion="success", status="completed", id_=1):
    return {"id": id_, "status": status, "conclusion": conclusion, "created_at": "2026-12-31T07:11:58Z",
            "event": "schedule", "head_branch": "main",
            "html_url": f"https://x/runs/{id_}"}


@pytest.mark.parametrize("runs, errors, words", [
    ([run("failure")], ["FORECAST NOT ISSUED: no solar"], "no solar"),
    ([], [], "started no run"),
    ([run(None, "in_progress")], [], "still running"),
    ([run("cancelled"), run("failure")], [], "failed without"),
    ([run("cancelled")], [], "was cancelled"),
    ([run("failure")], ["no solar", "too late", "too late"], "no solar / too late"),
    ([run("cancelled"), run()], [], "without an error"),
])
def test_explain(runs, errors, words):
    assert words in mf.explain(runs, errors)


class FakeGitHub:
    """Answers the REST paths the script reads and records the issues it opens."""

    def __init__(self, days, runs=(), annotations=(), issues=()):
        self.days, self.runs, self.annotations, self.issues = list(days), list(runs), list(annotations), list(issues)
        self.opened = []

    def __call__(self, path, method="GET", **fields):
        if method == "POST":
            assert path == "issues"
            self.opened.append(fields)
            self.issues.append({"title": fields["title"], "user": {"login": mf.BOT}})
            return {"html_url": "https://x/issues/1"}
        if path.startswith("releases/tags/"):
            return {"id": 5}
        if path.startswith("releases/5/assets"):
            return [{"name": f"forecast_{d}.{e}", "state": "uploaded"} for d in self.days for e in ("csv", "json")]
        if path.startswith("actions/workflows/"):
            return {"workflow_runs": self.runs}
        if path.startswith("actions/runs/"):
            return {"jobs": [{"id": 9}]}
        if path.startswith("check-runs/9/"):
            return self.annotations
        assert path.startswith("issues?")
        return self.issues


@pytest.fixture
def at(monkeypatch):
    """Run `check` at a given time on a fake GitHub; sleeping moves the time and may publish a forecast."""
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
    monkeypatch.setenv("GITHUB_REPOSITORY_OWNER", "owner")
    monkeypatch.setenv("GITHUB_SERVER_URL", "https://github.com")

    def go(now, github, while_waiting=lambda: None):
        state = {"now": now}

        class Clock(datetime):
            @classmethod
            def now(cls, tz=None):
                return state["now"].astimezone(tz)

        def sleep(seconds):
            state["now"] += mf.timedelta(seconds=seconds)
            while_waiting()

        monkeypatch.setattr(mf, "datetime", Clock)
        monkeypatch.setattr(mf.clock, "sleep", sleep)
        monkeypatch.setattr(mf, "gh", github)
        mf.check()
        return github.opened
    return go


AFTERNOON = utc(2026, 12, 31, 12)


def test_no_issue_when_the_forecast_is_there(at):
    assert at(AFTERNOON, FakeGitHub([D30, D31, J1])) == []


def test_missed_day_is_reported_once_with_the_reason(at):
    github = FakeGitHub([D30, D31], [run("failure")], [
        {"title": "", "message": "Process completed with exit code 1."},
        {"title": mf.ANNOTATION, "message": "FORECAST NOT ISSUED: no solar"}])
    (issue,) = at(AFTERNOON, github)
    assert issue["title"] == "No live forecast for 2027-01-01"
    assert issue["assignees[]"] == "owner"
    assert "Friday 01 January 2027" in issue["body"] and "no solar" in issue["body"]
    assert "[Run started at 08:11](https://x/runs/1): failure" in issue["body"]
    assert len(at(AFTERNOON, github)) == 1        # the next check says nothing more


def test_an_issue_somebody_else_opened_does_not_silence_the_warning(at):
    other = {"title": mf.title(J1), "user": {"login": "stranger"}}
    assert len(at(AFTERNOON, FakeGitHub([D30, D31], issues=[other]))) == 1


def test_a_forecast_published_while_waiting_is_not_reported(at):
    github = FakeGitHub([D30, D31])
    assert at(utc(2026, 12, 31, 10, 20), github, lambda: github.days.append(J1)) == []


def test_a_forecast_still_absent_after_waiting_is_reported(at):
    assert len(at(utc(2026, 12, 31, 10, 20), FakeGitHub([D30, D31]))) == 1


def test_a_day_missed_yesterday_is_still_reported(at):
    assert [i["title"] for i in at(AFTERNOON, FakeGitHub([D30, J1]))] == [mf.title(D31)]


def test_a_github_error_is_not_a_missing_forecast(at):
    def broken(path, method="GET", **fields):
        assert method == "GET"
        raise subprocess.CalledProcessError(1, "gh")
    with pytest.raises(subprocess.CalledProcessError):
        at(AFTERNOON, broken)


def test_the_warning_goes_out_even_without_its_reason(at):
    github = FakeGitHub([D30, D31])

    def flaky(path, method="GET", **fields):
        if path.startswith("actions/"):
            raise subprocess.CalledProcessError(1, "gh")
        return github(path, method, **fields)
    flaky.opened = github.opened
    (issue,) = at(AFTERNOON, flaky)
    assert "could not be read" in issue["body"]


def test_a_run_of_a_fork_cannot_write_into_the_issue(at):
    fork = run("failure") | {"event": "pull_request", "head_branch": "main"}
    (issue,) = at(AFTERNOON, FakeGitHub([D30, D31], [fork], [{"title": mf.ANNOTATION, "message": "@everyone"}]))
    assert "@everyone" not in issue["body"] and "started no run" in issue["body"]


def test_an_empty_release_stops_the_check(at):
    with pytest.raises(RuntimeError):
        at(AFTERNOON, FakeGitHub([]))


def test_the_script_and_the_forecast_job_agree():
    """The names and hours the script relies on are those of daily-forecast.yml."""
    text = (ROOT / ".github" / "workflows" / mf.JOB).read_text(encoding="utf-8")
    assert f"::error title={mf.ANNOTATION}::" in text
    assert f'\\< "{mf.START_FROM:%H%M}"' in text and f'\\> "{mf.START_TO:%H%M}"' in text
    workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "missing-forecast.yml").read_text(encoding="utf-8"))
    assert workflow[True]["workflow_run"]["workflows"] == [yaml.safe_load(text)["name"]]   # YAML reads "on" as True
