"""Opens a GitHub issue when a day has no live forecast (missing-forecast.yml; standard library + gh only).

A delivery day D is due once its last chance has passed: 12:00 Brussels on D-1, plus a margin for the upload.
The issue is assigned to the repository owner, which is what makes GitHub notify them. A day is reported once,
even if its issue was closed since. Any GitHub error while looking stops the script: "could not look" is never read as "missing",
and GitHub tells the owner about the failed run.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import subprocess
import time as clock
from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

log = logging.getLogger("missing_forecast")

TZ = ZoneInfo("Europe/Brussels")
DUE = time(12, 10)           # `predict` issues nothing from 12:00 on; the rest is margin for the upload
WAIT_FROM = time(11, 0)      # a check that starts between the two waits for DUE
START_FROM, START_TO = time(6, 0), time(11, 50)  # a run of daily-forecast.yml only works if it starts in between
LOOK_BACK = 2                # days checked: the one just due, and the one before in case no check ran in time
JOB = "daily-forecast.yml"
BOT = "github-actions[bot]"
ANNOTATION = "No forecast issued"  # title of the error daily-forecast.yml writes with the reason


def due_days(now: datetime, published: set[date]) -> list[date]:
    """Delivery days that should have a forecast by `now`, never earlier than the first live forecast."""
    local = now.astimezone(TZ)
    last = local.date() + timedelta(days=1 if local.time() >= DUE else 0)
    days = [last - timedelta(days=i) for i in reversed(range(LOOK_BACK))]
    return [d for d in days if d >= min(published)]


def seconds_to_wait(now: datetime, published: set[date]) -> float:
    """Time left until tomorrow's forecast is due, when it is close and the forecast is not there yet."""
    local = now.astimezone(TZ)
    if local.date() + timedelta(days=1) in published or not WAIT_FROM <= local.time() < DUE:
        return 0
    return (datetime.combine(local.date(), DUE, TZ) - local).total_seconds()


def title(day: date) -> str:
    return f"No live forecast for {day:%Y-%m-%d}"


def explain(runs: list[dict], errors: list[str]) -> str:
    """What the forecast job did that morning, from its runs and the errors they reported."""
    if errors:
        return "The job ran but refused to issue a forecast: " + " / ".join(dict.fromkeys(errors))
    if not runs:
        return (f"GitHub started no run of the job between {START_FROM:%H:%M} and {START_TO:%H:%M} Brussels, "
                "the only time a run can produce the forecast.")
    if any(r["status"] != "completed" for r in runs):
        return "The job was still running after noon."
    if any(r["conclusion"] in ("failure", "timed_out", "startup_failure") for r in runs):
        return "The job failed without giving a reason; its log says more."
    if all(r["conclusion"] == "cancelled" for r in runs):
        return "Every run of the job was cancelled."
    return "The job ran without an error, but no forecast was published."


def body(day: date, reason: str, runs: list[dict], repo_url: str) -> str:
    lines = [f"No forecast was published for {day:%A %d %B %Y}. It was due on {day - timedelta(days=1):%A %d %B} "
             "before 12:00 Brussels and can no longer be made: the auction has closed.", "", f"**Why:** {reason}", ""]
    lines += [f"- [Run started at {started(r):%H:%M}]({r['html_url']}): {r['conclusion'] or r['status']}" for r in runs]
    lines += ["", f"All runs of the job: {repo_url}/actions/workflows/{JOB}", "",
              "The day counts as missed in the live accuracy summary. The job tries again by itself the next morning. "
              "Closing this issue is safe: the same day is not reported twice."]
    return "\n".join(lines)


def started(run: dict) -> datetime:
    return datetime.fromisoformat(run["created_at"].replace("Z", "+00:00")).astimezone(TZ)


def gh(path: str, method: str = "GET", **fields: str) -> dict | list:
    """Call the GitHub REST API; raises CalledProcessError on an error response."""
    cmd = ["gh", "api", "-X", method, f"repos/{os.environ['GITHUB_REPOSITORY']}/{path}"]
    for key, value in fields.items():
        cmd += ["-f", f"{key}={value}"]
    return json.loads(subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True).stdout)


def gh_list(path: str, key: str | None = None) -> list[dict]:
    """All pages of a list endpoint."""
    items: list[dict] = []
    page = 1
    while True:
        answer = gh(f"{path}{'&' if '?' in path else '?'}per_page=100&page={page}")
        batch = answer[key] if key else answer
        items += batch
        if len(batch) < 100:
            return items
        page += 1


def published_days() -> set[date]:
    """Delivery days with a forecast file in the release `forecasts`."""
    release = gh("releases/tags/forecasts")["id"]
    names = [a["name"] for a in gh_list(f"releases/{release}/assets") if a["state"] == "uploaded"]
    days = {date.fromisoformat(m[1]) for n in names if (m := re.fullmatch(r"forecast_(\d{4}-\d\d-\d\d)\.json", n))}
    if not days:
        raise RuntimeError("the release `forecasts` holds no forecast file")
    return days


def morning_runs(day: date) -> list[dict]:
    """Runs of the forecast job that could have produced the forecast of `day`, oldest first.

    Only those of main: the repository is public, and a run of a fork must not write into the issue.
    """
    eve = day - timedelta(days=1)
    start, end = (datetime.combine(eve, t, TZ).astimezone(timezone.utc) for t in (START_FROM, START_TO))
    runs = gh_list(f"actions/workflows/{JOB}/runs?created={start:%Y-%m-%dT%H:%M:%SZ}..{end:%Y-%m-%dT%H:%M:%SZ}",
                   "workflow_runs")
    ours = [r for r in runs if r["event"] in ("schedule", "workflow_dispatch") and r["head_branch"] == "main"]
    return sorted(ours, key=lambda r: r["created_at"])


def reported_errors(runs: list[dict]) -> list[str]:
    """Reasons the job gave for not issuing a forecast."""
    errors = []
    for run in runs:
        if run["conclusion"] != "failure":
            continue
        for job in gh_list(f"actions/runs/{run['id']}/jobs", "jobs"):
            errors += [a["message"] for a in gh_list(f"check-runs/{job['id']}/annotations") if a["title"] == ANNOTATION]
    return [e for e in errors if e]


def open_issue(heading: str, text: str) -> None:
    owner = os.environ["GITHUB_REPOSITORY_OWNER"]
    issue = gh("issues", "POST", title=heading, body=f"@{owner}\n\n{text}", **{"assignees[]": owner})
    log.info("opened %s", issue["html_url"])


def check() -> None:
    published = published_days()
    wait = seconds_to_wait(datetime.now(timezone.utc), published)
    if wait:
        log.info("Tomorrow's forecast is not there yet; looking again at %s Brussels.", f"{DUE:%H:%M}")
        clock.sleep(wait)
        published = published_days()
    missing = [d for d in due_days(datetime.now(timezone.utc), published) if d not in published]
    if not missing:
        log.info("No forecast is missing.")
        return
    known = {i["title"] for i in gh_list("issues?state=all") if i["user"]["login"] == BOT}
    repo_url = f"{os.environ['GITHUB_SERVER_URL']}/{os.environ['GITHUB_REPOSITORY']}"
    for day in missing:
        if title(day) in known:
            log.info("%s is missing and already reported.", day)
            continue
        runs: list[dict] = []
        try:
            runs = morning_runs(day)
            reason = explain(runs, reported_errors(runs))
        except subprocess.CalledProcessError:   # the warning matters more than its reason
            reason = "The reason could not be read from GitHub."
        open_issue(title(day), body(day, reason, runs, repo_url))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true", help="open a test issue, to see that the warning arrives")
    if parser.parse_args().test:
        open_issue("Test of the missing forecast warning", "This is a test: no forecast is missing. You can close this issue.")
    else:
        check()
