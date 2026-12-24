"""Rules and GitHub calls of .github/workflows/auto-merge.yml (standard library + gh only).

A pull request merges on its own when it is Claude's (branch claude/* or agent/* of this repository,
opened with Henri's account), targets main, is not a draft, has no "hold" label, and passed CI.
It waits for Henri when it changes the rules agents work under, the parameters in config.yaml, or
adds a decision still marked Proposed: see `hold_reason`.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys

log = logging.getLogger("auto_merge")

BRANCH_PREFIXES = ("claude/", "agent/")
HOLD_LABEL = "hold"
CI_CHECK = "test"
STATUS = "auto-merge"
MAX_FILES = 3000  # GitHub lists no more files than this for one pull request
PROTECTED = (".github/", ".claude/", "CLAUDE.md", "docs/agent/RUNBOOK.md", "docs/agent/SCHEDULED_TASK.md",
             "scripts/auto_merge.py")
CONFIG = "config/config.yaml"
DECISIONS = "docs/DECISIONS.md"
FAILURES = {
    "conflict": "Conflicts with main",
    "failure": "Tests fail once merged with main",
    "refused": "GitHub refused the merge",
}


def is_candidate(pr: dict, owner: str) -> bool:
    """True for an open, ready pull request of Claude's that nobody put on hold."""
    head = pr["head"]
    return (
        pr["state"] == "open"
        and not pr["draft"]
        and pr["base"]["ref"] == "main"
        and head["repo"] is not None  # the fork was deleted
        and head["repo"]["full_name"] == pr["base"]["repo"]["full_name"]
        and head["ref"].startswith(BRANCH_PREFIXES)
        and pr["user"]["login"].lower() == owner.lower()
        and HOLD_LABEL not in {label["name"] for label in pr["labels"]}
    )


def ci_passed(check_runs: list[dict]) -> bool:
    """True when the newest CI test run on the commit succeeded (a name alone could come from another app)."""
    runs = [c for c in check_runs if c["name"] == CI_CHECK and c["app"]["slug"] == "github-actions"]
    return bool(runs) and max(runs, key=lambda c: c["id"])["conclusion"] == "success"


def hold_reason(files: list[dict]) -> str | None:
    """Why these changed files need Henri, or None."""
    if len(files) >= MAX_FILES:
        return "too many files to check"
    for f in files:
        for path in (f["filename"], f.get("previous_filename") or ""):
            if path.startswith(PROTECTED):
                return f"changes {path}"
            if path == CONFIG:
                return f"changes parameters in {path}"
        if f["filename"] == DECISIONS:
            if "patch" not in f:
                return f"{DECISIONS} change is too large to check"
            added = [line for line in f["patch"].splitlines() if line.startswith("+")]
            if any("Proposed" in line for line in added):
                return "adds a decision still marked Proposed"
    return None


def already_failed(statuses: list[dict], base: str) -> bool:
    """True when this commit already failed against this very main (statuses are newest first)."""
    latest = next((s for s in statuses if s["context"] == STATUS), None)
    return latest is not None and latest["state"] == "failure" and base[:7] in latest["description"]


def gh(path: str, method: str = "GET", **fields: str) -> dict | list:
    """Call the GitHub REST API; raises CalledProcessError on an error response."""
    cmd = ["gh", "api", "-X", method, f"repos/{os.environ['GITHUB_REPOSITORY']}/{path}"]
    for key, value in fields.items():
        cmd += ["-f", f"{key}={value}"]
    out = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True).stdout
    return json.loads(out) if out.strip() else {}


def gh_list(path: str) -> list[dict]:
    """All pages of a list endpoint."""
    items: list[dict] = []
    page = 1
    while True:
        batch = gh(f"{path}{'&' if '?' in path else '?'}per_page=100&page={page}")
        items += batch
        if len(batch) < 100:
            return items
        page += 1


def main_sha() -> str:
    return gh("git/ref/heads/main")["object"]["sha"]


def run_url() -> str:
    env = os.environ
    return f"{env['GITHUB_SERVER_URL']}/{env['GITHUB_REPOSITORY']}/actions/runs/{env['GITHUB_RUN_ID']}"


def set_status(sha: str, state: str, description: str) -> None:
    gh(f"statuses/{sha}", "POST", state=state, context=STATUS, description=description[:140],
       target_url=run_url())


def pick() -> None:
    """Write the oldest pull request that may merge to the job outputs; write nothing when there is none."""
    base = main_sha()
    for pr in gh_list("pulls?state=open&base=main&sort=created&direction=asc"):
        number, sha = pr["number"], pr["head"]["sha"]
        if not is_candidate(pr, os.environ["GITHUB_REPOSITORY_OWNER"]):
            log.info("#%s: not a candidate", number)
            continue
        if not ci_passed(gh(f"commits/{sha}/check-runs?check_name={CI_CHECK}&per_page=100")["check_runs"]):
            log.info("#%s: CI has not passed", number)
            continue
        statuses = gh_list(f"commits/{sha}/statuses")
        reason = hold_reason(gh_list(f"pulls/{number}/files"))
        if reason:
            log.info("#%s: waits for Henri, %s", number, reason)
            if not any(s["context"] == STATUS for s in statuses):
                set_status(sha, "pending", f"Waits for Henri: {reason}")
            continue
        if already_failed(statuses, base):
            log.info("#%s: already failed against this main", number)
            continue
        log.info("#%s: picked", number)
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as out:
            out.write(f"number={number}\nhead={sha}\nbase={base}\n")
        return
    log.info("nothing to merge")


def report_failure(number: str, head: str, base: str, kind: str) -> None:
    """Mark the commit as failed; comment once per commit, so that whoever opened the PR can fix it."""
    first = not any(s["context"] == STATUS and s["state"] == "failure"
                    for s in gh_list(f"commits/{head}/statuses"))
    text = FAILURES[kind]
    set_status(head, "failure", f"{text} ({base[:7]})")
    if first:
        gh(f"issues/{number}/comments", "POST",
           body=f"Not merged automatically. {text} ({base[:7]}, [run]({run_url()})). "
                "Update the branch with main and push; it is then tried again.")


def finish() -> None:
    """Merge the tested pull request, or report why it cannot merge."""
    number, head, base, result = (os.environ[k] for k in ("NUMBER", "HEAD", "BASE", "RESULT"))
    pr = gh(f"pulls/{number}")
    if pr["head"]["sha"] != head or not is_candidate(pr, os.environ["GITHUB_REPOSITORY_OWNER"]):
        log.info("#%s changed since it was picked; left alone", number)
        return
    if main_sha() != base:
        log.info("main moved during the test; the next run tests #%s again", number)
        return
    if result != "success":
        report_failure(number, head, base, "conflict" if result == "conflict" else "failure")
        return
    try:
        gh(f"pulls/{number}/merge", "PUT", sha=head, merge_method="merge")
    except subprocess.CalledProcessError:
        report_failure(number, head, base, "refused")
        return
    set_status(head, "success", "Merged automatically")
    log.info("#%s merged", number)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    {"pick": pick, "finish": finish}[sys.argv[1]]()
