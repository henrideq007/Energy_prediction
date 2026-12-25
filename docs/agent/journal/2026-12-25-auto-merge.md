# 2026-12-25: automatic merging of agent pull requests

Interactive, started by Henri. Branch `claude/project-thread-tj6gd0`.

- PR #16 (merged by Henri): `.github/workflows/auto-merge.yml` + `scripts/auto_merge.py`. Henri confirmed what still waits
  for him: workflows, agent rules, `config/config.yaml`, `docs/DECISIONS.md`.
- First run on `main` (51689428704): rules ran cleanly, no pull request was open.
- Proposed to Henri: update RUNBOOK sections 3 and 6, which still say that he merges every pull request.
- PR #17 (these notes) was meant to be the first automatic merge, but was merged by hand before CI finished. The pull
  request that adds this line is the next test: if nobody merged it by hand, the merge job works on GitHub.
- PR #18 was merged by the workflow, about 6 minutes after it was opened. PR #20 was held for Henri as intended.
- PR #20: marking a draft ready started nothing, because GitHub blocks `pull_request_target` by default in public
  repositories since 2026-12-02. CI now runs on `ready_for_review` and `unlabeled`, and its end starts auto-merge.
- Seen only in unit tests so far: the comment on a conflict or on red tests.
