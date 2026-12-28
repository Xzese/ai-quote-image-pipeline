"""Run only from the default branch. Never execute PR contents or job logs."""

import json
import os
from pathlib import Path
import re
import subprocess


def api(path, *args):
    repo = os.environ["GITHUB_REPOSITORY"]
    return subprocess.check_output(
        ["gh", "api", f"repos/{repo}/{path}", *args], text=True
    )


def eligible(pr, repo):
    return (
        pr["state"] == "open"
        and not pr["draft"]
        and pr["user"]["login"] == "dependabot[bot]"
        and pr["base"]["ref"] == "main"
        and (pr["head"]["repo"] or {}).get("full_name") == repo
        and pr["head"]["ref"].startswith("dependabot/")
        and re.fullmatch("[0-9a-f]{40}", pr["head"]["sha"]) is not None
    )


def recover(run, repo):
    if (run.get("head_repository") or {}).get("full_name") != repo or run[
        "path"
    ] != ".github/workflows/ci.yml":
        return
    main = (
        run["event"] in ("push", "schedule")
        and run["head_branch"] == "main"
        and run["conclusion"] == "success"
    )
    failed = (
        run["event"] == "pull_request"
        and run["conclusion"] == "failure"
        and run["run_attempt"] == 1
    )
    if not (main or failed):
        return

    pulls = json.loads(api("pulls?base=main&state=open&per_page=100"))
    blocked = []
    for pr in pulls:
        if not eligible(pr, repo):
            continue
        sha = pr["head"]["sha"]
        if failed and (
            run["head_sha"] != sha or run["head_branch"] != pr["head"]["ref"]
        ):
            continue
        number = int(pr["number"])
        diff = json.loads(api(f"compare/main...{sha}?per_page=1"))
        if diff["behind_by"] and diff["ahead_by"]:
            # GitHub merges main into the PR only if the head is unchanged.
            try:
                api(
                    f"pulls/{number}/update-branch",
                    "-X",
                    "PUT",
                    "-f",
                    f"expected_head_sha={sha}",
                )
            except subprocess.CalledProcessError:
                blocked.append(number)
                continue
            print(
                f"Updated #{number} from main. Check for a workflow approval request."
            )
        elif failed and not diff["behind_by"]:
            retry_transport(run, number, repo)
    if blocked:
        raise SystemExit(
            f"Could not refresh PRs {blocked}. Check conflicts and permissions."
        )


def retry_transport(run, number, repo):
    run_id = int(run["id"])
    jobs = json.loads(api(f"actions/runs/{run_id}/attempts/1/jobs"))["jobs"]
    failures = [
        job for job in jobs if job["conclusion"] == "failure" and job["name"] == "test"
    ]
    if len(failures) != 1:
        return
    job = failures[0]
    if not any(
        step["name"]
        in ("Install dependencies", "Set up Python", "Checkout code and submodules")
        and step["conclusion"] == "failure"
        for step in job["steps"]
    ):
        return
    tail = api(f"actions/jobs/{int(job['id'])}/logs")[-32768:]
    if not re.search(
        r"Connection reset by peer|Temporary failure in name resolution|ReadTimeoutError|ETIMEDOUT|ECONNRESET",
        tail,
    ):
        return
    if re.search(r"DO NOT MATCH THE HASHES|ResolutionImpossible|Requires-Python", tail):
        return
    current = json.loads(api(f"pulls/{number}"))
    if (
        eligible(current, repo)
        and current["head"]["sha"] == run["head_sha"]
        and json.loads(api(f"actions/runs/{run_id}"))["run_attempt"] == 1
    ):
        api(f"actions/runs/{run_id}/rerun-failed-jobs", "-X", "POST")
        print(f"Retried the failed network operation for #{number} once.")


if __name__ == "__main__":
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    recover(event["workflow_run"], os.environ["GITHUB_REPOSITORY"])
