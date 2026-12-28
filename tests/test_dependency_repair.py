"""Exercise recovery policies without writing to GitHub or downloading packages."""

import importlib.util
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from packaging.version import Version


def load_script(name):
    path = Path(__file__).resolve().parents[1] / ".github" / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


refresh = load_script("refresh_dependabot")
repair = load_script("repair_lock")
REPO = "owner/repo"
SHA = "a" * 40
BRANCH = "dependabot/github_actions/group"
RUN = dict(
    id=7,
    head_repository=dict(full_name=REPO),
    path=".github/workflows/ci.yml",
    event="pull_request",
    conclusion="failure",
    run_attempt=1,
    head_sha=SHA,
    head_branch=BRANCH,
)


@pytest.fixture
def pr():
    return dict(
        number=19,
        state="open",
        draft=False,
        base=dict(ref="main"),
        user=dict(login="dependabot[bot]"),
        head=dict(sha=SHA, ref=BRANCH, repo=dict(full_name=REPO)),
    )


@pytest.mark.parametrize("event", ["push", "schedule", "pull_request"])
def test_stale_pr_uses_expected_head(monkeypatch, pr, event):
    api = Mock(side_effect=[json.dumps([pr]), '{"behind_by":1,"ahead_by":1}', "{}"])
    monkeypatch.setattr(refresh, "api", api)
    run = (
        RUN
        if event == "pull_request"
        else dict(RUN, event=event, head_branch="main", conclusion="success")
    )
    refresh.recover(run, REPO)
    api.assert_called_with(
        "pulls/19/update-branch", "-X", "PUT", "-f", "expected_head_sha=" + SHA
    )


def test_wrong_author_fork_draft_or_stale_run_are_ignored(monkeypatch, pr):
    for change in [
        {"user": {"login": "other"}},
        {"draft": True},
        {"head": dict(pr["head"], repo={"full_name": "fork/repo"})},
        {"head": dict(pr["head"], sha="d" * 40)},
    ]:
        api = Mock(return_value=json.dumps([{**pr, **change}]))
        monkeypatch.setattr(refresh, "api", api)
        refresh.recover(RUN, REPO)
        assert api.call_count == 1
    api.reset_mock()
    refresh.recover(dict(RUN, run_attempt=2), REPO)
    refresh.recover(dict(RUN, path="other.yml"), REPO)
    api.assert_not_called()


@pytest.mark.parametrize(
    "log,retry",
    [
        ("ReadTimeoutError", True),
        ("ECONNRESET DO NOT MATCH THE HASHES", False),
        ("ResolutionImpossible", False),
        ("Tests failed", False),
    ],
)
def test_transport_retry(monkeypatch, pr, log, retry):
    jobs = {
        "jobs": [
            dict(
                id=4,
                name="test",
                conclusion="failure",
                steps=[dict(name="Install dependencies", conclusion="failure")],
            )
        ]
    }
    api = Mock(
        side_effect=[
            json.dumps([pr]),
            '{"behind_by":0,"ahead_by":1}',
            json.dumps(jobs),
            log,
            json.dumps(pr),
            json.dumps(RUN),
            "",
        ]
    )
    monkeypatch.setattr(refresh, "api", api)
    refresh.recover(RUN, REPO)
    assert (
        api.call_args.args == ("actions/runs/7/rerun-failed-jobs", "-X", "POST")
    ) is retry


def test_repair_uses_stable_fixes_and_never_downgrades():
    dep = dict(
        name="Setuptools",
        version="83.0.0",
        vulns=[
            dict(id="a", fix_versions=["84.0.0", "85.0.0"]),
            dict(id="b", fix_versions=["84.1.0"]),
        ],
    )
    report = {"dependencies": [dep]}
    fixes = repair.fixes(report)
    assert fixes == {"setuptools": Version("84.1.0")}
    assert (
        repair.update_pins('requires = ["setuptools==83.0.0"]', fixes)
        == 'requires = ["setuptools==84.1.0"]'
    )
    assert repair.update_pins("setuptools==85.0.0", fixes) == "setuptools==85.0.0"
    dep["vulns"].append(dict(id="no-fix", fix_versions=["87rc1"]))
    with pytest.raises(ValueError, match="no stable fix"):
        repair.fixes(report)
