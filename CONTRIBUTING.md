# Contributing

Thanks for your interest in improving AI Quote Image Pipeline.

## Development setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --require-hashes -r requirements-lock.txt
python -m pip install --no-deps --no-build-isolation -e .
```

## Code quality and checks

Run these checks before opening a PR:

```bash
python -m compileall -q src tests
ruff format --check --exclude upload_photo .
ruff check --exclude upload_photo .
python -m pytest -q tests
(cd upload_photo && python -m pytest -q tests)
python -m quote_image_generator.pipeline --offline --output output/demo
pip-audit -r requirements-lock.txt
```

## Workflow

Application modules live in `src/quote_image_generator/` and their tests in
`tests/`. Tests import the editable-installed package; avoid adding repository
directories to `sys.path`. Keep shared fonts, workflows and fixtures in their
existing repository directories. The `upload_photo/` submodule has its own
layout and tests and is not reorganised as part of this project.

1. Keep PRs scoped and document the issue and resolution clearly.
2. Update docs when user-facing behavior changes.
3. Prefer small, targeted commits.
4. Do not modify `upload_photo` unless your change explicitly affects it.

## Tests in `upload_photo`

If your change touches `upload_photo`, run the relevant module checks in that
submodule before requesting review. Dependency automation for that code belongs
in its separate `Post_To_Instagram` repository because this project tracks it as
a Git submodule.

## Automatic dependency recovery

CI runs daily at 06:37 UTC and on pushes to main and pull requests.
After a successful main run, the default-branch workflow refreshes stale, open,
non-draft Dependabot PRs from this repository. It also checks for a stale head
after a failed Dependabot run. GitHub checks the expected head before updating
the branch. A conflict needs manual resolution. If GitHub shows an
**Approve workflows to run** banner, review the branch update and approve CI.
The existing auto-merge job still requires successful CI on the current commit.

For an up-to-date Dependabot PR, the workflow retries failed jobs once if checkout,
Python setup or installation logs indicate a network fault. This job only runs
default-branch code. It never executes PR files or log content.

When installation or an audit fails on main or an eligible Dependabot PR,
a separate read-only job uses pip-audit and pip-tools to regenerate the hash lock.
It updates affected exact pins, including the setuptools build requirement, using
published stable fixes. The candidate must pass a clean installation, package
consistency checks, both test suites, the offline demo and both audits.
An advisory without a stable fix or an incompatible resolution requires review.
The job never adds vulnerability exceptions.

Download the seven-day `dependency-repair-<sha>` artifact from the failed CI run.
Review `repair.patch` on the tested revision and run `git apply --check repair.patch`
before applying it to a separate branch. Submit that branch for normal review.
The original failing run stays red. The repair job cannot push or merge.
