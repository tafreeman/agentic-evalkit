# Contributing to agentic-evalkit

This page covers local setup, the checks that every change must pass, and how
to open a pull request, so you can catch a failing check before you push.

## Set up

`agentic-evalkit` uses [`uv`](https://docs.astral.sh/uv/) and needs Python 3.11
or newer.

```bash
uv sync --all-groups          # runtime and dev dependencies
uv run agentic-evalkit --help # run the CLI from your checkout
```

## Checks to run before a pull request

Every change has to pass these commands, which you run from the repository
root:

```bash
uv sync --all-groups
uv run pytest -m "not live" --cov --cov-report=term-missing
uv run ruff check .
uv run ruff format --check .
uv run mypy
```

- Tests marked `live` call real external services, so they are kept in
  `tests/live/` and are excluded from the default and CI runs.
  `tests/contract/test_live_test_boundary.py` enforces that boundary.
- Tests marked `integration` exercise the boundaries between components
  (providers, targets, the pipeline) without making network calls. The default
  CLI integration tests inject canned providers, and they fail immediately if
  they build the real provider catalog.
- Coverage must stay at or above 90% (`tool.coverage.report.fail_under` in
  `pyproject.toml`), so new code needs unit, integration, or contract tests.

## Code style

- Ruff enforces formatting and linting, and strict mypy enforces types.
- Public models are immutable Pydantic v2 models (`frozen=True`,
  `extra="forbid"`), for the reasons recorded in
  [ADR-0002](docs/adr/0002-immutable-versioned-contracts.md).

## Dependency boundary

This package must never import ARP, `agentic-tools`, or ExecutionKit modules
([ADR-0001](docs/adr/0001-standalone-boundary.md)), so any integration with
those systems goes through the public `ExecutionTarget` protocol. Two contract
tests enforce this dependency boundary:

- `tests/contract/test_dependency_boundary.py` scans `src/agentic_evalkit`
  with a static AST check.
- `tests/contract/test_public_docs.py` scans the README, `docs/index.md`,
  the guides, `examples/`, and CLI `--help` output for internal codenames
  (`agentic_v2`, `agentic-v2-eval`, `tools.agents`, `executionkit`).

## Documentation

The documentation lives under `docs/` and is built with [MkDocs
Material](https://squidfunk.github.io/mkdocs-material/) in strict mode, so a
build with warnings fails.

```bash
uv run mkdocs build --strict
uv run mkdocs serve   # live-reloading preview
```

The `exclude_docs` setting in `mkdocs.yml` leaves most plans, specifications,
and `docs/release/` out of the published site, but the design, the
initial-release plan, the ADRs, and the guides are all published.

## Release gates

On top of the pull request checks, a release needs these commands to pass:

```bash
uv run pytest tests/contract/test_dependency_boundary.py tests/contract/test_adrs.py tests/contract/test_public_docs.py -v
uv run mkdocs build --strict
uv run pytest tests/integration/test_clean_wheel.py -v   # slow: builds a wheel and a venv
uv run pytest tests/live -m live -v                      # needs network access
```

The clean-wheel test installs only the built wheel into a temporary environment
outside the repository, and then checks that the CLI and the package imports
work when no host repository is present on `sys.path`.

- You can also run the offline gates on demand, either through the manually
  triggered `.github/workflows/release-gates.yml` workflow or locally with
  `.claude/skills/release-gate/scripts/run-gates.sh --release`.
- The live Hugging Face gate runs weekly and on demand through
  `.github/workflows/live-provider.yml`. A transient outage there is a known
  issue to document, not something to retry into a false pass.

## Commits and pull requests

1. Branch from `main` with a `feature/`, `fix/`, `chore/`, or `docs/` prefix.
2. Make focused, test-first commits, and run the checks above.
3. Open a pull request that describes the change and the tests that cover it.
4. Add a line that starts with `Weakened check:` and states the reason when the
   change lowers a floor, skips a test, adds an exemption such as `# noqa`, or
   edits a workflow or other check configuration. CI identifies these pull
   requests and applies the `weakens-check` label.

If you are an AI coding agent, read [AGENTS.md](AGENTS.md). The ADRs
(architecture decision records) under `docs/adr/` govern design decisions.

## Reporting security issues

Do not open a public issue for a vulnerability. See [SECURITY.md](SECURITY.md).
