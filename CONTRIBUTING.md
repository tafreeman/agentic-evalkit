# Contributing to agentic-evalkit

This page covers local setup, the checks every change must pass, and how to
open a pull request.

## Set up

`agentic-evalkit` uses [`uv`](https://docs.astral.sh/uv/) and needs Python 3.11
or newer.

```bash
uv sync --all-groups          # runtime, dev, and extras
uv run agentic-evalkit --help # run the CLI from your checkout
```

## Checks to run before a pull request

Run these from the repository root:

```bash
uv sync --all-groups
uv run pytest -m "not live" --cov --cov-report=term-missing
uv run ruff check .
uv run ruff format --check .
uv run mypy
```

- Tests marked `live` call real external services. They live in `tests/live/`
  and are excluded from default and CI runs.
- Tests marked `integration` exercise component boundaries (providers,
  targets, the pipeline) without network calls. Default CLI integration tests
  inject canned providers and fail at once if they build the real provider
  catalog.
- `tests/contract/test_live_test_boundary.py` enforces the `live` boundary.
- Coverage must stay at or above 80% (`tool.coverage.report.fail_under` in
  `pyproject.toml`). New code needs unit, integration, or contract tests.

## Code style

- Ruff enforces formatting and linting. Strict mypy enforces types.
- Public models are immutable Pydantic v2 models (`frozen=True`,
  `extra="forbid"`). See [ADR-0002](docs/adr/0002-immutable-versioned-contracts.md).

## Dependency boundary

This package must never import ARP, `agentic-tools`, or ExecutionKit modules
([ADR-0001](docs/adr/0001-standalone-boundary.md)). Integrations with those
systems go through the public `ExecutionTarget` protocol.

Two contract tests enforce this:

- `tests/contract/test_dependency_boundary.py` scans `src/agentic_evalkit`
  with a static AST check.
- `tests/contract/test_public_docs.py` scans the README, `docs/index.md`,
  the guides, `examples/`, and CLI `--help` output for internal codenames
  (`agentic_v2`, `agentic-v2-eval`, `tools.agents`, `executionkit`).

## Documentation

Docs live under `docs/` and build with
[MkDocs Material](https://squidfunk.github.io/mkdocs-material/) in strict
mode. A build with warnings fails.

```bash
uv run mkdocs build --strict
uv run mkdocs serve   # live-reloading preview
```

`mkdocs.yml` leaves most plans, specs, and `docs/release/` out of the
published site (`exclude_docs`). The design, the initial-release plan, the
ADRs, and the guides are published.

## Release gates

A release also needs these to pass:

```bash
uv run pytest tests/contract/test_dependency_boundary.py tests/contract/test_adrs.py tests/contract/test_public_docs.py -v
uv run mkdocs build --strict
uv run pytest tests/integration/test_clean_wheel.py -v   # slow: builds a wheel and a venv
uv run pytest tests/live -m live -v                      # needs network access
```

The clean-wheel test installs only the built wheel into a temporary
environment outside the repository and checks that the CLI and imports work
with no host repository on `sys.path`.

- The offline gates also run on demand through the manually triggered
  `.github/workflows/release-gates.yml`, or locally with
  `.claude/skills/release-gate/scripts/run-gates.sh`.
- The live Hugging Face gate runs weekly and on demand through
  `.github/workflows/live-provider.yml`. A transient outage there is a known
  issue to document, not something to retry into a false pass.

## Commits and pull requests

1. Branch from `main` with a `feature/`, `fix/`, `chore/`, or `docs/` prefix.
2. Make focused, test-first commits.
3. Run the checks above.
4. Open a pull request that describes the change and the tests that cover it.

AI coding agents should read [AGENTS.md](AGENTS.md). The ADRs under
`docs/adr/` govern design decisions.

## Reporting security issues

Do not open a public issue for a vulnerability. See [SECURITY.md](SECURITY.md).
