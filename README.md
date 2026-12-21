# agentic-evalkit

`agentic-evalkit` is a Python library and command-line tool that tests AI agents against a set of questions or tasks, scores each answer, and saves the evidence behind every score.

An "agent" here is any AI system that takes an input and produces an output: a Python function, a program you run from the shell, or a web service. The system you are testing is called the **system under test**.

## Who it is for and when to use it

Use it if you build or compare AI agents and need results you can defend. For example:

- You changed a prompt or a model and want to know if your agent got better, with a confidence interval instead of a single number.
- You want an AI "judge" (a model that grades another model's answer), but you only want to trust it once it has been checked against human-labeled answers.
- You want a run report that records exactly which dataset version, code, and settings produced each score, so someone else can check it.

It is an evaluation tool, not an agent framework. It never runs your agent's reasoning loop. It calls your system, records what came back, and grades it.

**When another tool fits better:** promptfoo, Inspect, DeepEval, Braintrust, LangSmith, MLflow, and Langfuse cover the broader workflow side of evaluation: running many prompts, CI wiring, dashboards, and tracking experiments over time. This project focuses on a narrower question: can you trust the result? See [docs/prior-art.md](docs/prior-art.md) for what was compared, when, what was not tested, and when each of those tools is the better choice.

## What it does

- **Runs evaluations.** Loads a dataset, sends each item to your system, grades the answer, and writes a JSON report. A run is described in a YAML file called a **manifest**.
- **Finds datasets.** Searches and previews Hugging Face datasets, or reads local JSON, JSONL, YAML, or CSV files. Downloaded pages are cached so later runs can work offline.
- **Calls your system in several ways.** These connectors are called **targets**:
  - `CallableTarget`: a Python function.
  - `SubprocessTarget`: a separate program that reads one JSON line and writes one JSON line.
  - `HttpTarget`: a web service that accepts a JSON POST request.
  - `McpTarget`: a tool behind an MCP server. MCP (Model Context Protocol) is a standard way for AI tools to talk to each other. This target starts the server as a local process.
  - `ClaudeAgentTarget`: grades Claude itself through a Claude subscription sign-in instead of an API key.
- **Grades objective checks first.** Exact-match, schema, and test-based checks run before any AI judge. A judge score can never override a hard requirement such as "the tests must pass".
- **Limits what an AI judge can decide.** A judge can only block a result (act as a **hard gate**) after a calibration step shows it agrees with human labels well enough. The floors are a true negative rate of at least 0.95, a true positive rate of at least 0.85, and evidence no older than 90 days. Otherwise its score is advisory only.
- **Compares two runs safely.** `compare` refuses to compare runs that used a different dataset version, adapter, grader, target, sampling settings, or attempt count. It also refuses runs from a different machine setup or code version unless you pass `--allow-cross-environment`. When the runs match, it reports the difference in pass rate with a 95% confidence interval from a seeded bootstrap (a resampling method; the same seed always gives the same answer).
- **Keeps failures honest.** A crash, timeout, or cancellation is recorded as an operational error, never as "the agent got it wrong".
- **Removes secrets from reports.** Every report format passes through one redaction step before it is written, so API keys and tokens are stripped out.
- **Writes reports** as canonical JSON, plus JSONL, Markdown, or a single self-contained HTML file.
- **Flags data contamination risk.** "Contamination" means a model may have seen the test questions during training. The built-in public benchmark presets are labeled `SUSPECT` for this reason. In grounded-citation tasks, planted marker strings (called **canaries**) are caught if an answer echoes them back.

Some features are on the `main` branch but not yet in the PyPI release. They are listed under [Project status](#project-status).

## Requirements

- Python 3.11 or newer. CI tests Python 3.11 to 3.14 on Ubuntu and Windows.
- Network access to Hugging Face for the quick start below. Local-file datasets do not need it.
- No Docker, `datasets`, or `pyarrow` for the base install.

**About Hugging Face:** `huggingface-hub` is a required dependency, not an optional one. The library uses it to search Hugging Face datasets and to look up exact dataset versions. It also calls Hugging Face's Dataset Viewer service (`datasets-server.huggingface.co`) to read rows. So `doctor` (unless you pass `--offline`), the `datasets` commands, and any run that uses a Hugging Face dataset will contact Hugging Face. Runs that use only local files, or `--offline` with a filled cache, do not. Set `HF_TOKEN` only if you need private or gated datasets.

## Quick start

Install the published release and run a five-question smoke test:

```bash
pip install agentic-evalkit
agentic-evalkit doctor
agentic-evalkit init --preset gsm8k --output eval.yaml
agentic-evalkit run eval.yaml --limit 5 --yes
```

What each step does:

1. `doctor` checks your Python version, cache folder, Hugging Face access, and the optional `swebench` extra. A warning that `swebench` is not installed is expected.
2. `init` writes `eval.yaml`, a manifest for GSM8K (a public set of grade-school math word problems). It points at a built-in demo target called `zero_target`.
3. `run` downloads five questions, sends them to the demo target, grades the answers, and writes a JSON report under `agentic-evalkit-runs/`. `--yes` skips the confirmation prompt. It is required when the command does not run in an interactive terminal, such as in CI.

Expect `passed=0 failed=5`. That is correct. The demo target always answers `"0"`, so it always fails. The point is to prove the whole pipeline works before you connect your own system.

If your network blocks Hugging Face (for example, behind a strict proxy), `doctor` shows `huggingface_health` as `error` and exits with code `3`. `run` then stops with exit code `4` and the error `dataset_provider_unavailable`. `doctor --offline` skips that check. To try the pipeline without Hugging Face, point the manifest at a local file instead (see the [providers guide](docs/guides/providers.md)).

Turn the JSON report into an HTML page:

```bash
agentic-evalkit report agentic-evalkit-runs/<run_id>.json --format html
```

The [quickstart guide](docs/guides/quickstart.md) walks through each step and shows the expected output. To see real reports before installing anything, look at the [example report](scripts/reports/2026-07-26-agent-workflow-eval/README.md) from a 48-case run.

### Install from source (for unreleased features)

```bash
git clone https://github.com/tafreeman/agentic-evalkit.git
cd agentic-evalkit
uv sync --all-groups
uv run agentic-evalkit --help
```

This uses [uv](https://docs.astral.sh/uv/), a Python package manager. See [CONTRIBUTING.md](CONTRIBUTING.md) for the full development setup.

## Usage

### Command-line tool

| Command | What it does |
| --- | --- |
| `doctor` | Checks Python, the cache folder, Hugging Face access, and the optional `swebench` extra. Exits `3` if any check fails. |
| `datasets curated` | Lists the built-in presets (`gsm8k`, `swe-bench-verified`). Works offline. |
| `datasets search` / `inspect` / `preview` / `pull` | Searches Hugging Face, shows a dataset's details, shows a few rows, or caches a page of rows for offline use. |
| `init --preset <name>` | Writes a starter manifest from a built-in preset. |
| `validate <manifest>` | Checks a manifest without running anything. |
| `run <manifest>` | Runs the evaluation and writes a JSON report. |
| `report <run.json>` | Rebuilds the report as JSONL, Markdown, or HTML. |
| `compare <a.json> <b.json>` | Compares two matching runs with a confidence interval. |
| `calibrate <labeled-set>` | Measures a judge against human-labeled answers and writes a calibration file. |
| `integrity <run-dir>` | Audits a finished coding run for known-fix lookups, edited tests, and grader exploits. Source install only. |
| `experiments ...` | Validates, runs, resumes, and compares saved multi-arm experiments. Source install only. |

Run `agentic-evalkit <command> --help` for every option. The [CLI reference](docs/guides/cli-reference.md) covers options, offline mode, and exit codes.

**Exit codes:** `0` success, `2` invalid input or runs that cannot be compared, `3` missing capability or a judge that has not earned gating rights, `4` dataset or provider error, `5` the run finished but some samples errored or timed out, `130` cancelled.

### Testing your own system from the CLI

`init` only knows the two built-in presets. To test your own system, edit the `target` section of the manifest. The CLI can build three target kinds. For example, a web service:

```yaml
target:
  kind: http
  url: https://my-agent.example.com/evaluate
  credential_hook: MY_AGENT_API_TOKEN   # name of an env var; the token itself never goes in the file
```

The other two kinds are `callable` (a Python `module.path:function` import string) and `subprocess` (an `argv` list). `McpTarget` and `ClaudeAgentTarget` are only available from Python. See the [targets guide](docs/guides/targets.md).

The manifest's `adapter` and `grader` must be names the CLI knows:

- Adapters (they turn dataset rows into test items): `gsm8k@1`, `swebench-verified@1`, `grounded-citation-tasks@1`. On `main` you can also use `field-map@1`, which maps fields from any JSON row, or a local Python factory file under `components:` (see the [experiments guide](docs/guides/experiments.md)).
- Graders: `normalized-exact@1`, `judge-reference@1`, `composite-reference@1`, `grounded-citation@1`, `swebench-harness@1`.

For anything else, such as your own grader, use the Python API.

### Python API

Wrap your system as a target and describe the run with a manifest:

```python
from agentic_evalkit import CallableTarget, DatasetRef, EvalRunManifest, EvalRunner

def my_system(sample_input: dict) -> dict:
    return {"answer": solve(sample_input["question"])}

target = CallableTarget(my_system, name="my-system")
manifest = EvalRunManifest(
    run_name="quickstart", adapter="gsm8k@1", grader="normalized-exact@1",
    target_name="my-system", dataset_ref=DatasetRef(provider="huggingface", dataset_id="openai/gsm8k"),
)
```

This snippet is shortened. A real run also passes a dataset catalog, adapters, targets, graders, and an artifact store to `EvalRunner(...)`, then calls `.run(manifest)`. The [HTTP agent example](docs/guides/http-agent-example.md) is a complete, runnable script.

The top-level package exports `CallableTarget`, `DatasetRef`, `EvalRunManifest`, `EvalRunner`, and `ExecutionTarget`. Everything else lives in subpackages such as `agentic_evalkit.targets`, `agentic_evalkit.graders`, `agentic_evalkit.reporters`, `agentic_evalkit.redaction`, `agentic_evalkit.datasets`, and `agentic_evalkit.stats`.

## Optional extras

The base install has no Docker and no model-provider SDK. Add extras only when you need them ([ADR-0009](docs/adr/0009-optional-dependencies-and-plugins.md)):

| Extra | Install | What it adds |
| --- | --- | --- |
| `swebench` | `pip install "agentic-evalkit[swebench]"` | Real resolved/unresolved grading for SWE-bench Verified (a benchmark built from real GitHub issues) using Docker. Also needs a running Docker daemon. Without it, SWE-bench grading reports `unavailable`. See the [SWE-bench guide](docs/guides/swebench.md). |
| `claude` | `pip install "agentic-evalkit[claude]"` | `ClaudeAgentTarget`. Also needs the Claude Code CLI on your `PATH`. See [ADR-0025](docs/adr/0025-claude-subscription-execution-target.md). |
| `mlflow` | `pip install "agentic-evalkit[mlflow]"` | Exports runs to MLflow and limits an MLflow judge's authority by its calibration. |
| `langfuse` | `pip install "agentic-evalkit[langfuse]"` | The same for Langfuse. |

See the [MLflow and Langfuse guide](docs/guides/mlflow-langfuse-bridge.md) for the last two.

## How it fits with other tools

- **Your agent:** reached only through a target (function, process, HTTP, MCP, or the Claude Agent SDK). This package never imports your agent's code or any other host project ([ADR-0001](docs/adr/0001-standalone-boundary.md), [ADR-0006](docs/adr/0006-execution-target-boundary.md)).
- **Hugging Face:** dataset search, version pinning, and row access, as described under [Requirements](#requirements).
- **MLflow and Langfuse:** optional export and judge gating through the extras.
- **SWE-bench and Docker:** optional authoritative grading through the `swebench` extra.
- **HELM:** saved experiments on `main` can run a pinned HELM environment (Stanford's language model evaluation framework) as a separate process. See the [experiments guide](docs/guides/experiments.md).

## Limitations and known gaps

- **The PyPI release lags `main`.** Some documented features may not be in the release on PyPI yet. See [Project status](#project-status).
- **`init` only creates manifests for the two built-in presets.** Testing your own data from the CLI means writing the manifest by hand, and only the adapter and grader names listed above are accepted.
- **`McpTarget` and `ClaudeAgentTarget` cannot be set in a manifest.** Use them from Python.
- **Local datasets must live under the current working directory** when you use the CLI. Paths outside it are refused.
- **`compare` pairs only the samples both runs share.** It refuses runs with different settings, and it refuses runs with no samples in common. But if one run has 5 samples and the other has 10, it compares the 5 they share and does not warn. Check the `paired=` count in the output (or `sample_count` with `--format json`) against what you expected.
- **The built-in reference judge is a stand-in.** `judge-reference@1` and `composite-reference@1` use a deterministic judge that never calls a model, so you can test the judge pipeline. It is never calibrated and never gates a result.
- **`ClaudeAgentTarget` runs cannot be pinned to a seed or temperature**, so repeat runs vary. Use several attempts.
- **Public benchmarks may be contaminated.** A high GSM8K or SWE-bench score is not proof of ability unless you also check for training-data overlap.
- **Status is alpha.** Interfaces may still change.

## Project status

- Development status: Alpha. The released version is the one [PyPI](https://pypi.org/project/agentic-evalkit/) shows. `pyproject.toml` can be ahead of it while a release waits for approval.
- These features arrived in 0.5.0 (see [CHANGELOG.md](CHANGELOG.md)): the `integrity` and `experiments` commands, `run --checkpoint-dir` / `--resume` / `--retry-interrupted`, the `field-map@1` adapter, local component factories, and conformal threshold calibration (`agentic_evalkit.graders.conformal`). If PyPI still shows 0.4.1, install from source to use them.
- Tests, linting, strict type checks, and a docs build run in CI on every pull request. CI requires at least 80% branch coverage. See the repository's GitHub Actions page for current results.

## Documentation

- [Quickstart](docs/guides/quickstart.md): install to first report.
- [CLI reference](docs/guides/cli-reference.md): commands, options, offline behavior, and exit codes.
- [Providers](docs/guides/providers.md): local files, Hugging Face sign-in, the cache, and offline mode.
- [Graders](docs/guides/graders.md): objective checks, hard gates, and calibrated judges.
- [Targets](docs/guides/targets.md): the five ways to connect your system.
- [SWE-bench](docs/guides/swebench.md): the coding benchmark preset and its Docker harness.
- [HTTP agent example](docs/guides/http-agent-example.md): a complete example against a web service.
- [MLflow and Langfuse bridge](docs/guides/mlflow-langfuse-bridge.md): judge gating inside those platforms.
- [Experiments](docs/guides/experiments.md): saved multi-arm experiments (source install).
- [Integrity audit](docs/guides/integrity.md): checking coding runs for shortcuts and exploits (source install).
- [Benchmark validity](docs/guides/benchmark-validity.md): deciding what a result can claim.
- [Example report](scripts/reports/2026-07-26-agent-workflow-eval/README.md): a real 48-case run with its JSON, HTML, and Markdown reports.
- [Design specification](docs/specs/2026-07-02-agentic-evalkit-design.md) and [architecture decision records](docs/adr/) (ADRs, short documents that explain each design choice).
- [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md), [CHANGELOG.md](CHANGELOG.md).

## License

MIT. See [LICENSE](LICENSE).
