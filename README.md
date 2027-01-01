# agentic-evalkit

`agentic-evalkit` is a Python library and command-line tool that evaluates AI agents against a set of questions or tasks, scores each answer, and saves the evidence behind every score so that you can check how a result was reached.

An "agent" here is any AI system that takes an input and produces an output, whether that is a Python function, a program you run from the shell, or a web service. The system you are testing is called the **system under test**.

## Who it is for and when to use it

Use it if you build or compare AI agents and need results you can defend, for example when:

- You changed a prompt or a model and want to know if your agent got better, with a confidence interval instead of a single number.
- You want an AI "judge" (a model that grades another model's answer), but only want to trust it once it has been checked against human-labeled answers.
- You want a run report that records exactly which dataset version, code, and settings produced each score, so someone else can check it.

It is an evaluation tool, not an agent framework, so it never runs your agent's reasoning loop. It calls your system, records what came back, and grades it.

**When another tool fits better:** promptfoo, Inspect, DeepEval, Braintrust, LangSmith, MLflow, and Langfuse cover the broader workflow side of evaluation, which means running many prompts, CI wiring, dashboards, and tracking experiments over time. This project focuses on the narrower question of whether you can trust the result. [docs/prior-art.md](docs/prior-art.md) records what was compared, when, what was not tested, and when each of those tools is the better choice.

## What it does

- **Runs evaluations.** It loads a dataset, sends each item to your system, grades the answer, and writes a JSON report, following a YAML file called a **manifest** that describes the run.
- **Finds datasets.** It searches and previews Hugging Face datasets or reads local JSON, JSONL, YAML, or CSV files, and it caches the pages it downloads so that later runs can work offline.
- **Calls your system in several ways.** Each connector is called a **target**, and you pick the one that matches how your system runs:
  - `CallableTarget` calls a Python function.
  - `SubprocessTarget` runs a separate program that reads one JSON line and writes one JSON line.
  - `HttpTarget` calls a web service that accepts a JSON POST request.
  - `OpenAiTarget` and `AnthropicTarget` call a model API directly, including OpenAI-compatible servers.
  - `McpTarget` calls a tool behind an MCP server, which it starts as a local process. MCP (Model Context Protocol) is a standard way for AI tools to talk to each other.
  - `ClaudeAgentTarget` grades Claude itself through a Claude subscription sign-in instead of an API key.
- **Grades objective checks first.** Exact-match, schema, and test-based checks run before any AI judge, and a judge score can never override a hard requirement such as "the tests must pass".
- **Limits what an AI judge can decide.** A judge can only block a result (act as a **hard gate**) after a calibration step shows that it agrees with human labels well enough. The floors include a true negative rate of at least 0.95, a true positive rate of at least 0.85, and evidence no older than 90 days, and a judge that misses any of them gives an advisory score at most.
- **Compares two runs safely.** `compare` refuses to compare runs that used a different dataset version, adapter, grader, target, sampling configuration, or attempt count, and it also refuses runs from a different environment or code version unless you pass `--allow-cross-environment`. When the runs match, it reports the difference in pass rate with a 95% confidence interval from a seeded bootstrap, a resampling method that always gives the same answer for the same seed. To compare two different targets, such as two prompts served at two URLs, use a saved experiment instead.
- **Keeps failures honest.** A crash, timeout, or cancellation is recorded as an operational error and never as "the agent got it wrong".
- **Removes common secrets from reports.** Before writing any report, the CLI passes it through one redaction step that replaces Hugging Face tokens (`hf_`), `sk-` API keys, and bearer or `Authorization` values. It does not recognize other secret formats.
- **Writes reports** as canonical JSON, plus JSONL, Markdown, or a single self-contained HTML file.
- **Flags data contamination risk.** "Contamination" means that a model may have seen the test questions during training, and the built-in public benchmark presets are labeled `SUSPECT` for this reason. In grounded-citation tasks, planted marker strings (called **canaries**) are caught if an answer echoes them back.
- **Audits coding runs for shortcuts.** `integrity` reads a finished run and flags the passes where the agent looked up the known fix, edited the tests, or exploited the grader.
- **Runs saved experiments.** `experiments` runs several versions of a system from one YAML file, saves progress so that you can resume an interrupted run, and compares two finished versions.

## Requirements

- Python 3.11 or newer. CI runs the tests on Python 3.11 (Ubuntu) and 3.14 (Windows).
- Network access to Hugging Face for the quick start below. Local-file datasets do not need it.
- No Docker, `datasets`, or `pyarrow` for the base install.

**About Hugging Face:** `huggingface-hub` is a required dependency, not an optional one, because the library uses it to search Hugging Face datasets and to look up exact dataset versions. It reads the rows through Hugging Face's Dataset Viewer service (`datasets-server.huggingface.co`). That means `doctor` (unless you pass `--offline`), the `datasets` commands other than `datasets curated`, and any run that uses a Hugging Face dataset will contact Hugging Face, while runs that use only local files, or `--offline` with a filled cache, do not. Set `HF_TOKEN` only if you need private or gated datasets.

## Quick start

Install the published release and run a five-question smoke test, so you can see the whole pipeline work before you connect your own system:

```bash
pip install agentic-evalkit
agentic-evalkit doctor
agentic-evalkit init --preset gsm8k --output eval.yaml
agentic-evalkit run eval.yaml --limit 5 --yes
```

What each step does:

1. `doctor` checks your Python version, file write access, Hugging Face access, and the optional `swebench` extra. Expect a warning that `swebench` is not installed.
2. `init` writes `eval.yaml`, a manifest for GSM8K (a public set of grade-school math word problems) that points at a built-in demo target called `zero_target`.
3. `run` downloads five questions, sends them to the demo target, grades the answers, and writes a JSON report under `agentic-evalkit-runs/`. `--yes` skips the confirmation prompt, and it is required when the command does not run in an interactive terminal, such as in CI.

Expect `passed=0 failed=5`, which is correct because the demo target always answers `"0"` and so always fails. Treat the run as proof that the pipeline works, not as a score.

If your network blocks Hugging Face (for example, behind a strict proxy), `doctor` shows `huggingface_health` as `error` and exits with code `3`, and `run` then stops with exit code `4` and the error `dataset_provider_unavailable`. `doctor --offline` skips that check, but to try the pipeline without Hugging Face you need to point the manifest at a local file instead (see the [providers guide](docs/guides/providers.md)).

Once `run` has written the JSON report, turn it into an HTML page:

```bash
agentic-evalkit report agentic-evalkit-runs/<run_id>.json --format html
```

The [quickstart guide](docs/guides/quickstart.md) walks through each step and shows the expected output. To see real reports before you install anything, look at the [example report](scripts/reports/2026-07-26-agent-workflow-eval/README.md) from a 48-case run.

### Install from source

Install from source to try changes on `main` that are not released yet, which are listed in the "Unreleased" section of [CHANGELOG.md](CHANGELOG.md).

```bash
git clone https://github.com/tafreeman/agentic-evalkit.git
cd agentic-evalkit
uv sync --all-groups
uv run agentic-evalkit --help
```

These commands use [uv](https://docs.astral.sh/uv/), a Python package manager, and [CONTRIBUTING.md](CONTRIBUTING.md) covers the full development setup.

## Usage

### Command-line tool

| Command | What it does |
| --- | --- |
| `doctor` | Checks Python, file write access, Hugging Face access, and the optional `swebench` extra. Exits `3` if any check fails. |
| `datasets curated` | Lists the built-in presets (`gsm8k`, `swe-bench-verified`). Works offline. |
| `datasets search` / `inspect` / `preview` / `pull` | Searches Hugging Face, shows a dataset's details, shows a few rows, or caches a page of rows for offline use. |
| `init --preset <name>` / `--template <name>` | Writes a starter manifest from a built-in preset or local starter template (`local-qa`), with optional `--target-kind` flags. |
| `validate <manifest>` | Checks a manifest without running anything. |
| `run <manifest>` | Runs the evaluation and writes a JSON report. Add `--checkpoint-dir` to save finished attempts, so `--resume` can continue an interrupted run. |
| `report <run.json>` | Rebuilds the report as JSONL, Markdown, or HTML. |
| `compare <a.json> <b.json>` | Compares two matching runs with a confidence interval. |
| `calibrate <labeled-set>` | Measures a judge against human-labeled answers and writes a calibration file. |
| `integrity <run-dir>` | Audits a finished coding run for known-fix lookups, edited tests, and grader exploits. |
| `experiments ...` | Validates, runs, resumes, and compares saved multi-arm experiments. |

Run `agentic-evalkit <command> --help` for every option, or read the [CLI reference](docs/guides/cli-reference.md) for options, offline mode, and exit codes.

**Exit codes:** `0` success, `2` invalid input or runs that cannot be compared, `3` missing capability or a judge that has not earned gating rights, `4` dataset or provider error, `5` the run finished but some samples errored or timed out, `130` cancelled.

### Testing your own system from the CLI

You can scaffold a local dataset and starter target directly with `agentic-evalkit init --template local-qa`, or combine `--preset` or `--template` with `--target-kind` (`callable`, `subprocess`, `http`) and target flags (`--target-callable`, `--target-cmd`, `--target-url`, `--credential-hook`). You can also edit the `target` section of any manifest by hand. The CLI can build three kinds of target, and the section for a web service looks like this:

```yaml
target:
  kind: http
  url: https://my-agent.example.com/evaluate
  credential_hook: MY_AGENT_API_TOKEN   # name of an env var; the token itself never goes in the file
```

The other two kinds are `callable` (a Python `module.path:function` import string) and `subprocess` (an `argv` list). `McpTarget` and `ClaudeAgentTarget` are only available from Python, and the [targets guide](docs/guides/targets.md) covers all five.

The manifest's `adapter` and `grader` must be names the CLI knows:

- Adapters (they turn dataset rows into test items): `gsm8k@1`, `swebench-verified@1`, `grounded-citation-tasks@1`, and `field-map@1`, which maps fields from any JSON row.
- Graders: `normalized-exact@1`, `normalized-exact-ci@1`, `contains@1`, `icontains@1`, `regex@1`, `is-json@1`, `assertions@1`, `judge-reference@1`, `composite-reference@1`, `grounded-citation@1`, `swebench-harness@1`.

For example, the manifest below tests a program against your own questions, where each row in `questions.jsonl` looks like `{"id": "q1", "question": "What is 6 x 7?", "answer": "42"}`:

```yaml
run_name: my-agent
dataset:
  provider: local
  dataset_id: questions.jsonl
adapter: field-map@1
grader: normalized-exact@1
field_map:
  sample_id: [id]
  input:
    question: [question]
  reference: [answer]
target:
  kind: subprocess
  argv: ["python", "my_agent.py"]
```

`normalized-exact@1` reads the `answer` key of your system's output and compares it with the reference, so `my_agent.py` has to put its answer under that key.

To use your own adapter and grader, name a local Python factory file under `components:` (see the [experiments guide](docs/guides/experiments.md#native-manifest-arms)) or use the Python API.

### Python API

To call your system from Python, wrap it as a target and describe the run with a manifest:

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

This snippet is shortened, because a real run also passes a dataset catalog, adapters, targets, graders, and an artifact store to `EvalRunner(...)` and then calls `.run(manifest)`. The [HTTP agent example](docs/guides/http-agent-example.md) is a complete, runnable script.

The top-level package exports `CallableTarget`, `DatasetRef`, `EvalRunManifest`, `EvalRunner`, and `ExecutionTarget`, and everything else lives in subpackages such as `agentic_evalkit.targets`, `agentic_evalkit.graders`, `agentic_evalkit.reporters`, `agentic_evalkit.redaction`, `agentic_evalkit.datasets`, and `agentic_evalkit.stats`.

## Optional extras

The base install has no Docker and no model-provider SDK, so add an extra only when you need what it brings ([ADR-0009](docs/adr/0009-optional-dependencies-and-plugins.md)):

| Extra | Install | What it adds |
| --- | --- | --- |
| `swebench` | `pip install "agentic-evalkit[swebench]"` | Real resolved/unresolved grading for SWE-bench Verified (a benchmark built from real GitHub issues) using Docker. Also needs a running Docker daemon. Without it, SWE-bench grading reports `unavailable`. See the [SWE-bench guide](docs/guides/swebench.md). |
| `claude` | `pip install "agentic-evalkit[claude]"` | `ClaudeAgentTarget`. Also needs the Claude Code CLI on your `PATH`. See [ADR-0025](docs/adr/0025-claude-subscription-execution-target.md). |
| `mlflow` | `pip install "agentic-evalkit[mlflow]"` | Exports runs to MLflow and limits an MLflow judge's authority by its calibration. |
| `langfuse` | `pip install "agentic-evalkit[langfuse]"` | The same for Langfuse. |

The [MLflow and Langfuse guide](docs/guides/mlflow-langfuse-bridge.md) covers the last two.

## How it fits with other tools

- **Your agent** is reached only through a target (function, process, HTTP, MCP, or the Claude Agent SDK). The package has no dependency on your agent's code or any other host project, and it imports your code only when a `callable` target names a function to load ([ADR-0001](docs/adr/0001-standalone-boundary.md), [ADR-0006](docs/adr/0006-execution-target-boundary.md)).
- **Hugging Face** provides dataset search, version pinning, and row access, as described under [Requirements](#requirements).
- **MLflow and Langfuse** have optional extras that export your runs and gate each platform's judges by their calibration.
- **SWE-bench and Docker** provide optional authoritative grading through the `swebench` extra.
- **HELM** is Stanford's language model evaluation framework, and saved experiments can run a pinned HELM environment as a separate process. See the [experiments guide](docs/guides/experiments.md).

## Limitations and known gaps

- `init` scaffolds the built-in presets (`gsm8k`, `swe-bench-verified`) and local starter templates (`local-qa`) with `callable`, `subprocess`, or `http` targets, but does not infer columns from existing datasets interactively. Manifests accept only the adapter and grader names listed above, or a pair from your own `components:` file.
- `McpTarget` and `ClaudeAgentTarget` cannot be set in a manifest, so use them from Python.
- Local datasets must live under the current working directory when you use the CLI, and paths outside it are refused.
- `compare` pairs only the samples that both runs share. It refuses runs with different settings or with no samples in common, but if one run has 5 samples and the other has 10, it compares the 5 they share and prints a warning. With `--format json` there is no warning line, so check `left_only_count` and `right_only_count`.
- The built-in reference judge is a stand-in. `judge-reference@1` and `composite-reference@1` use a deterministic judge that never calls a model, so you can test the judge pipeline, but it is never calibrated and never gates a result.
- `ClaudeAgentTarget` runs cannot be pinned to a seed or temperature, so repeat runs vary and you should use several attempts.
- Public benchmarks may be contaminated, so a high GSM8K or SWE-bench score is not proof of ability unless you also check for training-data overlap.
- The project is in alpha, so interfaces may still change.

## Project status

- Development status: Alpha. The released version is the one [PyPI](https://pypi.org/project/agentic-evalkit/) shows, and `main` can be ahead of it.
- These features need version 0.5.0 or newer (see [CHANGELOG.md](CHANGELOG.md)): the `integrity` and `experiments` commands, `run --checkpoint-dir` / `--resume` / `--retry-interrupted`, the `field-map@1` adapter, local component factories, and conformal threshold calibration (`agentic_evalkit.graders.conformal`). If you have an older version, run `pip install --upgrade agentic-evalkit`.
- Tests, linting, strict type checks, and a docs build run in CI on every pull request, and CI requires at least 90% branch coverage. The repository's GitHub Actions page has the current results.

## Documentation

- [Quickstart](docs/guides/quickstart.md): install to first report.
- [CLI reference](docs/guides/cli-reference.md): commands, options, offline behavior, and exit codes.
- [Providers](docs/guides/providers.md): local files, Hugging Face sign-in, the cache, and offline mode.
- [Graders](docs/guides/graders.md): objective checks, hard gates, and calibrated judges.
- [Targets](docs/guides/targets.md): the five ways to connect your system.
- [SWE-bench](docs/guides/swebench.md): the coding benchmark preset and its Docker harness.
- [HTTP agent example](docs/guides/http-agent-example.md): a complete example against a web service.
- [MLflow and Langfuse bridge](docs/guides/mlflow-langfuse-bridge.md): judge gating inside those platforms.
- [Experiments](docs/guides/experiments.md): saved multi-arm experiments.
- [Integrity audit](docs/guides/integrity.md): checking coding runs for shortcuts and exploits.
- [Benchmark validity](docs/guides/benchmark-validity.md): deciding what a result can claim.
- [Example report](scripts/reports/2026-07-26-agent-workflow-eval/README.md): a real 48-case run with its JSON, HTML, and Markdown reports.
- [Design specification](docs/specs/2026-07-02-agentic-evalkit-design.md) and [architecture decision records](docs/adr/) (ADRs, short documents that explain each design choice).
- [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md), [CHANGELOG.md](CHANGELOG.md).

## License

MIT. See [LICENSE](LICENSE).
