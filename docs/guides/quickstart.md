# Quickstart

This walkthrough takes you from an empty virtual environment to a canonical
JSON evaluation report and a self-contained HTML report. You can run the
commands from any empty directory outside this repository.

## 1. Install

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install agentic-evalkit
```

The base install includes Hugging Face dataset discovery, so you do not need
`datasets`, `pyarrow`, or Docker.

The walkthrough does need network access, because `doctor`, `run` on the GSM8K
preset, and every `datasets` command except `curated` contact Hugging Face (the
Hub API through `huggingface-hub`, and the Dataset Viewer at
`datasets-server.huggingface.co`).

## 2. Check your environment

```bash
agentic-evalkit doctor
```

Each check reports `ok`, `warning`, or `error`, and a check that needs
attention comes with a remediation string that tells you what to do. In a fresh
environment you should see:

- `python_version`: ok
- `cache_read_write`: ok
- `huggingface_health`: ok (Dataset Viewer reachable)
- `capability_swebench`: warning, which is expected. To enable authoritative
  SWE-bench grading, install `agentic-evalkit[swebench]` and run a Docker
  daemon ([ADR-0014](../adr/0014-swebench-docker-harness-executor.md)).

`doctor` exits nonzero only if a check reports `error`. If your network blocks
Hugging Face (for example, behind a strict proxy), `huggingface_health` shows
`error` and `doctor` exits with code 3. `run` in step 5 then stops with exit
code 4 and the error `dataset_provider_unavailable`, so step 6 has no report to
read. In that case, use `doctor --offline` to skip the network check and a
local dataset file in place of the preset (see [Providers](providers.md)).

## 3. List the built-in presets (offline)

```bash
agentic-evalkit datasets curated --format json
```

This lists the built-in presets, `gsm8k` and `swe-bench-verified`, from the
package's own preset table without touching the network.

## 4. Generate a manifest from the GSM8K preset

```bash
agentic-evalkit init --preset gsm8k --output eval.yaml
agentic-evalkit validate eval.yaml
```

The manifest pins:

- dataset `huggingface:openai/gsm8k` (config `main`, split `test`);
- adapter `gsm8k@1`, which projects `question`/`answer` rows and normalizes the
  reference answer;
- grader `normalized-exact@1`;
- the packaged `agentic_evalkit.examples.zero_target` demo target, wired in
  because you supplied no callable, subprocess, or HTTP target.

`zero_target` always answers `"0"`, so it always fails GSM8K grading, but it
proves that the pipeline runs end to end before you connect a real system. See
[Targets](targets.md) to point `run` at your own callable, subprocess, or HTTP
target.

## 5. Run the evaluation

```bash
agentic-evalkit run eval.yaml --limit 5 --yes
```

`--limit 5` overrides the manifest's sample count for a fast smoke run, and
`--yes` skips the confirmation prompt. `--yes` is required when `run` is not
attached to an interactive terminal, such as in CI; without it the command
stops with exit code 2. `run` prints a preflight summary, streams progress,
then prints separated outcome counts and the report path:

```text
preflight: dataset=huggingface:openai/gsm8k config=main split=test adapter=gsm8k@1 grader=normalized-exact@1 target=CallableTargetConfig limit=5 attempts=1 concurrency=1
outcomes: total=5 passed=0 failed=5 partial=0 errors=0 timeouts=0 cancelled=0 abstained=0 unavailable=0
report: agentic-evalkit-runs/<run_id>.json
```

`passed=0 failed=5` is expected with the demo target, because the run verifies
the *pipeline* (live dataset resolution, target execution, objective grading,
and report generation from one manifest), not a score.

The canonical JSON report has these top-level keys: `schema_version`, `run_id`,
`provenance`, `manifest`, `resolved_dataset`, `summary`, `samples`,
`started_at`, `finished_at`, `generated_at`, and `aggregates` (summary
statistics such as a confidence interval for the pass rate). `provenance` pins
`dataset_id`, `dataset_revision`, `config`, `split`, `adapter`, `grader`,
`target_name`, `environment_fingerprint`, and `code_fingerprint`, which is
everything needed to reproduce or compare the run.

## 6. Regenerate a self-contained HTML report

```bash
agentic-evalkit report agentic-evalkit-runs/<run_id>.json --format html
```

`report` regenerates a JSONL, Markdown, or HTML report from the canonical JSON,
which is the single source of truth. The HTML file embeds its CSS and data,
loads no remote scripts or fonts, and has filter buttons for outcome
categories, so you can open it in a browser or attach it to a pull request.

## 7. Compare two runs

With two canonical run files (for example, before and after a change to your
target), compare their paired success rates with a seeded bootstrap interval:

```bash
agentic-evalkit compare run-a.json run-b.json --bootstrap-samples 1000 --seed 0
```

`compare` rejects incompatible runs (different dataset revision, adapter,
grader, target, sampling policy, or attempt count) and lists every mismatch
instead of producing a misleading delta. Runs with different sample selections
are not refused, but `compare` uses only the samples they share and prints a
warning that counts the ones it left out.

## Provider failures print an error code, not a traceback

```bash
agentic-evalkit datasets inspect hf:missing/not-found
```

```text
error [dataset_access_denied] access denied calling is-valid ... (HTTP 401)
```

Every CLI command that talks to a provider prints the error's stable `code` and
message and exits with one of a small set of [exit
codes](cli-reference.md#exit-codes), so a script can act on the failure. You
get a Python traceback only with `--debug`.

## Next steps

- [Providers](providers.md): search Hugging Face datasets, use local files, and
  work offline.
- [Graders](graders.md): how objective checks gate before judges.
- [Targets](targets.md): wire `run` to your own system under test.
- [SWE-bench](swebench.md): the coding-agent preset and its harness boundary.
- [HTTP agent example](http-agent-example.md): a worked example with an
  HTTP-based agent.
- [Experiments](experiments.md): saved multi-arm experiments.
