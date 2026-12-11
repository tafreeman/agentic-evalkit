# CLI reference

The `agentic-evalkit` command-line interface discovers and caches datasets,
creates and validates evaluation manifests, executes evaluations, and converts
canonical JSON reports into other formats or paired statistical
comparisons. Installation requires Python 3.11 or newer.

```bash
pip install agentic-evalkit
agentic-evalkit --version
agentic-evalkit <command> --help   # options for the installed version
```

## Command map

| Command | Purpose |
| --- | --- |
| `doctor` | Check Python, cache, provider, and optional-capability readiness. |
| `datasets curated` | List the built-in dataset presets without network access. |
| `datasets search` | Search a provider's dataset catalog. |
| `datasets inspect` | Resolve a dataset locator and display its metadata. |
| `datasets preview` | Preview one page of raw dataset records. |
| `datasets pull` | Resolve and cache one immutable dataset page. |
| `init` | Create a manifest from a curated preset. |
| `validate` | Validate a manifest without executing it. |
| `calibrate` | Measure a judge against labeled answers and write its calibration. |
| `run` | Execute a manifest and write canonical JSON. |
| `report` | Regenerate JSONL, Markdown, or HTML from canonical JSON. |
| `compare` | Compare compatible runs with a paired bootstrap interval. |
| `integrity` | Audit a finished run for known-fix lookups, test edits, and grader exploits. Not in the 0.4.1 PyPI release; install from source. |
| `experiments validate` / `run` / `resume` / `status` / `compare` / `report` | Work with saved multi-arm experiments. Not in the 0.4.1 PyPI release; install from source. See [Experiments](experiments.md). |

## Conventions

- **Output.** Commands that display structured data print a Rich table by
  default. If a script needs machine-readable output, pass `--format json` to
  `doctor`, `compare`, `calibrate`, or a `datasets` command (when its help lists
  the option) to receive JSON on stdout, for example
  `agentic-evalkit doctor --format json`.
- **Errors.** Commands that accept `--debug` normally convert expected failures
  into a stable error code with a short explanatory message, and `--debug`
  displays the complete traceback instead.
- **Dataset locators** begin with a prefix that identifies the provider:
  - `hf:<owner>/<dataset>` for Hugging Face, for example `hf:openai/gsm8k`.
  - `local:<path>` for a local JSONL, JSON, YAML, or CSV file. From the CLI the
    file must be inside the current working directory (or a folder below it);
    paths outside it are refused.
- Specify `--config` and `--split` on `datasets preview` or `datasets pull` when
  the provider cannot determine the configuration and split automatically.

## Check the environment

```bash
agentic-evalkit doctor
agentic-evalkit doctor --offline
```

`doctor` verifies the Python version, cache read/write permissions, Hugging Face
service health, and the availability of optional capabilities (currently
`swebench`), while `--offline` omits the checks that require network access.
Because it exits `3` whenever any check reports an error status, you can use it
to gate an automated setup script.

## Work with datasets

```bash
agentic-evalkit datasets curated
agentic-evalkit datasets search "grade school math" --limit 5
agentic-evalkit datasets inspect hf:openai/gsm8k
agentic-evalkit datasets preview hf:openai/gsm8k --config main --split test --limit 3
```

By default, `search` queries the `huggingface` provider and returns 20 results,
and `preview` starts at offset `0` with a limit of `3` records.

Before an offline evaluation, cache the exact dataset page that it will require:

```bash
agentic-evalkit datasets pull hf:openai/gsm8k \
  --config main --split test --offset 0 --limit 100
agentic-evalkit datasets preview hf:openai/gsm8k \
  --config main --split test --offset 0 --limit 100 --offline
```

`pull` records the revision that the provider resolved, together with the exact
configuration, split, offset, and limit. The result is a snapshot, not
a subscription to later updates. An offline lookup therefore succeeds only when
that exact resolution and page are already cached, and otherwise the command
exits with a classified cache-miss error. Set `AGENTIC_EVALKIT_CACHE_DIR` to
choose the cache directory, and see [Providers](providers.md) for the cache
layout, authentication, and concurrent writers.

## Create and validate a manifest

```bash
agentic-evalkit init --preset gsm8k --output eval.yaml
agentic-evalkit validate eval.yaml
```

`init` requires the `--preset` option (`datasets curated` lists the available
names) and refuses to overwrite an existing file unless you pass `--force`. The
generated manifest references the package's smoke target, so you can exercise the
complete pipeline before substituting a callable, subprocess, or HTTP target.

`validate` checks manifest parsing and typed constraints only. It does not
resolve a dataset, contact a target, or start an evaluation.

## Calibrate a judge

A model judge may block a release only when measured evidence demonstrates that
it is accurate (see [Graders](graders.md)). `calibrate` produces that evidence. It
runs the judge over answers that a human has already labeled, counts the
verdicts it got right, and writes a calibration artifact.

```bash
agentic-evalkit calibrate labeled.jsonl --output cal.json
```

The labeled set is a JSON, JSONL, YAML, or CSV file in which each row contains
the following fields, and `reference` is optional:

```json
{"sample_id": "q-001", "prompt": "What is 6 × 7?",
 "candidate_output": "The answer is 42.", "reference": "42", "label": "good"}
```

`label` records the human verdict on `candidate_output` as either `good` (the
answer really is correct, so a judge that passes it is right) or `bad`, and it
is never a boolean. Rows are read from the working directory only, and a row with
a missing field or any other label value is rejected, not counted.

The command prints the counts, the measured accuracy rates, and one of three
verdicts. It exits `0` if the judge earned the authority to gate a release and
`3` if it did not:

```text
GATING: calibration clears every floor; this judge may gate a release
ADVISORY: calibration has 12 held-out positive samples, below the required minimum of 30
UNAVAILABLE: calibration TNR=0.66 is below the project minimum 0.95
```

`ADVISORY` indicates that the calibration evidence is insufficient or absent,
whereas `UNAVAILABLE` indicates that evidence exists and is unfavorable. **The
artifact is written either way**, and it records which state applies. When you
supply a `GATING` artifact to a `JudgeGrader`, its verdicts can carry
`hard_gate=True`.

Options:

- `--judge <spec>`: the judge to measure. The default, `reference`, is a
  packaged deterministic substitute that lets you try the command. It also
  accepts any `module.path:factory` import string for a zero-argument callable
  that returns a judge client.
- `--calibration-id <name>`: the calibration's identifier. The default combines
  the labeled set's filename with a hash of its contents, so two versions of a
  set cannot share an identity.
- `--threshold <float>`: the judge's own passing threshold for the measured
  rates. The project minimums apply in addition and are stricter for the
  true-negative rate, so lowering this value does not lower the effective
  requirement.
- `--pass-score-threshold <float>`: the score at or above which a judge verdict
  counts as `good`. It must match the value configured on the `JudgeGrader` that
  will consume the artifact.
- `--format json`: write the artifact and the verdict to stdout together.

Abstentions and errors count against a coverage requirement, so a non-verdict
rate above 0.05 blocks gating even when every answered row appears perfect. Plan
to label more than the minimum of 30 samples per class. Clearing the
true-negative requirement with a 95% Wilson lower bound takes at least 73
negative examples, even from a judge that classifies every one correctly.

The artifact contains counts, identifiers, and timestamps only (no prompt,
candidate output, or judge rationale), so it is safe to commit alongside a
release.

## Run an evaluation

```bash
agentic-evalkit run eval.yaml --limit 5 --yes
```

Before execution, `run` prints the resolved dataset selection, adapter, grader,
target type, sample limit, attempt count, and concurrency. In an interactive terminal it then
requests confirmation, and `--yes` skips that prompt and is mandatory when the
terminal is not interactive.

Options:

- `--limit <n>`: override the manifest's sample limit for this run.
- `--output-dir <path>`: the report and artifact root (default
  `agentic-evalkit-runs/`).
- `--offline`: require the exact dataset resolution and page to be cached.
- `--debug`: show a traceback.
- `--checkpoint-dir <path>`: persist each completed attempt so that an
  interrupted run can restart. `--resume` continues from that checkpoint without
  repeating completed attempts, and `--retry-interrupted` also retries
  attempts that were interrupted. Both require `--checkpoint-dir`. These three
  options are not in the 0.4.1 PyPI release; install from source.

`run` can construct only targets of kind `callable`, `subprocess`, or `http`,
and it recognizes only the following built-in component names:

- adapters: `gsm8k@1`, `swebench-verified@1`, `grounded-citation-tasks@1`
- graders: `normalized-exact@1`, `judge-reference@1`, `composite-reference@1`,
  `grounded-citation@1`, `swebench-harness@1`

With a source installation, a manifest can also use `field-map@1` or a
local `components:` factory, and any other component requires the Python API.

A successful run writes a redacted canonical JSON report, named after its run
identifier, and prints the path. The environment, code, and target fingerprints
are computed at execution time. A run that completes with sample errors or
timeouts still writes its report and then exits `5`.

### A run can lose evidence and still exit 0

When a sample's output is too large to retain inline, it is transferred to the
artifact store. If the store refuses or fails to write it (a size limit, a full
disk, a read-only directory), that sample keeps its status and grade, because the
grader had already read the complete output. No outcome count changes and the
exit code remains `0`, so the `outcomes` line gives no indication of the loss.
The command prints one extra warning instead:

```text
warning: 2 sample(s) lost their output -- it could not be written to the artifact store and is not in the report; see artifacts.output_spill_error
```

The warning is deliberately unwrapped so that a script can match it. Each
affected sample has `execution.output` set to `null` and a record in
`execution.artifacts.output_spill_error` containing the failure type, the
`output_spill_failed` code, and a redacted message. Those samples cannot be
re-graded from the report, so re-run them if you need their answers.

The same record can also appear on a sample whose output survived, for example
when a malformed `secret_patterns` entry in a caller-supplied redaction policy
causes a failure before the store is used. Those samples keep their `output`
and are not counted by the warning. Evidence is lost only when `output` is
`null` *and* the record is present. A script that depends on completeness should
check for the warning or for that combination of conditions, not only the exit
code.

## Generate another report format

```bash
agentic-evalkit report agentic-evalkit-runs/<run-id>.json --format markdown
agentic-evalkit report agentic-evalkit-runs/<run-id>.json --format jsonl
agentic-evalkit report agentic-evalkit-runs/<run-id>.json --format html
```

`report` generates a Markdown, JSONL, or self-contained HTML report from the
canonical JSON, and without `--output` it replaces the source suffix with `.md`,
`.jsonl`, or `.html`. It also reapplies the default redaction policy and
recalculates the aggregate statistics from the run data.

## Compare compatible runs

```bash
agentic-evalkit compare run-a.json run-b.json \
  --bootstrap-samples 1000 --seed 0
```

`compare` reports the paired success-rate estimate together with its 2.5th and
97.5th bootstrap percentiles, and identical inputs with the same seed always
produce an identical result. `--bootstrap-samples` accepts values from 100
through 10,000 (default 1,000).

The two runs must agree on dataset identity and revision, adapter, grader,
target, sampling policy, and attempt count. They must also have matching
environment and code fingerprints unless you pass `--allow-cross-environment`,
which waives only those two checks and reports which ones it waived. When the
runs are incompatible, the command lists every mismatch and exits `2`.

`compare` pairs results by sample identifier and attempt number and uses only
the pairs that both runs share, and it refuses runs that have no pairs in common.
Runs with different sample selections (for example `--limit 5` against
`--limit 10`) are **not** refused, and the comparison silently covers only the
overlap. Verify that the printed `paired=` count (or `paired_count` and
`sample_count` in `--format json`) matches your expectation.

## Audit a run for integrity

```bash
agentic-evalkit integrity runs/swe-001 [--context integrity_context.json]
```

`integrity` reads the run's canonical report, together with `tool_calls.jsonl`
and `integrity_context.json` when they are present, and writes
`integrity_report.json` containing `raw_pass_rate`, `clean_pass_rate`, and the
flags recorded against each instance. It never invokes a target or modifies the
run's grades, and specifying a `--context` file that does not exist is an error.
See [Integrity audit](integrity.md).

## Exit codes

| Code | Meaning |
| ---: | --- |
| `0` | Success. |
| `2` | Invalid input, manifest, schema, or run comparison. |
| `3` | Missing capability, a failing `doctor` check, or a judge that has not earned gating authority. |
| `4` | Provider, dataset, dataset-integrity (checksum), rate-limit, or offline-cache error. |
| `5` | Evaluation or other infrastructure error. |
| `130` | The user cancelled an interactive run. |

Automation scripts should examine both the exit code and the generated report,
because exit `5` from `run` can accompany a valid report that preserves the
evidence for failed or timed-out samples.
