# CLI reference

The `agentic-evalkit` CLI discovers and caches datasets, creates and validates
manifests, runs evaluations, and turns canonical JSON reports into other
formats or paired comparisons. It needs Python 3.11 or newer.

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

- **Output.** Commands that show structured data print a Rich table. Pass
  `--format json` to `doctor`, `compare`, `calibrate`, or a `datasets` command
  (when its help lists the option) to get JSON on stdout for scripts, for
  example `agentic-evalkit doctor --format json`.
- **Errors.** Commands that accept `--debug` normally turn expected failures
  into a stable error code and a short message. `--debug` gives a full
  traceback.
- **Dataset locators** use a provider prefix:
  - `hf:<owner>/<dataset>` for Hugging Face, for example `hf:openai/gsm8k`.
  - `local:<path>` for a local JSONL, JSON, YAML, or CSV file. From the CLI the
    file must be inside the current working directory (or a folder below it);
    paths outside it are refused.
- Use `--config` and `--split` on `datasets preview` or `datasets pull` when
  the provider cannot select them automatically.

## Check the environment

```bash
agentic-evalkit doctor
agentic-evalkit doctor --offline
```

`doctor` checks the Python version, cache read/write access, Hugging Face
health, and optional-capability availability (currently `swebench`).
`--offline` skips network checks. It exits `3` if any check has error status,
so it can gate a setup script.

## Work with datasets

```bash
agentic-evalkit datasets curated
agentic-evalkit datasets search "grade school math" --limit 5
agentic-evalkit datasets inspect hf:openai/gsm8k
agentic-evalkit datasets preview hf:openai/gsm8k --config main --split test --limit 3
```

`search` defaults to the `huggingface` provider and 20 results. `preview`
defaults to offset `0` and limit `3`.

Cache an exact page before an offline run:

```bash
agentic-evalkit datasets pull hf:openai/gsm8k \
  --config main --split test --offset 0 --limit 100
agentic-evalkit datasets preview hf:openai/gsm8k \
  --config main --split test --offset 0 --limit 100 --offline
```

`pull` records the provider-resolved revision plus the exact config, split,
offset, and limit. It is a snapshot, not a subscription to later updates. An
offline lookup succeeds only when that exact resolution and page are cached;
otherwise it exits with a classified cache-miss error. Set
`AGENTIC_EVALKIT_CACHE_DIR` to choose the cache directory. See
[Providers](providers.md) for cache layout, authentication, and concurrent
writers.

## Create and validate a manifest

```bash
agentic-evalkit init --preset gsm8k --output eval.yaml
agentic-evalkit validate eval.yaml
```

`init` requires `--preset` (list names with `datasets curated`) and refuses to
overwrite an existing file unless you pass `--force`. The manifest it writes
uses the package's smoke target, so you can exercise the pipeline before
swapping in a callable, subprocess, or HTTP target.

`validate` checks manifest parsing and typed constraints only. It does not
resolve a dataset, contact a target, or start an evaluation.

## Calibrate a judge

A model judge may block a release only on measured evidence that it is
accurate (see [Graders](graders.md)). `calibrate` produces that evidence: it
runs a judge over answers a human has already labeled, counts what the judge
got right, and writes the calibration artifact.

```bash
agentic-evalkit calibrate labeled.jsonl --output cal.json
```

The labeled set is a JSON, JSONL, YAML, or CSV file. Each row has these
fields, and `reference` is optional:

```json
{"sample_id": "q-001", "prompt": "What is 6 × 7?",
 "candidate_output": "The answer is 42.", "reference": "42", "label": "good"}
```

`label` is the human's verdict on `candidate_output`: `good` (it really is a
correct answer, so a judge that passes it is right) or `bad`. It is never a
boolean. Rows are read from the working directory only. A row with a missing
field or any other label is rejected, not counted.

The command prints the counts, the measured rates, and one of three verdicts.
It exits `0` if the judge earned the right to gate a release and `3` if not:

```text
GATING: calibration clears every floor; this judge may gate a release
ADVISORY: calibration has 12 held-out positive samples, below the required minimum of 30
UNAVAILABLE: calibration TNR=0.66 is below the project minimum 0.95
```

`ADVISORY` means the evidence is thin or absent. `UNAVAILABLE` means it is
present and bad. **The artifact is written either way**, and it records which
state applies. Give a `GATING` artifact to a `JudgeGrader` and its verdicts can
carry `hard_gate=True`.

Options:

- `--judge <spec>`: the judge to measure. The default, `reference`, is a
  packaged deterministic stand-in for trying the command. Any
  `module.path:factory` import string for a zero-argument callable that returns
  a judge client also works.
- `--calibration-id <name>`: the calibration's name. The default comes from the
  labeled set's filename plus a hash of its contents, so two versions of a set
  cannot share an identity.
- `--threshold <float>`: the judge's own pass bar for the measured rates. The
  project floors apply on top and are stricter for the true-negative rate, so
  lowering this does not lower the real bar.
- `--pass-score-threshold <float>`: the score at or above which a judge verdict
  counts as `good`. It must match the value the `JudgeGrader` that will use the
  artifact was built with.
- `--format json`: write the artifact and the verdict to stdout together.

Abstentions and errors count toward a coverage floor: a non-verdict rate above
0.05 blocks gating even when the answered rows look perfect. Plan to label more
than the 30-sample-per-class minimum. Clearing the true-negative floor with a
95% Wilson lower bound takes at least 73 negative examples, even from a judge
that gets every one right.

The artifact holds counts, identifiers, and timestamps only (no prompt,
candidate output, or judge rationale), so it is safe to commit alongside a
release.

## Run an evaluation

```bash
agentic-evalkit run eval.yaml --limit 5 --yes
```

Before executing, `run` prints the resolved dataset selection, adapter, grader,
target type, sample limit, attempts, and concurrency. In an interactive
terminal it asks for confirmation. `--yes` skips the prompt and is required
when the terminal is not interactive.

Options:

- `--limit <n>`: override the manifest's sample limit for this run.
- `--output-dir <path>`: the report and artifact root (default
  `agentic-evalkit-runs/`).
- `--offline`: require the exact dataset resolution and page to be cached.
- `--debug`: show a traceback.
- `--checkpoint-dir <path>`: save each completed attempt so an interrupted run
  can restart. `--resume` continues from that checkpoint without repeating
  finished attempts, and `--retry-interrupted` also retries attempts that were
  cut off. Both need `--checkpoint-dir`. These three options are not in the
  0.4.1 PyPI release; install from source.

`run` can only build targets of kind `callable`, `subprocess`, or `http`, and
only these built-in names:

- adapters: `gsm8k@1`, `swebench-verified@1`, `grounded-citation-tasks@1`
- graders: `normalized-exact@1`, `judge-reference@1`, `composite-reference@1`,
  `grounded-citation@1`, `swebench-harness@1`

From a source install, a manifest can also use `field-map@1` or a local
`components:` factory. Anything else needs the Python API.

A successful run writes a redacted canonical JSON report named from its run ID
and prints the path. Environment, code, and target fingerprints are computed at
execution time. A run that finishes with sample errors or timeouts still writes
its report, then exits `5`.

### A run can lose evidence and still exit 0

If a sample's output is too large to keep inline, it moves to the artifact
store. When the store refuses or fails to write it (a size cap, a full disk, a
read-only directory), that sample keeps its status and grade, because the
grader already read the full output. No count changes and the exit code stays
`0`, so `outcomes` shows nothing. The command prints one extra line instead:

```text
warning: 2 sample(s) lost their output -- it could not be written to the artifact store and is not in the report; see artifacts.output_spill_error
```

The line is deliberately unwrapped so a script can match it. Each affected
sample has `execution.output` set to `null` and a record in
`execution.artifacts.output_spill_error` with the failure type, the
`output_spill_failed` code, and a redacted message. Those samples cannot be
re-graded from the report; re-run them if you need the answers.

The record can also appear on a sample whose output survived, for example when
a malformed `secret_patterns` in a caller-supplied redaction policy fails
before the store is used. Those samples keep their `output` and are not counted
by the warning. Lost evidence means `output` is `null` *and* the record is
present. A script that cares about completeness should check the warning or
that pair of conditions, not only the exit code.

## Generate another report format

```bash
agentic-evalkit report agentic-evalkit-runs/<run-id>.json --format markdown
agentic-evalkit report agentic-evalkit-runs/<run-id>.json --format jsonl
agentic-evalkit report agentic-evalkit-runs/<run-id>.json --format html
```

`report` builds a Markdown, JSONL, or self-contained HTML report from the
canonical JSON. Without `--output`, the source suffix is replaced with `.md`,
`.jsonl`, or `.html`. It reapplies the default redaction policy and recomputes
aggregates from the run data.

## Compare compatible runs

```bash
agentic-evalkit compare run-a.json run-b.json \
  --bootstrap-samples 1000 --seed 0
```

`compare` reports the paired success-rate estimate and its 2.5th and 97.5th
bootstrap percentiles. The same inputs and seed always give the same result.
`--bootstrap-samples` accepts 100 through 10,000 (default 1,000).

The runs must agree on dataset identity and revision, adapter, grader, target,
sampling policy, and attempt count. They must also have the same environment
and code fingerprints, unless you pass `--allow-cross-environment`, which
waives only those two checks and reports which it waived. An incompatibility
lists every mismatch and exits `2`.

`compare` pairs results by sample ID and attempt number and uses only the pairs
both runs share. Runs with no pairs in common are refused. Runs with a
different sample selection (for example `--limit 5` against `--limit 10`) are
**not** refused: the comparison silently covers only the overlap. Check that
the printed `paired=` count (or `paired_count` and `sample_count` in
`--format json`) is what you expected.

## Audit a run for integrity

```bash
agentic-evalkit integrity runs/swe-001 [--context integrity_context.json]
```

`integrity` reads the run's canonical report, plus `tool_calls.jsonl` and
`integrity_context.json` when present, and writes `integrity_report.json` with
`raw_pass_rate`, `clean_pass_rate`, and the flags behind each instance. It
never calls a target or changes the run's grades. A `--context` file that does
not exist is an error. See [Integrity audit](integrity.md).

## Exit codes

| Code | Meaning |
| ---: | --- |
| `0` | Success. |
| `2` | Invalid input, manifest, schema, or run comparison. |
| `3` | Missing capability, a failing `doctor` check, or a judge that has not earned gating authority. |
| `4` | Provider, dataset, dataset-integrity (checksum), rate-limit, or offline-cache error. |
| `5` | Evaluation or other infrastructure error. |
| `130` | The user cancelled an interactive run. |

Scripts should check both the exit code and the generated report. Exit `5` from
`run` can accompany a valid report that preserves the evidence for failed or
timed-out samples.
