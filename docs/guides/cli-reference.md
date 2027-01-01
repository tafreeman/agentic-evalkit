# CLI reference

The `agentic-evalkit` command-line interface discovers and caches datasets,
creates and validates evaluation manifests, runs evaluations, and turns
canonical JSON reports into other formats or paired statistical comparisons. It
needs Python 3.11 or newer, and this page covers what each command does, its
main options, and the exit codes a script can check.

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
| `init` | Create a manifest from a curated preset or local starter template. |
| `validate` | Validate a manifest without executing it. |
| `calibrate` | Measure a judge against labeled answers and write its calibration. |
| `run` | Execute a manifest and write canonical JSON. |
| `report` | Regenerate JSONL, Markdown, or HTML from canonical JSON. |
| `compare` | Compare compatible runs with a paired bootstrap interval. |
| `integrity` | Audit a finished run for known-fix lookups, test edits, and grader exploits. |
| `experiments validate` / `run` / `resume` / `status` / `compare` / `report` | Work with saved multi-arm experiments. See [Experiments](experiments.md). |

## Conventions

- **Output.** Commands that display structured data print a Rich table by
  default. Pass `--format json` to `doctor`, `compare`, `calibrate`, or a
  `datasets` command (when its help lists the option) to get JSON on stdout for
  scripts, for example `agentic-evalkit doctor --format json`.
- **Errors.** Commands that accept `--debug` normally turn expected failures
  into a stable error code with a short explanatory message, and `--debug`
  displays the complete traceback instead.
- **Dataset locators** begin with a prefix that identifies the provider:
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

`doctor` verifies the Python version, cache read/write permissions, Hugging Face
service health, and the availability of optional capabilities (currently
`swebench`). `--offline` skips network checks. It exits `3` if any check has
error status, so it can gate a setup script.

Two checks prove less than their names suggest. The cache check writes to the
system temporary folder, not to your cache directory. The `swebench` check only
looks for the installed package, not for a running Docker daemon.

## Work with datasets

```bash
agentic-evalkit datasets curated
agentic-evalkit datasets search "grade school math" --limit 5
agentic-evalkit datasets inspect hf:openai/gsm8k
agentic-evalkit datasets preview hf:openai/gsm8k --config main --split test --limit 3
```

By default, `search` queries the `huggingface` provider and returns 20 results,
and `preview` starts at offset `0` with a limit of `3` records.

Cache an exact page before an offline run:

```bash
agentic-evalkit datasets pull hf:openai/gsm8k \
  --config main --split test --offset 0 --limit 100
agentic-evalkit datasets preview hf:openai/gsm8k \
  --config main --split test --offset 0 --limit 100 --offline
```

`pull` records the revision that the provider resolved, together with the exact
configuration, split, offset, and limit, so the result is a snapshot, not a
subscription to later updates. An offline lookup succeeds only when that exact
resolution and page are cached; otherwise it exits with a classified cache-miss
error. Set `AGENTIC_EVALKIT_CACHE_DIR` to choose the cache directory, and see
[Providers](providers.md) for the cache layout, authentication, and concurrent
writers.

## Create and validate a manifest

```bash
agentic-evalkit init --preset gsm8k --output eval.yaml
agentic-evalkit init --template local-qa --output eval.yaml
agentic-evalkit init --template local-qa --target-kind http \
  --target-url https://agent.example.com/eval --credential-hook AGENT_TOKEN
agentic-evalkit validate eval.yaml
```

`init` accepts either `--preset` (`datasets curated` lists the available names)
or `--template` (such as `local-qa`, which scaffolds a local `questions.jsonl`
dataset and a runnable `starter_target.py` for offline runs). You can combine
either option with `--target-kind` (`callable`, `subprocess`, `http`) and
`--target-callable`, `--target-cmd`, `--target-url`, or `--credential-hook` to
configure your own system directly. Without `--force`, `init` refuses to
overwrite any existing planned output file.

`validate` checks manifest parsing and typed constraints only, so it does not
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

`label` is the human's verdict on `candidate_output`: `good` (it really is a
correct answer, so a judge that passes it is right) or `bad`. It is never a
boolean, and a row with a missing field or any other label is rejected, not
counted. Rows are read from the working directory only.

The command prints the counts, the measured rates, and one of three verdicts.
It exits `0` if the judge earned the authority to gate a release and `3` if it
did not:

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
  packaged deterministic substitute that lets you try the command. The option
  also accepts any `module.path:factory` import string for a zero-argument
  callable that returns a judge client.
- `--calibration-id <name>`: the calibration's identifier. The default combines
  the labeled set's filename with a hash of its contents, so two versions of a
  set cannot share an identity.
- `--threshold <float>`: the judge's own pass bar for the measured
  rates. The project floors apply on top and are stricter for the
  true-negative rate, so lowering this does not lower the real bar.
- `--pass-score-threshold <float>`: the score at or above which a judge verdict
  counts as `good`. It must match the value configured on the `JudgeGrader` that
  will consume the artifact.
- `--format json`: write the artifact and the verdict to stdout together.

Abstentions and errors count against a coverage floor, so a non-verdict
rate above 0.05 blocks gating even when every answered row appears perfect. Plan
to label more than the minimum of 30 samples per class. Clearing the
true-negative floor with a 95% Wilson lower bound takes at least 73
negative examples, even from a judge that classifies every one correctly.

The artifact contains counts, identifiers, and timestamps only (no prompt,
candidate output, or judge rationale), so it is safe to commit alongside a
release.

## Run an evaluation

```bash
agentic-evalkit run eval.yaml --limit 5 --yes
```

Before execution, `run` prints the dataset selection, adapter, grader,
target type, sample limit, attempt count, and concurrency. In an interactive
terminal it asks for confirmation. `--yes` skips the prompt and is required when
the terminal is not interactive.

Options:

- `--limit <n>`: override the manifest's sample limit for this run.
- `--offset <n>`: skip the first `n` samples. With `--sample-id` or `--filter`,
  the offset and the limit count only the samples that matched.
- `--sample-id <id>`: run only this sample. Repeat it to select several, which
  run in dataset order. An ID that is not in the dataset stops the run with an
  error, so a typo cannot quietly shrink the result.
- `--filter <expression>`: run only the samples that match, as described in
  [Select samples](#select-samples).
- `--output-dir <path>`: the report and artifact root (default
  `agentic-evalkit-runs/`).
- `--offline`: require the exact dataset resolution and page to be cached.
- `--debug`: show a traceback.
- `--checkpoint-dir <path>`: save each completed attempt so that an
  interrupted run can restart. The folder must not already hold a checkpoint
  unless you pass `--resume`.
- `--resume`: continue from the checkpoint in `--checkpoint-dir` without
  repeating finished attempts. If an attempt was cut off partway, the command
  stops with exit code 2, because your system may already have acted on it.
- `--retry-interrupted`: with `--resume`, run the cut-off attempts again. Use it
  only after you check that repeating them is safe.
- `--retry-errors`: with `--checkpoint-dir` and `--resume`, re-run attempts that
  ended in an operational error or timeout while keeping definitive grades
  (`PASS`, `FAIL`, `PARTIAL`, `ABSTAIN`, `UNAVAILABLE`). May be combined with
  `--retry-interrupted`.
- `--cost-limit <usd>`, `--token-limit <n>`, `--time-limit <seconds>`: stop
  starting attempts once the run reaches this total.
- `--fail-on-error <n>`: stop once `n` attempts have hit an execution or grader
  error. A decimal such as `0.1` is a share of the planned attempts instead, so
  `1` means one error and `1.0` means all of them.

### Stop a run at a limit

A limit stops the run between attempts. Attempts already in flight finish and are
saved, so spending can pass the limit by up to one attempt per concurrent slot.
The run then writes its report, prints a `halted:` line and exits with code 5,
without checking `--min-pass-rate` or `--max-failures`.

You can set the same limits in the manifest, and a flag overrides the matching
field:

```yaml
limits:
  cost_limit_usd: 5.0
  token_limit: 200000
  time_limit_seconds: 600
  fail_on_error: 3
```

The cost and token limits rely on what your target reports. A target that leaves
out `cost_usd` or its token counts adds nothing to the total, so the limit cannot
stop that run. You get one warning when this happens.

With `--resume`, saved attempts count toward the cost, token and error limits, so
raise the limit before you resume a run that reached one. The time limit starts
again.

### Select samples

`--sample-id`, `--filter`, `--shuffle` / `--no-shuffle`, and `--shuffle-seed`
control which samples a run selects, without a second copy of the dataset. You
can also set `sample_ids`, `filter`, `shuffle`, `shuffle_seed`, `offset` and
`limit` under `selection:` in the manifest, and a flag replaces the manifest's
value for that run.

```bash
agentic-evalkit run eval.yaml --sample-id gsm8k:12 --sample-id gsm8k:40 --yes
agentic-evalkit run eval.yaml --filter "metadata.level = 'hard' and not tag = slow" --yes
agentic-evalkit run eval.yaml --shuffle --shuffle-seed 42 --limit 25 --yes
agentic-evalkit run eval.yaml --no-shuffle --yes
```

```yaml
selection:
  shuffle: true
  shuffle_seed: 42
  offset: 0
  limit: 25
```

When `shuffle` is enabled, eligible samples (after `sample_ids` and `filter`
checks) are deterministically shuffled before `offset` and `limit` slicing. The
shuffle seed resolves in order from `selection.shuffle_seed`, then
`sampling.seed`, and defaults to `0`. Passing `--shuffle-seed` implies
`--shuffle`; passing `--no-shuffle` turns off shuffling and clears any
manifest `shuffle_seed`; combining `--no-shuffle` with `--shuffle-seed` fails
fast with an input error.

A filter tests `sample_id`, `tag` (or `tags`) and `metadata.<key>`, where nested
keys are joined with dots.

- `=` and `!=` compare one value. For `tag`, `=` means that the sample has it.
- `in` and `not in` take a list, such as `sample_id in (a, b)`. With the field on
  the right, such as `slow in tags`, they test whether it contains the value.
- `and`, `or`, `not` and parentheses combine tests.

Quote a metadata value that is text but looks like a number, `true` or `null`,
because an unquoted one is read as that type: `metadata.year = 2024` matches the
number and `metadata.year = '2024'` matches the text. A sample without the
metadata key never matches `=` or `in`, and always matches `!=` and `not in`.

A filter that matches nothing stops the run with an error. `--sample-id`,
`--filter`, and `--shuffle` all read the dataset from the start — and
shuffling reads the full dataset before slicing — so on a large remote dataset
expect more requests than an unshuffled run that uses only `--limit`.

`run` can build only targets of kind `callable`, `subprocess`, or `http`,
and it recognizes only these built-in component names:

- adapters: `gsm8k@1`, `swebench-verified@1`, `grounded-citation-tasks@1`,
  `field-map@1` (needs a `field_map:` block)
- graders: `normalized-exact@1`, `normalized-exact-ci@1`, `contains@1`,
  `icontains@1`, `regex@1`, `is-json@1`, `assertions@1` (needs a
  `grader_config:` block), `judge-reference@1`, `composite-reference@1`,
  `grounded-citation@1`, `swebench-harness@1`

A manifest can also load its own adapter and grader from a local `components:`
factory, and [Experiments](experiments.md#native-manifest-arms) shows both
blocks. Any other component requires the Python API.

A successful run writes a redacted canonical JSON report, named after its run
identifier, and prints the path. The environment, code, and target fingerprints
are computed at execution time. A run that completes with sample errors or
timeouts still writes its report and then exits `5`.

### A run can lose evidence and still exit 0

When a sample's output is too large to keep inline, it moves to the
artifact store. If the store refuses or fails to write it (a size limit, a full
disk, a read-only directory), that sample keeps its status and grade, because the
grader had already read the complete output. No outcome count changes and the
exit code remains `0`, so the `outcomes` line gives no indication of the loss.
The command prints one extra line instead:

```text
warning: 2 sample(s) lost their output -- it could not be written to the artifact store and is not in the report; see artifacts.output_spill_error
```

The line is deliberately unwrapped so that a script can match it. Each affected
sample has `execution.output` set to `null` and a record in
`execution.artifacts.output_spill_error` containing the failure type, the
`output_spill_failed` code, and a redacted message. Those samples cannot be
re-graded from the report, so re-run them if you need their answers.

The same record can also appear on a sample whose output survived, for example
when a malformed `secret_patterns` entry in a caller-supplied redaction policy
causes a failure before the store is used. Those samples keep their `output`
and are not counted by the warning. Lost evidence means `output` is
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
canonical JSON. Without `--output`, the source suffix is replaced with `.md`,
`.jsonl`, or `.html`. It also reapplies the default redaction policy and
recalculates the aggregate statistics from the run data.

## Grade a saved run again

```bash
agentic-evalkit score agentic-evalkit-runs/<run-id>.json \
  --grader normalized-exact@1 --output rescored.json
```

`score` applies a different grader to the answers a run already saved, so you can
fix a grader without paying for the target calls again. Name a built-in with
`--grader`, or pass `--manifest` to use that file's grader, including
`assertions@1` and a `components:` factory. It writes a new report with its own
run identifier and a `parent_run_id`, and never overwrites the source file.

It grades only attempts that completed. Saved answers are already redacted, so a
grader that looks for a redacted value sees the placeholder instead. If a large
answer moved to the artifact store, pass `--artifact-dir`. Without it, or if the
stored file has changed, that sample is an error. `--min-pass-rate`,
`--max-failures` and `--allow-advisory-gate` work as they do in `run`.

## Compare compatible runs

```bash
agentic-evalkit compare run-a.json run-b.json \
  --bootstrap-samples 1000 --seed 0
```

`compare` reports the paired success-rate estimate together with its 2.5th and
97.5th bootstrap percentiles. The same inputs and seed always give the same
result. `--bootstrap-samples` accepts values from 100 through 10,000 (default
1,000).

The two runs must agree on dataset identity and revision, adapter, grader,
target, sampling policy, and attempt count. They must also have matching
environment and code fingerprints unless you pass `--allow-cross-environment`,
which waives only those two checks and reports which ones it waived. When the
runs are incompatible, the command lists every mismatch and exits `2`.

`compare` pairs results by sample identifier and attempt number and uses only
the pairs that both runs share. Runs that have no pairs in common are refused.
Runs with different sample selections (for example `--limit 5` against
`--limit 10`) are **not** refused, and the comparison covers only the overlap.
The table output prints a warning with the number of results left out of each
run. `--format json` prints no warning, so check `left_only_count` and
`right_only_count` there.

## Audit a run for integrity

```bash
agentic-evalkit integrity runs/swe-001 [--context integrity_context.json]
```

`integrity` reads the run's canonical report, together with `tool_calls.jsonl`
and `integrity_context.json` when they are present, and writes
`integrity_report.json` containing `raw_pass_rate`, `clean_pass_rate`, and the
flags recorded against each instance. It never calls a target or changes the
run's grades. A `--context` file that does not exist is an error, and so is a
directory that holds no run report or more than one. See
[Integrity audit](integrity.md).

## Exit codes

| Code | Meaning |
| ---: | --- |
| `0` | Success. |
| `2` | Invalid input, manifest, schema, or run comparison. |
| `3` | Missing capability, a failing `doctor` check, or a judge that has not earned gating authority. |
| `4` | Provider, dataset, dataset-integrity (checksum), rate-limit, or offline-cache error. |
| `5` | Evaluation or other infrastructure error. |
| `130` | The user cancelled an interactive run. |

Automation scripts should check both the exit code and the generated report,
because exit `5` from `run` can accompany a valid report that preserves the
evidence for failed or timed-out samples.
