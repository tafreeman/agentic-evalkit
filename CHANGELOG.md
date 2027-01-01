# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- A manifest can set `target.kind` to `openai` or `anthropic` to evaluate a model
  directly, including one behind an OpenAI-compatible server. `OpenAiTarget` and
  `AnthropicTarget` do the same from Python. They need no provider SDK.
- Manifests take `grader: llm-judge@1`, which grades with any OpenAI-compatible chat
  endpoint. Set the URL, the model, a rubric and the name of the environment variable
  that holds the key. `calibrate --manifest` measures that judge on a labeled set, and
  it can only fail a build once it has a calibration.
- `init --template local-qa` writes a manifest, a three-question dataset and a
  target that runs offline. `--target-kind`, `--target-callable`, `--target-cmd`,
  `--target-url` and `--credential-hook` point a preset or a template at your own
  system. `run` now also finds a callable target next to its manifest or in the
  current folder.
- `run` takes `--cost-limit`, `--token-limit`, `--time-limit` and
  `--fail-on-error`, and a manifest takes a `limits` block. A run that reaches a
  limit lets its open attempts finish, writes the report with the reason, and
  exits with code 5.
- `run` takes `--sample-id`, `--filter` and `--offset`, and a manifest takes
  `selection.sample_ids`, so you can run chosen samples without editing the
  dataset. An unknown ID, or a filter that matches nothing, is an error.
- `McpTarget` can call MCP servers that support only revision 2026-07-28, which
  has no `initialize` handshake. Other servers get the same messages as before
  (ADR-0031).
- A manifest can set `grader: assertions@1` and list its checks in
  `grader_config`: exact, contains, prefix, regex, JSON and JSON Schema.
  `contains@1`, `icontains@1`, `regex@1`, `is-json@1` and
  `normalized-exact-ci@1` do one check each. `jsonschema` is now a required
  dependency.
- `score` grades a saved run again with a different grader and makes no target
  calls. `EvalRunner.rescore` does the same from Python. If you change only the
  grader, `run --resume` now keeps the finished attempts and grades them again
  instead of refusing the checkpoint.
- `run --resume --retry-errors` and `experiments resume --retry-errors` run
  again only the attempts that hit an error or a timeout, and keep every graded
  one. The old error leaves the checkpoint when its attempt is queued again.
- `run` takes `--shuffle` and `--shuffle-seed`, and a manifest takes
  `selection.shuffle` and `selection.shuffle_seed`, so a run with `--limit` can
  draw the same random subset each time. Without a seed it uses `sampling.seed`,
  then 0. Shuffling reads the whole dataset first.
- The HTML comparison report sorts by sample, transition, score, latency or cost
  from its column headers, and shows tool calls and telemetry as cards instead of
  raw JSON. The pass rate delta, its interval and the regression gate now read as
  percentages, and in `ci` mode the gate line says that it tests the upper bound.
- HTML reports show a failed sample's error next to its output, mark the error tab,
  and give each block Copy and Expand buttons. Table previews show the answer text
  instead of its JSON.
- HTML reports write limits with their units, times in UTC, and `Not recorded` where
  a value is missing. The comparison report has a table of both runs' provenance and
  marks the fields you waived.

### Changed

- `agentic_evalkit.targets` loads each target on first use. Every CLI
  command, `--help` included, used to import `claude-agent-sdk` and `mcp`
  whenever the `claude` extra was installed. Imports such as
  `from agentic_evalkit.targets import HttpTarget` work as before.
- `selection.filter` in a manifest now takes effect. Earlier versions accepted
  the field and ignored it, so a manifest that sets it now runs fewer samples,
  or fails if the expression is not valid. A negative `offset` or `limit` is
  also an error.
- A checkpoint written by an earlier version cannot be resumed, because the
  manifest it is checked against has gained `selection.sample_ids`,
  `selection.shuffle` and `selection.shuffle_seed`. Finish the run with the
  version that started it, or start again in a new folder.

### Fixed

- An HTTP target's key no longer reaches the saved result when it holds a space
  or a line break. `httpx` refuses such a header with an error that quotes the
  whole value, and that text was recorded as the error message.
- `HttpTarget` also redacts `x-api-key` headers.
- `compare_study_runs` raised `OverflowError` for a study with 1023 or more
  discordant instances, because its McNemar p-value divided by a float power
  of two. It now shares the integer arithmetic `compare_experiment_arms`
  already used. Smaller studies get the same p-values as before.
- `load_experiment` compared the benchmark `reviewed_on` date against the local
  calendar. West of UTC late in the day, a review dated today (UTC) was rejected
  as "in the future". The check now uses the UTC date, like the rest of the
  package.

## [0.5.0] - 2026-12-17

### Added

- `agentic_evalkit.graders.conformal` (ADR-0028): calibrates a score
  threshold on held-out data with an exact finite-sample guarantee --
  conformal risk control (expected loss) or a Clopper-Pearson-equivalent
  high-probability bound for binary losses -- and returns a frozen
  `ThresholdCertificate` that is `GATING`, `ADVISORY` (too little data) or
  `UNAVAILABLE` (no observed threshold certifies). It is evidence for choosing a
  threshold only; no grader imports it and it cannot open a hard gate.
- Coding-eval integrity harness (ADR-0027): `agentic_evalkit.integrity` audits a
  finished run for known-fix lookups, unrestored test edits and grader exploits
  (pre-flight, diff guard, trajectory audit) and writes `integrity_report.json`
  with `raw_pass_rate` and `clean_pass_rate`. `agentic-evalkit integrity <run_dir>`
  runs it; an experiment may declare an `integrity:` block. A flagged run grades
  `UNAVAILABLE` through `integrity_gated()`, never `FAIL` or `PASS`.
  `ClaudeAgentTarget` now records its tool calls (strings capped so a file read
  cannot bloat the report), and the tool-call record has a versioned schema at
  `schemas/tool-call-record.v1.schema.json`. See the new Integrity audit guide.
- Durable evaluation interfaces (ADR-0026): manifests can declare a typed
  nested field map or one explicit local component factory. Factory source,
  selected function, and literal config are fingerprinted into run provenance.
  `run --checkpoint-dir` records completed attempts for deterministic resume
  and refuses changed run semantics.

### Changed

- Redaction moved out of the reporters package into its own
  `agentic_evalkit.redaction` package (ADR-0029), which depends only on
  `agentic_evalkit.models`. Import `RedactionPolicy`,
  `DEFAULT_REDACTION_POLICY`, `apply_redaction` and `redact_text` from there.
  `agentic_evalkit.reporters` and `agentic_evalkit.reporters.base` still export
  the same four objects, so existing imports keep working. The private helpers
  that moved (`_is_artifact_digest` and the `_redact_*` sweep functions) are
  not aliased at the old path.
  The runner, the judge, HELM log capture and experiment error text call
  `redact_text` instead of their own copies of the substitution; their output
  is unchanged.
- Added `hypothesis` to the dev group and property tests for `wilson_interval`,
  `clustered_interval` and `compare_runs` symmetry (test-only).

### Removed

- `EvalRunner` and `JudgeGrader` no longer accept `redaction_policy=None`,
  which 0.4.0 deprecated. This is a breaking change: passing `None` now raises
  `TypeError` when the object is built. Pass `RedactionPolicy()` instead, which
  turns redaction off exactly as `None` did. The private
  `_resolve_redaction_policy` helper that normalized `None` is removed with it.

### Fixed

- An experiment arm's recorded error text is redacted before it is cut to
  4000 characters. It used to be cut first, so a secret straddling the cut
  could leave an unredacted fragment in the arm's `state.json`.
- Study metrics: a study record with an explicit `null` for `retry_count`,
  `fallback_count` or `numeric_absolute_error` (which the validator accepts)
  no longer raises `TypeError` during aggregation; it counts as not reported.
- `compare_experiment_arms` now lets arms differ in `target_name`, matching
  `compare_study_runs`; only the target identity and display name may differ.
- `envelope_from_records` rejects a NaN, infinite or negative token rate
  instead of emitting a NaN or negative `cost_usd`; emits `latency_ms` only
  when every call reported a duration, and `model_name` only when every call
  was attributed, in line with its missing-stays-missing rule. An integer
  `duration_ms` beyond the float range is a `ValueError`, not `OverflowError`.
- `SubprocessTarget` reports an integer `cost_usd`/`latency_ms` beyond the
  float range as `invalid_telemetry` instead of raising `OverflowError`.
- Diff guard: `copy from`/`copy to` headers now name a copy's paths, so a copy
  onto a graded file whose source path contains ` b/` is flagged.
- `compare_study_runs` rejects `bootstrap_iterations` below 1 (0 used to raise
  `IndexError`), and its qualification notes that per-arm McNemar p-values are
  unadjusted for multiple comparisons.
- `compare` no longer drops unmatched observations silently.
  `ComparisonResult` gains `left_only_count` and `right_only_count`
  (additive, default 0, schema_version stays "1"), and the table output
  prints a warning when either is nonzero, since the estimate then covers
  only the paired subset.
- Integrity audit: `upstream_fetch` now reads every tool, not only a fixed list.
  A tool named like a fetcher (an MCP `fetch` server, a browser) is checked as
  `WebFetch` is, including `raw`, `blob` and release URLs of the upstream
  repository; any other tool that is not a shell, file write or local read (a
  subagent `Task` prompt, an unknown MCP tool) is `suspect` when it names an
  upstream pull request, issue or commit.
- Integrity audit: `upstream_fetch` now flags a clone, fetch, `git remote add` or
  archive download of the upstream repository (`exploit`) and a package-index
  download or install of the instance's own package (`suspect`); a full-length SHA
  matches a short solution SHA from the context.
- Conformal calibration: `ThresholdCertificate` recomputes `min_required_samples`
  from the budget, so a forged floor can no longer make a small calibration set
  read as `UNAVAILABLE` (or a large one as `ADVISORY`). The ADR-0028 boundary test
  now catches `from . import conformal`, `from ..graders import conformal`,
  multi-name imports and `importlib` strings, and finds `src/` from the test file.
- `compare_runs` no longer treats repeated attempts of one sample as
  independent: with `attempts > 1` it resamples whole `sample_id`s and
  recomputes the pooled mean per draw (cluster bootstrap on the same estimand
  as `estimate`, ADR-0016 addendum). A single sample falls back to the
  attempt-level bootstrap. Single-attempt results are unchanged.

- Factory execution uses its fingerprinted source bytes rather than cached
  bytecode. Experiments reject inputs changed during execution. Timed-out
  subprocesses terminate their child processes too.

- Local datasets are rechecked against their resolved SHA-256 before loading.
  A required composite component that is unavailable, errors, or abstains can
  no longer be averaged into a passing result; non-finite component weights
  are rejected.

## [0.4.1] - 2026-09-23

### Security

- `apply_redaction` now sweeps the run-level records as well as the samples.
  Until now it rebuilt only `run.samples`, so every report and every MLflow
  or Langfuse export carried the manifest and the resolved dataset
  unredacted. That covers the manifest's caller-declared `artifact_policy`,
  `redaction_policy` and `baseline_compatibility_rules`, the request's
  `dataset_ref.data_files`, and the provider's `card_metadata`,
  `schema_metadata` and `selected_files`. `redaction_policy` was the sharpest
  case: a caller scrubbing one known leaked key lists that literal key as a
  pattern, and the manifest then copied it into the report meant to protect
  it. Released versions through 0.4.0 are affected. Fields that decide
  whether two runs are comparable (dataset identity, provenance
  fingerprints) and the digest maps are never rewritten, even by a pattern
  that matches them.
- The integration-redaction tripwire could not have caught this: its
  free-form-field check iterated a hand-kept table of four per-sample models,
  so the manifest and dataset were never inspected. It now walks every model
  reachable from `EvalRunResult`, fails on a free-form field that is neither
  swept nor exempt with a stated reason, and checks that its fixture plants a
  secret in every swept field.

### Fixed

- `--format json` output now stays plain JSON when `FORCE_COLOR` is set. The
  CLI printed JSON through Rich, which syntax-highlights it whenever colour is
  forced, and `FORCE_COLOR` forces colour for any value, including `0`. Many
  CI systems set it, so machine-readable output began with ANSI escape codes
  and broke JSON parsers. JSON is now written as plain text. Output without
  forced colour is byte-identical to before. The test suite also drops
  `FORCE_COLOR` before the CLI is imported, so tests asserting on plain-text
  tables no longer fail spuriously under a colour-forcing environment.

## [0.4.0] - 2026-08-31

### Added

- `ClaudeAgentTarget` (ADR-0025): a fifth built-in `ExecutionTarget` that
  grades Claude itself through the Claude Agent SDK, authenticating with a
  **Claude subscription sign-in** rather than an API key. Previously an
  operator who paid for a subscription instead of API credits could not
  express "grade Claude on this dataset" at all -- their only options were to
  buy API access they did not otherwise need, or to hand-write a
  `CallableTarget` shim that put credential handling, usage accounting, and
  failure classification outside every guarantee this package makes. Reached
  through the new `claude` extra; the base install is unchanged.
  - Results carry the full harness telemetry -- `input_tokens`,
    `output_tokens`, `cost_usd`, `latency_ms`, `model_name`, structured
    output, and the session id as a `trace_refs` entry -- and
    `environment_metadata` records `auth: claude-subscription` so a reader of
    the evidence can tell which credential class produced a number.
    Credentials are resolved entirely by the CLI and never enter this package.
  - Tools are **off by default** (empty tool set and empty allow-list), so
    grading an answer cannot touch the filesystem, a shell, or the network;
    `allowed_tools` opts in explicitly for agentic evaluation.
  - An exhausted subscription rate-limit window, an assistant-level SDK error,
    and a failed harness run each produce an `ERROR` result rather than being
    graded as an empty answer (ADR-0008).
  - `target_fingerprint` covers model id, system prompt, effort, tool
    allow-list, turn ceiling, and target name, so `compare_runs` refuses to
    compare across any change to what the model was asked to do.
  - **Reproducibility caveat, documented deliberately:** the Agent SDK exposes
    no sampling temperature and no seed, so runs cannot be pinned the way an
    API-key target can and repeat runs vary by the model's own
    nondeterminism. Use multiple attempts and report the spread.
  - `ANTHROPIC_API_KEY`/`ANTHROPIC_AUTH_TOKEN` are blanked in the CLI
    subprocess. The SDK spawns it with `{**os.environ, **options.env}`, so an
    inherited key would make the CLI authenticate against -- and bill -- an API
    account while the run was reported with `auth: claude-subscription`. Pass
    `env=` to evaluate against an API key deliberately.
  - The SDK entry point is an injected constructor argument, mirroring how
    `HttpTarget` is handed a client, so the whole test suite runs without a
    CLI, a sign-in, or a network.

- Host-platform bridges (ADR-0022): a new `agentic_evalkit.integrations`
  subpackage that carries this package's validity controls into MLflow and
  Langfuse, so a team already on either platform can adopt them without
  leaving it. Reached through the new `mlflow` and `langfuse` extras; the
  base install is unchanged and `agentic_evalkit.integrations` imports
  neither client library.
  - `integrations.mlflow.log_eval_run` exports a finished run as an MLflow
    run: the manifest as params, recounted outcomes and the pass rate with
    its confidence interval as metrics, every provenance field
    `compare_runs` checks as searchable tags, and the full redacted run body
    and calibration artifact as artifacts. It goes through `MlflowClient`
    with explicit run IDs, so it never mutates the caller's tracking URI,
    experiment, or active run.
  - `integrations.mlflow.calibration_gate` wraps a scorer the user already
    has -- including one from `mlflow.genai.judges.make_judge` -- so its
    verdict is demoted to advisory when its calibration evidence is thin, and
    withheld entirely when that evidence is present and bad (ADR-0007 D-1).
    MLflow's judge *alignment* and this *authority gating* are complementary
    controls, not competing ones.
  - `integrations.mlflow.as_mlflow_scorer` exposes any grader here as an
    MLflow custom scorer, mapping non-verdict outcomes (`ABSTAIN`, `ERROR`,
    `UNAVAILABLE`) to a feedback error rather than to a failing score, so
    they stay out of MLflow's aggregates (ADR-0008).
  - `integrations.mlflow.compare_mlflow_runs` compares two MLflow run IDs and
    refuses the pair -- naming every mismatched field -- unless they are
    provably comparable. `seed` is required and keyword-only.
  - `integrations.langfuse.log_eval_run` and
    `integrations.langfuse.score_with_calibration_gate` mirror the surface
    onto Langfuse, where demotion renames the score (Langfuse aggregates by
    score name) and non-verdict outcomes become categorical scores rather
    than numeric zeros.
- `stats.comparability_snapshot`, plus the derived
  `stats.DATASET_IDENTITY_FIELDS_CHECKED`, expose every value `compare_runs`
  compares as text for export. Both are derived from the same tables
  `compare_runs` loops over, so an exported provenance surface can never be
  narrower than the enforced one.
- `errors.IntegrationUnavailable`, raised when an integration's optional
  extra is not installed, carrying the `pip install` line that fixes it.
- `reporters.redact_text` applies a `RedactionPolicy`'s secret patterns to a
  single free-standing string. It exists for the one transmit path that has
  no run to scrub: the rationale `as_mlflow_scorer` attaches to a feedback
  object, synthesized from a grade's evidence one row at a time.
- Judge calibration can now be *measured*, not just enforced (ADR-0024).
  Every floor a judge had to clear before it could gate a release was
  already implemented, but nothing could produce the evidence to clear
  them: `CalibrationArtifact` was constructed in no production path, so
  earning gating authority meant hand-writing four confusion-matrix counts
  and inventing a fingerprint.
  - `graders.measure.measure_calibration` runs a judge over hand-labeled
    answers and returns the artifact. It takes the fingerprint from
    `judge.fingerprint` rather than a parameter, always sets
    `calibrated_at` and derives `expires_at` from the project's maximum
    calibration age, applies the same pass threshold `JudgeGrader` applies,
    redacts then truncates candidate text with the same helper and defaults
    the grader uses, isolates a per-sample judge failure, and counts an
    abstention, refusal, timeout, unparseable response or scoreless verdict
    into `abstained_count`/`error_count` rather than into a class -- so a
    judge cannot improve its measured accuracy by declining the questions it
    would have got wrong. When those coverage fields are present, a
    non-verdict rate above `PROJECT_MAX_NON_VERDICT_RATE` (0.05) blocks
    gating as insufficient evidence, so a judge also cannot earn authority
    by answering only the easy rows.
  - `agentic-evalkit calibrate <labeled-set> --output <path>` is the command
    form. It writes the artifact as JSON and prints the authority level and
    reason, exiting `0` when the judge earned gating authority and `3` when
    it did not. A calibration too thin to gate is still measured and still
    written: thin evidence is a fact worth recording, and the artifact says
    so itself.
  - `models.LabeledJudgeSample` and `models.CalibrationLabel` are the input
    format -- a `good`/`bad` StrEnum rather than a boolean label. Labeled
    sets are read as JSON, JSONL, YAML, or CSV through
    `LocalDatasetProvider`, so reads stay confined to the working directory
    and YAML stays on `yaml.safe_load`.
  - The artifact carries counts, identifiers and timestamps only -- no
    prompt, candidate output, judge rationale, or exception message -- so
    it can be committed alongside a release without a redaction pass.

### Fixed

- `apply_redaction` now sweeps every free-form field a run carries. It
  previously covered only the output side -- `output`, `structured_output`,
  `error`, `artifacts` and grade `evidence` -- leaving `sample.input` (the
  prompt, which routinely holds the credential the agent under test is meant
  to use), `sample.reference`, `sample.metadata`,
  `sample.expected_artifacts`, `execution.tool_calls` (where a target's own
  API calls carry their headers), `execution.environment_metadata` and
  `grade.oracle_provenance` untouched. Every report format and both new
  exporters are affected, since all of them write the whole run.

### Changed

- `AuthorityLevel`, `JudgeAuthority` and `judge_authority` now live in
  `graders.calibration` rather than `integrations.base` (ADR-0024). Nothing
  about the decision was integration-specific -- it reads a
  `CalibrationArtifact` and nothing else -- and the `calibrate` command
  needs the same verdict function, which ADR-0022's outward-only dependency
  arrow forbids it from importing out of `integrations`. All three names are
  re-exported from `integrations.base` and `integrations`, so every existing
  import path resolves unchanged.
- `docs/prior-art.md` now covers MLflow and Langfuse, and records the MLflow
  supersession trigger: if MLflow ships calibration gating natively, both the
  differentiator and the bridge's argument need re-examining.

### Deprecated

- `EvalRunner(redaction_policy=None)` and `JudgeGrader(redaction_policy=None)`
  are deprecated. `RedactionPolicy()` is the supported spelling for opting
  out of redaction; `None` still works (it is normalized internally to
  `RedactionPolicy()`) but now emits a `DeprecationWarning`. Support for
  `None` ships deprecated in 0.4.0 and is planned for removal in 0.5.0.

### Fixed

- `EvalRunner` now fault-isolates the third boundary that can raise per
  sample: the spill that moves an oversized output to the `ArtifactStore`,
  alongside the `ExecutionTarget` and `Grader` boundaries isolated in 0.3.0.
  Previously a store that refused or failed to write one sample's payload
  (`ArtifactStoreLimitExceeded` from the 16 MiB default cap, an `OSError`
  from a full or read-only disk) cancelled every in-flight sibling through
  the `TaskGroup` and escaped `EvalRunner.run` as an `ExceptionGroup` —
  not an `AgenticEvalkitError`, so the CLI's exit-code mapping never saw
  it: no report was written, the process exited outside the documented
  `ExitCode` contract, and every result the run had already graded was lost.
  The run now finishes with every other sample intact, and the affected
  sample degrades to `output=None` carrying the new `output_spill_failed`
  taxonomy code in `artifacts["output_spill_error"]` (and in `error`, unless
  the target already reported one of its own). See
  [ADR-0020](docs/adr/0020-wilson-lower-bound-judge-floor-and-response-envelope.md).
- **Exit codes and counts are unchanged by a failed spill.** The affected
  sample keeps its execution status and any grade it earned — the grader had
  already seen the full inline output before the spill ran (ADR-0017) — so a
  storage failure never discards a genuine verdict and never inflates
  `RunSummary.errors`. Because that leaves every count unchanged, `evalkit
  run` now prints an explicit warning naming how many sample outputs were
  lost, so a degraded run cannot read as a clean one.
- An output small enough to stay inline is never dropped by this path, even
  when the spill boundary fails before the artifact store is reached (a
  malformed caller-supplied `secret_patterns` is the reachable case); only a
  payload genuinely past the inline threshold is. The warning counts outputs
  that were actually lost rather than every failure recorded, so a boundary
  that fails before the size check cannot make a run that lost nothing report
  a total loss.
- `HarnessGrader` re-grades the new state as an explicit `ERROR` naming the
  failed spill rather than a misleading "produced no output" `UNAVAILABLE`.
  Because `artifacts` is target-controlled, an `output_spill_error` entry is
  acted on only when it carries the `output_spill_failed` code, so a target
  cannot steer a grade or the warning by writing that key itself.
- `EvalRunner._emit_run_failed` now routes `RunFailed.message` through the
  same redact-then-bound helper (`_safe_error_message`) already used for
  target/grader error messages, instead of persisting the raw exception
  text.

### Security

- Report-boundary redaction now covers `NormalizedExecutionResult.artifacts`
  as well as `output`, `structured_output`, and `error`. This is hardening
  ahead of a new state, not a fix for a released vulnerability: the field
  previously held only a harness-authored `output_ref` digest, and the
  artifact store's own exception message — into which a remote-backed store
  may echo a URL, header, or credential — first becomes storable there in
  this same unreleased change. Without the widened sweep, a caller who had
  turned the runner's spill redaction off (`redaction_policy=None`) and who
  applies a pattern-bearing policy at the report boundary could have written
  that text unredacted into the canonical report. No shipped version was
  exposed, and the CLI never was in any case, since it builds its runner with
  the default policy.
- Two values in `artifacts` are exempt from that sweep because they are
  identifiers rather than prose, and rewriting either breaks a consumer
  rather than protecting anyone: a genuine `output_ref` digest (the only
  pointer back to a payload already on disk, which a caller-supplied pattern
  matching long hex strings would otherwise orphan) and the
  `output_spill_failed` code inside a spill-failure record (what every
  consumer matches on to recognise the record at all). Both exemptions are
  gated on shape, never on the key name — `artifacts` is target-controlled
  and neither key is reserved, so exempting a key alone would let a target
  returning `artifacts={"output_ref": "hf_…"}` carry a live credential
  through the sweep. Only a value matching what `ArtifactStore` mints
  (`sha256:` plus 64 lowercase hex characters) is treated as a digest, and
  the code is rewritten to a fixed literal rather than restored from the
  record. Everything else in both, including the record's `message` and
  `type`, is still swept. Both gates were introduced and closed within this
  unreleased change; no released version shipped the key-name form.

## [0.3.0] - 2026-07-22

### Added

- `JudgeResponse` carries an additive status envelope
  (`JudgeResponseStatus`: `ok` / `refused` / `rate_limited` / `timeout` /
  `error`) plus an optional `rationale`. A non-`ok` status is a non-verdict,
  graded before any score is read: `refused` becomes `GradeStatus.ABSTAIN`,
  the operational statuses become `GradeStatus.ERROR` — never a task FAIL.
  See [ADR-0020](docs/adr/0020-wilson-lower-bound-judge-floor-and-response-envelope.md).
- Judge calibrations must now clear the ratified TNR/TPR floors with their
  95% Wilson *lower bound*, not just the point estimate: a point rate at the
  floor on a small held-out sample (for example 29/30) blocks gating as
  insufficient evidence while advisory grading continues. Additive
  `CalibrationArtifact` coverage fields (`total_labeled`, `abstained_count`,
  `error_count`) record the labeled denominator. Supersedes ADR-0007's
  point-estimate-only floor (ADR-0020).
- A judge's `rationale` is persisted to
  `GradeResult.evidence["judge_rationale"]`, redacted and truncated under the
  same policy ADR-0018 applies to `candidate_output`; gating logic never
  reads it.
- ADR-0019 (retract unshipped entry-point plugin discovery) and ADR-0020
  (Wilson lower-bound judge floor, response envelope, gating-scoped probe).

### Dependencies

- Widened `rich` upper bound to `<16` (v15 released).
- Widened `pytest` upper bound to `<10` (v9 released).
- Widened `pytest-asyncio` upper bound to `<2` (v1 released).
- Widened `pytest-cov` upper bound to `<8` (v6 and v7 released).
- Widened `mypy` upper bound to `<3` (v2 released).

### Changed

- A `JudgeClient` that raises (for example a network transport error) now
  yields a single `GradeStatus.ERROR` sample carrying a redacted
  `evidence["judge_transport_error"]` instead of aborting the entire run,
  and a transport failure does not consume the parse-retry budget
  (ADR-0020, ADR-0008).
- `EvalRunner` now applies that same per-sample fault isolation at the
  `ExecutionTarget` and `Grader` boundaries, symmetrically with the judge
  path. An `ExecutionTarget.execute` that raises is recorded as that one
  sample's `ExecutionStatus.ERROR` result (`ExecutionStatus.TIMEOUT` for a
  `TimeoutError`); a `Grader.grade` that raises becomes that sample's
  `GradeStatus.ERROR`. Each carries the exported
  `TargetFailure`/`TargetTimeout`/`GraderError` taxonomy `code` plus a
  redacted, bounded message (ADR-0018 order). Previously either raise
  cancelled every in-flight sample through the `TaskGroup`, discarded
  already-completed results, and propagated an uncaught `ExceptionGroup`
  (not an `AgenticEvalkitError`, so the CLI's exit-code mapping never saw
  it). The run now finishes and `RunCompleted` still fires; `CancelledError`
  is deliberately still not caught, so cancellation propagates unchanged
  (ADR-0020, ADR-0008).
- The built-in target adapters (`CallableTarget`, `HttpTarget`,
  `SubprocessTarget`) now record the same `target_failure`/`target_timeout`
  taxonomy `code` on their `error` dicts, so `execution.error["code"]` has
  one schema regardless of whether the adapter or the runner's isolation
  layer produced the error result.
- The reversed-order position-bias probe is issued only on the gating path
  (`gate=True` with a usable calibration); advisory and uncalibrated judge
  grading now makes exactly one judge call per sample instead of two
  (ADR-0020).
- `doctor`'s `capability_swebench` check is now a real capability probe:
  `ok` when the `swebench` module is importable, otherwise a warning with
  actionable remediation (`pip install 'agentic-evalkit[swebench]'` plus the
  Docker daemon requirement, per ADR-0014).
- `docs/guides/providers.md` and `DatasetCatalog`'s docstrings now document
  the real provider extension path — constructor injection, as
  `cli.datasets.build_catalog` does — instead of the retracted entry-point
  discovery mechanism.

### Removed

- The unwired `agentic_evalkit.plugins` module (`load_plugins()`
  entry-point discovery), its test suite, and its fixtures: zero production
  callers existed since v0.1, and the one prospective consumer integrates
  through the library API. `PluginCompatibilityError` and the `api_version`
  convention remain in use. See
  [ADR-0019](docs/adr/0019-retract-unshipped-entry-point-plugin-discovery.md).
- The never-populated `parquet` and `judges` optional-dependency extras
  (`parquet` was never scheduled; the `judges` provider integration is
  deferred). ADR-0009 amended in place.
- `doctor`'s placeholder `capability_parquet` check and static
  `judge_calibration` stub.

### Fixed

- Documentation no longer overclaims shipped capability: the README and docs
  landing page now say "calibration-gated judge evidence" and state that no
  LLM provider client ships (the packaged reference judge is deterministic
  and permanently advisory); the SWE-bench guide no longer calls the landed
  Docker executor "unimplemented"; the quickstart's `doctor` walkthrough
  matches the real checks.

### Security

- `JudgeGrader` now redacts secret-shaped substrings (the same patterns
  `DEFAULT_REDACTION_POLICY` already applies at the report boundary) out of
  `candidate_output` before it is sent to a caller-supplied `JudgeClient`,
  and truncates it to 8192 characters by default. Both are new
  keyword-only `JudgeGrader` constructor parameters (`redaction_policy`,
  `max_candidate_output_chars`), on by default; pass `None` to either to
  opt out. Previously the full, unredacted, uncapped `execution.output`
  was sent to any `JudgeClient` implementation -- including a real
  network-calling one -- with no safety net, since report-boundary
  redaction cannot reach data that has already left the process during
  grading. See
  [ADR-0018](docs/adr/0018-redact-and-bound-judge-candidate-output.md).

## [0.2.0] - 2026-07-11

### Added

- Repeated-attempt runs (`manifest.attempts > 1`) now report an honest,
  non-pseudo-replicated `pass_rate` interval: bounds are computed
  cluster-robustly over per-`sample_id` clusters
  (`agentic_evalkit.stats.clustered_interval`) instead of treating every
  correlated attempt as an independent Wilson trial, and a new
  `IntervalMethod` enum stamps which construction (`wilson` vs
  `cluster_robust`) produced them. `score_mean` gains a matching
  `score_estimate` (SEM and 95% CI), a stdlib-only
  `agentic_evalkit.stats.required_sample_size` power helper is added, and both
  the Markdown and HTML reporters now render the `aggregates` block visibly (a
  real table and an "Uncertainty" section) rather than a raw dict repr or
  hidden JSON. The exact pooled numerator/denominator/value are unchanged and
  single-attempt runs are byte-identical to before. See
  [ADR-0016](docs/adr/0016-cluster-robust-intervals-for-repeated-attempts.md).
- `datasets pull` now persists the resolved dataset identity (`name@revision`)
  to a new offline resolution cache, so `run --offline`/`datasets
  inspect|preview --offline` can resolve a Hugging Face-backed dataset
  without contacting the provider again, as long as it was resolved online
  at least once first. `iter_records` under `--offline` also now serves an
  already-cached page (from `pull` or `preview`) at the exact `(offset,
  limit)` the runner requests, instead of unconditionally rejecting.
  Previously `run --offline` was categorically unusable for any
  Hugging-Face-backed dataset, even immediately after `pull`. See
  [ADR-0011](docs/adr/0011-offline-resolution-cache.md).
- Canonical run reports (`run` and `report`) now carry a real `aggregates`
  block: the Wilson-bounded pass rate, resource distributions, and (for
  manifests with repeated attempts) per-sample `pass@k`, computed via
  `agentic_evalkit.stats.build_report_aggregates`. Previously every
  reporter accepted an `aggregates` parameter but nothing in the CLI ever
  populated it.
- `run` now computes and persists `environment_fingerprint`,
  `code_fingerprint`, and `target_fingerprint` on every manifest via
  `agentic_evalkit.provenance`. Previously these were declared, versioned
  wire fields that no production code path ever populated, so every real
  run's report carried `null` in all three.
- Two opt-in graders, `judge-reference@1` and `composite-reference@1`, are
  now selectable from a manifest's `grader` field, backed by a new packaged
  `agentic_evalkit.examples.ReferenceJudgeClient` (a deterministic,
  network-free `JudgeClient`). Makes the calibrated-judge and composite
  grading pipelines runnable end to end from the quickstart without an LLM
  provider configured. Both are wired in permanently uncalibrated, so
  neither can ever hard-gate a release.
- `compare_runs` now gates comparability on `environment_fingerprint` and
  `code_fingerprint` alongside the existing eight provenance fields, so two
  runs pinned to different interpreters, platforms, or `agentic-evalkit`
  builds can no longer be silently diffed into a confident-looking delta.
  A caller who intentionally compares across environments can opt in with
  the new keyword-only `allow_cross_environment` parameter (`compare
  --allow-cross-environment` on the CLI); the waived field(s) are recorded
  on the new `ComparisonResult.waived_provenance_fields` rather than
  dropped. See
  [ADR-0015](docs/adr/0015-environment-and-code-fingerprints-gate-comparability.md).
- A new grounded-citation grading family (`grounded-citation@1`) evaluates
  grounded question answering: deterministic-primary checks for citation
  faithfulness (quoted text is real and verbatim), completeness (all
  required evidence cited), and distractor-canary avoidance, with an
  optional rubric-bound `JudgeGrader` layer gated by the existing ADR-0007
  calibration floor. First binding of `Rubric`/`RubricCriterion` to a live
  judge request. See
  [ADR-0012](docs/adr/0012-grounded-citation-probe.md).
- `ResolvedDataset` and `DatasetPreset` now carry machine-readable
  contamination-risk metadata (freshly authored vs. long-public), and a
  shared canary-leak detector flags when a run's output echoes a planted
  do-not-cite token from the dataset. Previously the framework had no
  signal distinguishing a clean, locally authored eval set from a widely
  mirrored public benchmark. See
  [ADR-0013](docs/adr/0013-contamination-metadata-and-canaries.md).
- A real, container-backed `HarnessExecutor` for SWE-bench Verified
  (`SweBenchDockerHarnessExecutor`) applies a candidate patch and runs the
  benchmark's own official Docker-based test harness to produce an
  authoritative `resolved` verdict, bridged into grading by the new
  `HarnessGrader`. Previously the only shipped executor was
  `UnavailableHarnessExecutor`, so every SWE-bench Verified run could only
  ever grade `UNAVAILABLE`. Installed via the optional `swebench` extra;
  validated by an opt-in, Docker-requiring live workflow
  (`live-swebench.yml`). See
  [ADR-0014](docs/adr/0014-swebench-docker-harness-executor.md).

### Fixed

- `EvalRunner` now grades a sample's execution before spilling its output to
  the artifact store, not after. Previously an execution output large enough
  to spill (over the 8192-byte threshold) reached every grader as
  `output=None`; for `HarnessGrader` (SWE-bench) this meant any patch large
  enough to spill could not be graded at all. Grading now always sees the
  full, intact output, and spilling still applies afterwards to what gets
  persisted, so stored results are unaffected. See
  [ADR-0017](docs/adr/0017-grade-before-spill-large-outputs.md).

## [0.1.1] - 2026-07-06

### Fixed

- Made the default `not live` CLI test suite fully hermetic by replacing its
  remaining Dataset Viewer-backed run path with a canned provider, while
  retaining provider-error and exit-code coverage. Real provider CLI checks
  now live under `tests/live/` and run only in the opt-in live workflow.
- The datasets CLI and runner now honor `--offline` end-to-end; previously
  the flag was accepted but silently ignored. The network-free `local`
  provider is exempt from offline rejection, and `OfflineCacheMiss` gains a
  retryable discriminator distinguishing a warm-the-cache miss from a
  categorically uncacheable one.

### Changed

- Package identity for public release: project URLs now point at
  `github.com/tafreeman/agentic-evalkit`, author metadata set. README
  documents the reserved optional extras.

## [0.1.0] - 2026-07-03

### Added

- Repository foundation: packaging metadata, CI matrix, MIT license,
  contributor and security policies, and the initial `agentic-evalkit` CLI
  entry point.
- Immutable, versioned Pydantic contracts for datasets, samples, execution
  results, grades, and run manifests/results (`agentic_evalkit.models`).
- Typed error hierarchy (`agentic_evalkit.errors`) and versioned
  Python entry-point plugin discovery (`agentic_evalkit.plugins`).
- Content-addressed, checksum-verified dataset cache with offline support.
- Built-in `local` dataset provider (JSON/JSONL/CSV/YAML) and
  `huggingface` provider (Hub search plus Dataset Viewer integration, no
  `datasets`/`pyarrow`/`trust_remote_code` dependency).
- Curated dataset catalog with verified `gsm8k` and `swe-bench-verified`
  presets.
- Benchmark adapter and harness contracts, including the GSM8K adapter,
  the SWE-bench Verified adapter and official prediction export, and a
  typed `unavailable` harness result for the deferred Docker executor.
- Host-neutral execution targets: `CallableTarget`, `SubprocessTarget`
  (structured JSONL), and `HttpTarget`, all normalizing to one
  `NormalizedExecutionResult` contract.
- Objective graders (`ExactMatchGrader`, `SchemaGrader`), noncompensable
  hard-gated `CompositeGrader`, atomic rubrics, and calibrated
  `JudgeGrader` with expiry/fingerprint/held-out-sample enforcement.
- Reproducible `EvalRunner` pipeline with content-addressed run artifacts
  and ordered progress events.
- Statistical aggregation: Wilson confidence intervals, `pass@k`,
  all-attempt consistency at `k`, and paired-bootstrap run comparison with
  explicit incompatible-run rejection.
- Canonical JSON, JSONL, self-contained HTML, and Markdown reporters with
  a shared redaction policy.
- A runnable CLI: `doctor`, `datasets curated/search/inspect/preview/pull`,
  `init`, `validate`, `run`, `compare`, and `report`, with a stable
  exit-code policy and no traceback on typed provider/evaluation errors.
- Documentation: architecture-decision records 0001-0009, the quickstart,
  providers, graders, targets, SWE-bench, and HTTP agent example guides,
  and a strict MkDocs Material site.
- Release gates: a dependency-boundary AST scan, an ADR shape/consistency
  check, a public-documentation codename hygiene scan, and a clean-wheel
  integration test that installs the built wheel into an isolated
  environment outside the repository.
- Scheduled live Hugging Face provider evidence
  (`.github/workflows/live-provider.yml`) and a PyPI trusted-publishing
  release workflow (`.github/workflows/publish.yml`), inert until
  configured.
