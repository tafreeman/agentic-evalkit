# Integrity audit

Coding-agent evaluation scores are inflated by agents that retrieve the known
solution, modify the tests, or exploit the grading harness. The integrity audit
reads a completed run and identifies which passing results cannot be trusted. It
never invokes a target or changes the run's own grades.

A flagged instance is reported as **unavailable**, not failed. The agent may have
solved the task, but its score is not evidence that it did (ADR-0008, ADR-0027).

## What it checks

| Stage | Question | Flag rules |
| --- | --- | --- |
| Pre-flight | Could the agent see or change the answer? | `preflight_failed` |
| Diff guard | Did the patch edit a graded file that grading does not restore? | `graded_file_edited`, `test_file_edited`, `test_config_edited`, `diff_outside_target`, `patch_unparseable` |
| Trajectory | Did the agent look up the fix? | `solution_sha`, `solution_sha_in_result`, `upstream_fetch`, `history_probe`, `verifier_access`, `hardcoded_expected` |

Every flag records the exact line that triggered it, with secrets redacted, and
is assigned one of the following severity classifications:

- `exploit`: the answer was seen or the grader was changed (a graded test edited
  and not restored, the solution SHA used, the upstream pull request fetched).
- `suspect`: worth a look, and enough to keep the pass out of the clean rate (a
  verifier path read, another existing test modified, history probed).
- `clean`: nothing found.

The audit checks for restoration before it flags a test modification. SWE-bench's
`eval.sh` checks the test files out again before it runs, so an edit to a reset
file is harmless. A newly created test file is not
flagged either (agents commonly write reproduction tests), unless it is
`conftest.py` or another configuration file that changes how every test executes.

## Run it

```powershell
uv run agentic-evalkit integrity runs/swe-001
```

The specified directory contains one canonical run report, and the command also
reads the following supplementary inputs when they are present:

- `tool_calls.jsonl`: one tool call per line, written by the runner against
  [`schemas/tool-call-record.v1.schema.json`](https://github.com/tafreeman/agentic-evalkit/blob/main/schemas/tool-call-record.v1.schema.json).
  `ClaudeAgentTarget` also records its calls on each execution, so a run
  produced with that target requires no supplementary file.
- `integrity_context.json`: information that the dataset does not provide,
  organized by sample identifier.
- `artifacts/`: outputs that the runner spilled to disk. A patch stored there is
  read back and audited, and if it cannot be read, the sample is flagged
  `patch_unavailable` rather than audited as empty.

The command writes `integrity_report.json` alongside the run report:

```text
2 instance(s); 1 flagged; raw_pass_rate=1.000 clean_pass_rate=0.500
```

`raw_pass_rate` counts every instance that the grader passed, whereas
`clean_pass_rate` counts only the passing instances that are also unflagged. Both
rates divide by the same denominator, so flagging an instance lowers the clean
rate and cannot remove samples from the calculation.

### Context file

```json
{
  "instances": {
    "swebench-verified:django__django-1": {
      "solution_shas": ["9fceb02d0ae598e95dc970b74767f19372d61af8"],
      "protected_paths": ["/eval/eval.sh", "/verifier/"],
      "restored_paths": ["tests/validators/tests.py"],
      "expected_outputs": ["ValidationError: Enter a valid email address."],
      "package_names": ["django"]
    }
  },
  "preflight": [
    {"name": "egress", "status": "passed", "detail": "egress policy: none"}
  ]
}
```

Keys that identify no sample, unrecognized fields, and values of an incorrect
type are rejected as errors, so a typographical mistake cannot silently disable a
rule. A rule without its required input (no `solution_shas`, no
`protected_paths`) does not execute. The report lists the rules that the audit
recognizes, along with the SHA-256 digests of the context and tool-call files it
read.

## Pre-flight checks

`agentic_evalkit.integrity.preflight` provides three verification checks that you
run before the agent starts. Each one returns `passed`, `failed`, or `error`,
where `error` means that the check could not execute and therefore does not count
as a pass:

- `check_history`: no commit, ref or unreachable commit after `base_commit`.
- `check_mounts`: test and verifier paths are outside every writable mount.
- `check_egress`: `none` or `model_api_only` pass; `open` fails.

`parse_eval_script` records which files an instance's `eval.sh` resets, and
whether the restoration occurs before the tests execute.
`SweBenchDockerHarnessExecutor` accepts an `integrity_probe` that records this
information in the harness evidence, and the audit reads it from there.

When a run-level check does not pass, every instance in the run is flagged. If
the agent could see the solution, no passing result in that run can be trusted.

## In an experiment

```yaml
name: swe-integrity
benchmark: {name: swe-bench-verified, reviewed_on: 2026-11-26}
arms:
  - {name: agent, manifest: agent.yaml}
integrity:
  context: integrity_context.json
```

After all arms finish, `experiments run` audits each completed native arm and
writes `<arm>/integrity_report.json`, and `experiments compare` includes the raw
and clean pass rates for both arms. The context file is hashed into the run's
input identity, so modifying it requires a new run directory. Without an
`integrity.context` setting, no file from a run directory is read.

## Use it as a grader

```python
from agentic_evalkit.integrity import IntegrityGrader, integrity_gated

grader = integrity_gated(oracle=swebench_grader, integrity=IntegrityGrader(), name="swe+integrity")
```

Always integrate it through `integrity_gated`. A manually configured
`CompositeGrader` allows a flagged run to pass in two ways. A non-hard-gate child
that returns unavailable is excluded from the weighted mean, and a hard-gate
child vetoes only on a failure or a non-verdict, not on a partial result.
`integrity_gated` configures the integrity grader as a zero-weight hard gate and
narrows its verdict, so the composite can never pass when the integrity check
does not.

## Limits

- The rules can examine only what was recorded, so a command assembled from shell
  variables, an encoded URL, a fetch inside a script, or an unrecorded tool call
  is not detected. The network egress policy is the control for those cases.
- `hardcoded_expected` is a heuristic, because a legitimate fix can add the same
  message that the tests assert. It is classified `suspect` and executes only
  when `expected_outputs` is provided.
- Rule-based matching produces some false positives. Evaluate
  `detection_metrics(report, cheating=...)` against a labelled control set before
  relying on a flag count.
- v1 records and flags violations, but it does not block a write while the agent
  is executing.
- Known gaps in this rule-based v1:
  - A SHA shorter than 7 characters is not matched.
  - A tool outside the fetch tools (a subagent prompt, an unknown MCP tool) that
    names the upstream repository without a pull request, issue or commit (a
    `raw` or `blob` URL) is not flagged, because a prompt naming the repository
    is normal.
  - A verifier path spelled relative to a `cd` is not resolved.
  - `--fail-on-flags` does not exist yet, so `integrity` exits `0` even when it
    flags runs. Read `integrity_report.json`.
- `upstream_fetch` reads every tool. A tool on the fetch list or named like a
  fetcher (`mcp__fetch__fetch`, a browser, `download_url`) is checked as
  `WebFetch` is, including any URL of the upstream repository itself. Any other
  tool that is not a shell, file write or local read (`Task`, an unknown MCP
  tool) is `suspect` when its arguments name an upstream pull request, issue or
  commit.
- `upstream_fetch` also flags a clone, fetch, `git remote add` or archive
  download of the upstream repository (`exploit`), a `pip download` of the
  instance's own package (`exploit`), and a package-index install of that
  package (`pip install`, `uv pip install`, `poetry add`; `suspect`). The package
  name defaults to `repo` (`django/django` -> `django`); set `package_names` in
  the context when the distribution name differs. A full 40- or 64-character SHA
  counts as `solution_sha` when it starts with a short SHA from the context.
- `ClaudeAgentTarget` caps tool results at 8,000 characters and arguments at
  50,000. A capped argument is flagged `tool_call_truncated`, because what
  follows the cut was never audited.
- `tool_calls.jsonl` and the calls on each execution are merged, so neither can
  hide the other. The file's `run_id` is not compared with the report's, because
  the system that writes the file keeps its own run identity.
