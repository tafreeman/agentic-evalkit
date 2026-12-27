# SWE-bench

!!! warning "Capability claims require a separate validity review"

    Keep this preset for regression checks and harness integration. OpenAI's
    [February 2026 audit](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/)
    found contamination and defective tasks, and its
    [July 2026 audit](https://openai.com/index/separating-signal-from-noise-coding-evaluations/)
    retracted the earlier recommendation to switch to SWE-Bench Pro. An official
    harness result does not resolve those dataset-validity issues. See the dated
    [benchmark validity policy](benchmark-validity.md) before selecting tasks.

`princeton-nlp/SWE-bench_Verified` (config `default`, split `test`) is the
curated `swe-bench-verified` preset, which contains real-world GitHub
issue-resolution tasks. Without Docker or a code checkout you can discover,
preview, project, and export official predictions for it.
Authoritative resolved or unresolved grading needs the optional `swebench`
capability, so install `agentic-evalkit[swebench]` and run a reachable Docker
daemon (see below).

## What works without extras

```bash
agentic-evalkit datasets inspect hf:princeton-nlp/SWE-bench_Verified
agentic-evalkit datasets preview hf:princeton-nlp/SWE-bench_Verified --config default --split test --limit 3
agentic-evalkit init --preset swe-bench-verified --output swebench.yaml
```

These use the same `huggingface` provider as GSM8K and need no extra
installation.

## The adapter projects rows; it does not execute them

`SweBenchVerifiedAdapter.prepare()` projects one raw dataset row into a typed
`EvalSample`, preserving:

- the issue text (`problem_statement`) and target repository (`repo`);
- the base commit the fix must apply against (`base_commit`);
- the test patch and the parsed `FAIL_TO_PASS` and `PASS_TO_PASS` test-name
  lists, accepted as either a JSON-encoded string or a native array because
  upstream sources encode these fields differently.

This is offline row projection, so it never checks out the repository, applies
a patch, or executes code.

## Export official predictions

Once your system under test has produced a patch for a sample, export it in the
official SWE-bench prediction shape:

```python
from agentic_evalkit.benchmarks.swebench import SweBenchVerifiedAdapter

adapter = SweBenchVerifiedAdapter()
sample = adapter.prepare(source_record)
prediction = adapter.export_prediction(sample, my_patch_diff)
# {"instance_id": "...", "model_name_or_path": "agentic-evalkit-target", "model_patch": "..."}
```

`export_prediction` returns only the three official keys (`instance_id`,
`model_name_or_path`, `model_patch`), with no adapter or framework metadata, so
the real SWE-bench harness or a leaderboard submission can consume it directly.
Pass your own `model_name_or_path` for a real submission, because it defaults
to `"agentic-evalkit-target"` for local smoke testing.

## Missing grading capability returns `unavailable`, not a substitute score

SWE-bench "resolved" is a specific, authoritative claim. It means that the
official test suite, run in an isolated environment against the patched
repository, reports that the designated `FAIL_TO_PASS` tests now pass and that
the `PASS_TO_PASS` tests still pass. No similarity scoring, LLM judging, or
heuristic patch inspection can honestly make that claim. The design says:
*"Generic rubric or similarity scoring must never be labeled
`SWE-bench resolved`."*

So the harness boundary is explicit and typed wherever a capability may be
missing. `UnavailableHarnessExecutor` (`agentic_evalkit.benchmarks.harness`) is
the zero-extra fallback. It always returns a typed `unavailable`
`HarnessResult` that names the missing capability, never a fabricated
pass/fail:

```python
from agentic_evalkit.benchmarks.harness import UnavailableHarnessExecutor

executor = UnavailableHarnessExecutor("install agentic-evalkit[swebench]")
result = await executor.execute(harness_request)
assert result.status == "unavailable"
assert "agentic-evalkit[swebench]" in result.message
```

The `swe-bench-verified` preset's `readiness` is `prediction_export`, not
`runnable`, because the last authoritative step depends on the `swebench` extra
and a reachable Docker daemon, and neither is present by default.

## Authoritative grading: the Docker executor

The grader this preset registers, `swebench-harness@1`, does not use that
generic fallback. It uses `SweBenchDockerHarnessExecutor`
([ADR-0014](../adr/0014-swebench-docker-harness-executor.md)), which applies
the same discipline through its own preflight check: a missing capability still
returns a typed `unavailable`, and a present one earns a real `resolved`
verdict. Install the extra and point a manifest at the SWE-bench pair:

```bash
uv pip install "agentic-evalkit[swebench]"   # pulls swebench + the docker SDK
```

```yaml
# eval.yaml
adapter: swebench-verified@1
grader: swebench-harness@1
```

Your target must return its fix as a unified diff under the `model_patch` or
`patch` key of its output.

With the extra installed and a reachable Docker daemon, `swebench-harness@1`
runs the official harness for each instance and grades the real `resolved`
verdict: `resolved=True` is a hard-gated `pass`, and `resolved=False` is a
hard-gated `fail`. Without the extra or a daemon, the grade is a typed
`unavailable` (never a substitute score) and the run still completes, because
an unavailable capability is not a task failure.

The executor:

- drives the official `swebench` package instead of reimplementing patch
  application or test execution;
- reports infrastructure failures (image pull, timeout, resource exhaustion, a
  malformed report) as `HarnessStatus.ERROR` with `resolved=None`, distinct
  from a genuine unresolved verdict and never a fabricated pass;
- leaves the public `HarnessRequest` and `HarnessResult` contracts unchanged.

The gold-patch and invalid-patch fidelity check (design §7.1) runs weekly and
on demand in `.github/workflows/live-swebench.yml`. It is the only CI that
installs the extra and needs Docker; `ci.yml` stays Docker-free.

See [ADR-0005](../adr/0005-benchmark-adapters-and-harnesses.md) for the
adapter/harness separation.
