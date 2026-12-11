# Adding calibration gating to MLflow judge alignment

MLflow can make your LLM judge agree with human reviewers more often. It cannot
stop that judge from blocking a release it has not earned the authority to block. This guide shows you how to apply both controls
simultaneously without leaving MLflow. A corresponding bridge exists for
Langfuse, and the MLflow examples are presented first.

```bash
pip install 'agentic-evalkit[mlflow]'      # or [langfuse], or both
```

## Alignment and gating are different controls

|  | Judge **alignment** (MLflow) | Judge **authority gating** (here) |
|---|---|---|
| Question it answers | "Does this judge agree with our humans?" | "Have we *proved* it does?" |
| Mechanism | SIMBA optimizer over ≥10 human-labeled traces | Calibration floors: TNR ≥ 0.95, TPR ≥ 0.85, 95% Wilson lower bound, ≤ 90 days old |
| What it changes | The judge's prompt | What the judge's verdict is permitted to decide |
| Failure it prevents | A judge that is wrong too often | A judge whose accuracy nobody measured deciding a release |

Alignment improves the quality of an evaluation signal, whereas gating constrains
the decisions that signal is permitted to make. Neither control replaces the
other, and applying both is better than applying either one. Align the judge so
that it is correct more often, and gate it so that its authority never exceeds
its demonstrated accuracy.

## Gate a judge you already have

You can apply the calibration gate by wrapping any existing MLflow scorer,
including a judge created with `make_judge`:

```python
from mlflow.genai.judges import make_judge
from agentic_evalkit.integrations.mlflow import calibration_gate
from agentic_evalkit.graders.calibration import CalibrationArtifact

judge = make_judge(
    name="faithfulness",
    instructions="Is the answer supported by the retrieved context?",
    model="openai:/gpt-4o",
)

gated = calibration_gate(judge, calibration=my_calibration_artifact)

mlflow.genai.evaluate(data=eval_dataset, scorers=[gated])
```

The behavior of `gated` depends on the available calibration evidence:

- **Full calibration** (every minimum requirement satisfied, evidence
  unexpired): the verdict passes through unmodified, tagged
  `evalkit_authority=gating`.
- **Insufficient evidence** (no artifact yet, no `calibrated_at`, too few
  held-out labels, or a Wilson lower bound short of the required minimum): the
  verdict is still delivered, tagged `evalkit_authority=advisory` along with the
  reason. Nothing is suppressed. The judge may well be correct, but you have
  not yet demonstrated it, so a release gate can disregard advisory results while
  a human reviewer still reads them.
- **Present and unfavorable evidence** (expired, or a measured TNR/TPR below the
  required minimum on a sufficient sample): the verdict is *withheld*. The
  feedback carries an error instead of a value, which excludes it from every
  aggregate that MLflow computes. The wrapped judge is not invoked at all, so a
  judge known to be unreliable incurs no per-row cost.

The important distinction is between **absent** evidence and **unfavorable**
evidence. A judge that nobody has measured is unproven, not disproven.
Suppressing it would eliminate your entire existing evaluation signal on the day
you adopt the gate.

You can then implement a release gate that evaluates the authority metadata:

```python
for assessment in result.assessments:
    if assessment.metadata.get("evalkit_can_gate") == "true" and assessment.value is False:
        raise SystemExit("blocked by a judge entitled to block")
```

## Send a whole evaluation run to MLflow

If you execute evaluations with this package's `EvalRunner`, you can export the
resulting run to an MLflow tracking server:

```python
from agentic_evalkit.integrations.mlflow import log_eval_run

mlflow_run_id = log_eval_run(
    result,
    tracking_uri="http://mlflow.internal:5000",
    experiment="agent-regression",
    calibration=my_calibration_artifact,
)
```

The tracking server receives the following information:

- **Params:** the manifest configuration (adapter, grader, target, dataset id,
  revision, config and split, sampling seed and temperature, selection window).
- **Metrics:** outcome counts recalculated from the individual samples, together
  with the pass rate *and its confidence interval*. Every operational outcome has
  a separate counter, so a harness that crashed on ten samples is never reported
  as a system that answered ten questions incorrectly.
- **Tags:** every provenance field that `compare_runs` verifies, namespaced
  under `evalkit.provenance.*` so that MLflow's run search can filter on them,
  along with the judge's authority level.
- **Artifacts:** the complete run body at `evalkit/run.json` and the calibration
  record at `evalkit/calibration.json`.

You should also understand three behaviors of the export:

- **Secrets are redacted before anything is transmitted.** Redaction executes
  once, during export, using `DEFAULT_REDACTION_POLICY`. The reporters behave
  differently and apply only the policy you supply, because a report file remains
  on your local disk whereas an export does not. Pass
  `redaction_policy=RedactionPolicy()` to disable redaction deliberately.
- **Your MLflow configuration remains unchanged.** The export uses
  `MlflowClient` with explicit run identifiers and never calls
  `mlflow.set_experiment` or `mlflow.start_run`. You can therefore invoke it
  inside your own `with mlflow.start_run()` block, where it creates a sibling run
  and leaves yours active.
- **Absent measurements are omitted, not recorded as zero.** If no sample
  recorded latency or cost, those metrics do not exist on the run, because a
  `0.0` would introduce a fabricated observation into someone's chart.

## Compare two runs, or be told why you cannot

```python
from agentic_evalkit.integrations.mlflow import compare_mlflow_runs

result = compare_mlflow_runs(baseline_run_id, candidate_run_id, seed=1234)
print(result.estimate, result.lower_percentile, result.upper_percentile)
```

The function produces one of two outcomes, either a statistical comparison or a
refusal that enumerates every provenance mismatch:

```text
IncompatibleRuns: MLflow runs 'a1b2' and 'c3d4' are not comparable:
  adapter differs: 'gsm8k@1' != 'gsm8k@2';
  sampling seed differs: 7 != 99
```

There is no mode that reports a difference with a caveat, because a caveat does
not survive being copied into a slide. `seed` is a required keyword-only argument
for the same reason. A comparison read from a shared tracking server is the one
most likely to be quoted later.

The function also refuses any run that this package did not export, because such
a run has no manifest or provenance that could support a comparability claim.

## Use an evalkit grader as an MLflow scorer

You can also incorporate a grader from this package into an evaluation that you
already execute in MLflow:

```python
from agentic_evalkit.graders.exact import ExactMatchGrader
from agentic_evalkit.integrations.mlflow import as_mlflow_scorer

scorer = as_mlflow_scorer(
    ExactMatchGrader(name="exact@1", extractor=lambda out: str(out["answer"])),
    name="evk_exact",
)

mlflow.genai.evaluate(data=eval_dataset, scorers=[scorer])
```

The adapter converts `PASS` to `True`, and both `FAIL` and `PARTIAL` to `False`.
`ABSTAIN`, `ERROR`, and `UNAVAILABLE` become a feedback *error*, never `False`,
because none of them indicates that the system under test answered incorrectly.
MLflow excludes errors from the aggregate instead of averaging them in as
failures.

## The same surface on Langfuse

```python
from langfuse import Langfuse
from agentic_evalkit.integrations.langfuse import log_eval_run, score_with_calibration_gate

client = Langfuse()

trace_id = log_eval_run(result, client=client, calibration=my_calibration_artifact)

score_with_calibration_gate(
    client,
    name="faithfulness",
    value=0.9,
    calibration=my_calibration_artifact,
    trace_id=trace_id,
)
```

Each run is represented as one root observation whose metadata carries the
manifest, provenance, recalculated summary, and complete run body, with one child
observation and score for every sample. Langfuse aggregates scores by name, which
determines the following three behaviors:

- **Demotion renames the score.** A gating judge writes to `faithfulness`, an
  advisory judge writes to `faithfulness.advisory`, and a judge proven unreliable
  writes no numeric score, only a categorical `faithfulness.unavailable`. Writing
  an advisory value under the gating name would alter the aggregate before anyone
  had read the metadata explaining why it should not.
- **Non-verdicts never become `0.0`.** A sample that encountered an error before
  grading, or a grader that abstained, is recorded as a categorical
  `evalkit.grade_status`, which cannot be averaged into your dashboard.
- **There is deliberately no `compare_langfuse_runs`.** Langfuse has no artifact
  store, so the complete run body cannot be retrieved as it can from MLflow.
  Reconstructing it from trace metadata would present inference as measurement.
  Export both runs and compare the `EvalRunResult` objects directly with
  `agentic_evalkit.stats.compare_runs`.

## What this does not do

- It does not improve any judge's accuracy, which is the purpose of alignment.
- It does not replace MLflow or Langfuse, and it provides no user interface,
  trace store, registry, or gateway.
- Gating is only as reliable as the calibration artifact. This package enforces
  the minimum requirements, but it does not collect your human labels.
- The Langfuse bridge is tested against the client protocol it declares, not a
  live server, whereas the MLflow bridge is tested against a real local MLflow
  store.

[ADR-0022](../adr/0022-host-platform-integration-boundary.md) documents the
design decisions behind the bridges, including why the redaction default here
differs from that of the reporters.
