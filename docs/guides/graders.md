# Graders

`agentic-evalkit` grades with the strongest valid evidence available, in this
order:

1. authoritative benchmark verifier or state transition;
2. executable tests;
3. schema, type, or format validation;
4. exact or normalized comparison that always gives the same answer for the
   same input;
5. documented domain metric;
6. calibrated model judge;
7. human review.

Under this policy a model judge is not the first check for anything an
objective grader can decide, and a hard gate in a `CompositeGrader` keeps a
judge score from averaging away an objective requirement.

## Objective graders

### `ExactMatchGrader`

`ExactMatchGrader` compares a normalized candidate value against a normalized
reference. It applies Unicode normalization, optional case folding, whitespace
normalization, and numeric canonicalization (so `"5"`, `"5.0"`, and
`"5,000"`-style separators can compare equal where appropriate). An injected
extractor function pulls the comparable value out of the target's raw output.

```python
from agentic_evalkit.graders.exact import ExactMatchGrader

def extract_answer(output: dict) -> str:
    return str(output.get("answer", ""))

grader = ExactMatchGrader(name="normalized-exact@1", extractor=extract_answer)
```

This grader backs the curated `gsm8k` preset (`normalized-exact@1`), paired
with `extract_final_answer` from the GSM8K adapter, which parses the text after
the dataset's `####` marker in the reference answer.

### `SchemaGrader`

`SchemaGrader` validates `NormalizedExecutionResult.output` against a supplied
Pydantic `TypeAdapter`. Use it when "did the system return a well-formed
response" is itself an objective, repeatable check, as the [HTTP agent
example](http-agent-example.md) does.

### Assertions in a manifest

Use `assertions@1` to check an output against several rules without writing
Python. Each assertion becomes one component of a `CompositeGrader`:

```yaml
grader: assertions@1
grader_config:
  output_path: [answer]
  assertions:
    - type: is_json
      hard_gate: true
    - type: json_schema
      hard_gate: true
      schema:
        type: object
        required: [status]
    - type: contains_any
      values: [approved, rejected]
      weight: 2
```

The types are `exact`, `iexact`, `contains`, `icontains`, `contains_all`,
`contains_any`, `starts_with`, `regex`, `is_json` and `json_schema`. Leave out
`value` or `pattern` to compare with the sample's reference instead. A sample
with no reference abstains, and an output without the `output_path` key is
unavailable, not a failure.

Mark at least one assertion `hard_gate: true` if you use `--min-pass-rate` or
`--max-failures`, because a composite with no hard gate can't fail a build. A
`$ref` in a schema has to point inside the same schema. The grader never fetches
one.

For a single check against the reference, name a built-in directly:
`contains@1`, `icontains@1`, `regex@1`, `is-json@1`, or `normalized-exact-ci@1`,
which ignores case. They read the `answer` key.

## Composite graders and hard gates

`CompositeGrader` runs several component graders, keeps every child result,
and computes the weighted mean over the *available* numeric sub-scores. A
missing, abstained, or unavailable component score is left out of the mean,
never treated as zero. If any component marked `hard_gate=True` fails, the
composite is `FAIL` regardless of the other scores:

```python
from agentic_evalkit.graders.composite import CompositeGrader, WeightedGrader

grader = CompositeGrader(
    name="quality@1",
    graders=(
        WeightedGrader(schema_check, weight=0.2, hard_gate=True),
        WeightedGrader(style_judge, weight=0.8, hard_gate=False),
    ),
)
```

If `schema_check` fails, the composite is `FAIL` with `hard_gate=True` even if
`style_judge` scored perfectly, because a hard gate is noncompensable. If a
component raises, its result is recorded as `ERROR`, not a silent zero, and the
composite's evidence shows every child's status, score, weight, and gate flag.

## Rubrics

`Rubric` and `RubricCriterion` express criteria from atomic to holistic, and
every criterion has a stable ID, a binary or bounded scale, an evidence
requirement, a weight, and a hard-gate flag. Construction rejects duplicate
criterion IDs, negative weights, broad criteria with no evidence requirement,
and rubrics whose weights sum to zero. Broad, whole-response scores stay
advisory: they cannot substitute for an authoritative or executable check.

## Calibrated judges

A model judge can gate a release only after it passes a versioned calibration
check. Before `JudgeGrader` sets `hard_gate=True` on a result, it verifies
that:

- the live judge's `fingerprint` matches the calibration's `judge_fingerprint`
  exactly (a different model or prompt invalidates the calibration);
- the calibration has not expired (`expires_at` is in the future) and was
  calibrated within the last 90 days (`calibrated_at`);
- the held-out calibration has at least 30 positive and 30 negative labels;
- both TPR (true positive rate) and TNR (true negative rate) meet the
  calibration's threshold and the project floor of TNR ≥ 0.95 and TPR ≥ 0.85,
  and the 95% Wilson lower bound of each (a conservative estimate that accounts
  for sample size) also clears that floor, so a high rate measured on few
  samples cannot gate;
- when coverage counts are present, the non-verdict rate
  (`(abstained + errored) / total_labeled`) is at most 0.05, so a judge that
  only answers the easy rows cannot earn gating authority on the rest;
- a reversed-order ("position-bias") probe agrees with the primary verdict;
- the judge returns a parseable, non-abstained structured response (parse
  failures retry at most twice, so three attempts in total).

Do not write calibration counts by hand. `measure_calibration` runs the judge
over answers a human has already labeled and takes the fingerprint from the
judge itself, so an artifact cannot describe a judge other than the one
measured. Candidate text is redacted and truncated with the same defaults
`JudgeGrader` uses, so the measurement matches what the live grader forwards:

```python
from agentic_evalkit.graders.judge import JudgeGrader
from agentic_evalkit.graders.measure import measure_calibration
from agentic_evalkit.models import CalibrationLabel, LabeledJudgeSample

labeled = (
    LabeledJudgeSample(
        sample_id="q-001",
        prompt="What is 6 × 7?",
        candidate_output="The answer is 42.",
        reference="42",
        label=CalibrationLabel.GOOD,
    ),
    ...,
)
calibration = await measure_calibration(
    my_judge_client, labeled, calibration_id="cal-2026-08"
)
grader = JudgeGrader(my_judge_client, calibration=calibration, gate=True)
```

`calibrate` is the command-line form of the same call; see the
[CLI reference](cli-reference.md#calibrate-a-judge). Either way the artifact is
dated, and `expires_at` is derived from the 90-day maximum age. A sample the
judge abstained on or errored on is counted separately, not folded into a
class, so a judge cannot improve its measured accuracy by declining questions
it would get wrong. Those counts feed the coverage floor above.

One function, `judge_authority`, decides whether a result may gate, and it
reads every floor off the artifact:

```python
from agentic_evalkit.graders.calibration import judge_authority

authority = judge_authority(calibration, judge_fingerprint=my_judge_client.fingerprint)
print(authority.level, authority.reason)
```

Calibration failures demote a result in two tiers, and the specific reason is
always recorded in `evidence["reason"]`:

- Bad evidence makes the result `UNAVAILABLE`. An expired calibration, or one
  whose held-out TNR or TPR is below the project floor, is unusable, so the
  result carries no score and cannot be mistaken for a verdict.
- Missing or thin evidence makes the result advisory. An uncalibrated judge,
  an undated or stale (older than 90 days) calibration, too few held-out
  samples, a Wilson lower bound below the floor, a non-verdict rate above 0.05,
  a fingerprint mismatch, or a position-bias disagreement still yields an
  advisory score, but `hard_gate` stays `False`.

Either way, the grader never turns a calibration failure into a task failure
or a false pass.

## Abstention and error semantics

Every `GradeResult` has one of six statuses: `pass`, `fail`, `partial`,
`error`, `abstain`, or `unavailable`. They stay distinct on purpose:

- `error`: the grader itself could not produce a verdict (a bug, a malformed
  judge response after retries, an exception in a component grader). This is
  an infrastructure problem, not evidence the system under test did something
  wrong.
- `abstain`: the grader explicitly declined to render a verdict, for example
  because a judge could not confidently judge this case.
- `unavailable`: the check that would give an authoritative verdict is missing
  or unusable: a harness capability that is not installed or configured, a
  judge calibration that is expired or below the floor, or a composite with no
  definitive component.

None of these three is ever collapsed into `fail`. A report that conflates "the
system failed" with "we could not check" would misrepresent both the system
under test and the evaluation's own reliability. The [quickstart](quickstart.md)
shows how these statuses roll up into a run's separated outcome counts.

See [ADR-0007](../adr/0007-objective-first-grading.md) for the full
objective-first and calibration policy.
