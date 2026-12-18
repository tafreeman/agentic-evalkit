"""Paired target-treatment comparison for arms of one frozen experiment."""

from __future__ import annotations

from typing import TYPE_CHECKING

from agentic_evalkit.errors import IncompatibleRuns
from agentic_evalkit.models import ExecutionStatus, GradeStatus
from agentic_evalkit.stats.paired import (
    AttemptPair,
    bootstrap_interval,
    index_run,
    manifests_match,
    mcnemar_exact_p,
    paired_attempts,
)

if TYPE_CHECKING:
    from agentic_evalkit.models import EvalRunResult, SampleResult


def _definitive(row: SampleResult) -> bool:
    return (
        row.execution.status is ExecutionStatus.COMPLETED
        and row.grade is not None
        and row.grade.status in (GradeStatus.PASS, GradeStatus.FAIL)
    )


def _passed(row: SampleResult) -> bool:
    return row.grade is not None and row.grade.status is GradeStatus.PASS


def _comparable_indexes(
    left: EvalRunResult, right: EvalRunResult
) -> tuple[dict[tuple[str, int], SampleResult], dict[tuple[str, int], SampleResult]]:
    """Index both arms, raising unless they differ only in target identity."""
    for field in ("environment_fingerprint", "code_fingerprint", "target_fingerprint"):
        if getattr(left.manifest, field) is None or getattr(right.manifest, field) is None:
            raise IncompatibleRuns(message=f"missing {field} provenance")
    if not manifests_match(left, right):
        raise IncompatibleRuns(
            message="arms differ in dataset, sampling, grader, or other non-target configuration"
        )
    if left.resolved_dataset != right.resolved_dataset:
        raise IncompatibleRuns(message="arms used different resolved datasets")
    a, b = index_run(left), index_run(right)
    if set(a) != set(b):
        raise IncompatibleRuns(message="arms do not contain the same sample-attempt identities")
    return a, b


def _instance_outcome(identifier: str, pairs: list[AttemptPair]) -> tuple[bool, bool] | None:
    """All-attempts success on each side, or ``None`` when any attempt is not definitive.

    Every pair is still checked for matching sample content, so a mismatch
    raises even on an instance that would be excluded.
    """
    valid = True
    passes_a, passes_b = [], []
    for row_a, row_b in pairs:
        if row_a is None or row_b is None:
            valid = False
            continue
        if row_a.sample != row_b.sample:
            raise IncompatibleRuns(message=f"sample content differs for {identifier}")
        if not (_definitive(row_a) and _definitive(row_b)):
            valid = False
        passes_a.append(_passed(row_a))
        passes_b.append(_passed(row_b))
    return (all(passes_a), all(passes_b)) if valid else None


def compare_experiment_arms(
    left: EvalRunResult, right: EvalRunResult, *, names: tuple[str, str]
) -> dict[str, object]:
    """Only the target identity and display name may differ; all other inputs must match.

    Repeated attempts are aggregated within each instance using all-attempts
    success, so correlated attempts are never counted as independent pairs.

    The McNemar p-value covers this one pair. A caller that compares several
    arms against one baseline gets one unadjusted p-value per call and must
    correct for the number of comparisons itself (for example with Holm).
    """
    a, b = _comparable_indexes(left, right)
    outcomes: list[tuple[bool, bool]] = []
    excluded_instances = 0
    for identifier, pairs in paired_attempts(a, b, left.manifest.attempts):
        outcome = _instance_outcome(identifier, pairs)
        if outcome is None:
            excluded_instances += 1
        else:
            outcomes.append(outcome)
    n = len(outcomes)
    if n == 0:
        raise IncompatibleRuns(message="no paired instances with definitive grades in both arms")
    a_only = sum(a_pass and not b_pass for a_pass, b_pass in outcomes)
    b_only = sum(b_pass and not a_pass for a_pass, b_pass in outcomes)
    deltas = [int(b_pass) - int(a_pass) for a_pass, b_pass in outcomes]
    return {
        "arms": names,
        "treatment": "target",
        "metric": "all-attempts success per instance",
        "paired_instances": n,
        "excluded_instances": excluded_instances,
        "attempts_per_instance": left.manifest.attempts,
        "left_pass_rate": sum(a for a, _ in outcomes) / n,
        "right_pass_rate": sum(b for _, b in outcomes) / n,
        "delta_right_minus_left": sum(deltas) / n,
        "bootstrap_95_interval": bootstrap_interval(deltas, seed=20260907, iterations=2000),
        "left_only": a_only,
        "right_only": b_only,
        "mcnemar_exact_p": mcnemar_exact_p(a_only, b_only),
        "qualification": (
            "conditional on definitive paired outcomes; public datasets do not establish "
            "uncontaminated capability"
        ),
    }
