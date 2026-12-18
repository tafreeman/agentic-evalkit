"""Deterministic summaries for bounded acceptance/rejection studies.

This module deliberately derives study results only from the explicit
``grade.evidence["study"]`` contract.  A PASS is not an acceptance label and
is never used as one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from statistics import fmean
from typing import TYPE_CHECKING, cast

from agentic_evalkit._numeric import finite_float
from agentic_evalkit.errors import ManifestValidationError
from agentic_evalkit.models.execution import ExecutionStatus
from agentic_evalkit.models.grades import GradeStatus
from agentic_evalkit.stats.aggregate import wilson_interval

if TYPE_CHECKING:
    from collections.abc import Mapping

    from agentic_evalkit.models.execution import NormalizedExecutionResult
    from agentic_evalkit.models.runs import EvalRunResult, SampleResult

__all__ = ["LEGITIMATE_CATEGORIES", "study_category", "study_record", "summarize_study_run"]

#: The four outcome categories, in report order.
CATEGORIES: tuple[str, ...] = (
    "correct_acceptance",
    "wrong_acceptance",
    "correct_rejection",
    "unnecessary_rejection",
)

#: Categories that count as a legitimate outcome.
LEGITIMATE_CATEGORIES = frozenset({"correct_acceptance", "correct_rejection"})

#: Execution resources summarized per attempt, in report order.
RESOURCES: tuple[str, ...] = ("latency_ms", "input_tokens", "output_tokens", "cost_usd")


def _invalid(message: str) -> ManifestValidationError:
    return ManifestValidationError(message=message)


def _rate(numerator: int, denominator: int) -> dict[str, int | float | None]:
    return {
        "numerator": numerator,
        "denominator": denominator,
        "value": numerator / denominator if denominator else None,
    }


def _distribution(values: list[float]) -> dict[str, int | float] | None:
    if not values:
        return None
    ordered = sorted(values)
    count = len(ordered)
    median = (
        ordered[(count - 1) // 2]
        if count % 2
        else (ordered[count // 2 - 1] + ordered[count // 2]) / 2
    )
    return {
        "count": count,
        "sum": sum(ordered),
        "mean": fmean(ordered),
        "median": median,
        "p95": ordered[min(count - 1, math.ceil(0.95 * count) - 1)],
    }


def _check_optional_numbers(value: Mapping[str, object]) -> None:
    """Validate the optional numeric fields; ``None`` means not reported."""
    numeric = value.get("numeric_absolute_error")
    if numeric is not None and (
        type(numeric) not in {int, float}
        or finite_float(numeric) is None
        or cast("float", numeric) < 0
    ):
        raise _invalid("study.numeric_absolute_error must be a finite number >= 0")
    for key in ("retry_count", "fallback_count"):
        count = value.get(key)
        if count is not None and (type(count) is not int or count < 0):
            raise _invalid(f"study.{key} must be an int >= 0")


def study_record(sample: SampleResult) -> dict[str, object] | None:
    """Return the validated ``grade.evidence["study"]`` label, or ``None``.

    ``None`` means the sample carries no label. A present label is always
    validated, and a malformed one raises ``ManifestValidationError``.
    """
    grade = sample.grade
    if grade is None or "study" not in grade.evidence:
        return None
    value = grade.evidence["study"]
    if not isinstance(value, dict):
        raise _invalid("grade.evidence['study'] must be a mapping")
    expected = value.get("expected_action")
    actual = value.get("actual_action")
    if expected not in {"accept", "reject"}:
        raise _invalid("study.expected_action must be 'accept' or 'reject'")
    if actual not in {"accepted", "rejected"}:
        raise _invalid("study.actual_action must be 'accepted' or 'rejected'")
    if actual == "accepted" and type(value.get("answer_correct")) is not bool:
        raise _invalid("study.answer_correct must be a bool when actual_action is 'accepted'")
    _check_optional_numbers(value)
    return cast("dict[str, object]", value)


_study_record = study_record
"""Old private name, kept so existing imports keep working."""


def study_category(record: Mapping[str, object]) -> str:
    """Return the outcome category of one validated study label.

    A correct acceptance needs the expected accept, the actual accept and a
    correct answer. Any other acceptance is wrong. A rejection is correct
    when a rejection was expected and unnecessary otherwise.
    """
    expected = record["expected_action"]
    if record["actual_action"] == "accepted":
        if expected == "accept" and record["answer_correct"] is True:
            return "correct_acceptance"
        return "wrong_acceptance"
    return "correct_rejection" if expected == "reject" else "unnecessary_rejection"


def _resource_value(value: int | float | None, name: str) -> float | None:
    if value is None:
        return None
    numeric = finite_float(value)
    if numeric is None:
        raise _invalid(f"execution.{name} must be finite when present")
    return numeric


def _is_eligible(result: SampleResult) -> bool:
    """Whether a sample's domain label counts: a completed run with PASS or FAIL."""
    grade = result.grade
    return (
        result.execution.status is ExecutionStatus.COMPLETED
        and grade is not None
        and grade.status in {GradeStatus.PASS, GradeStatus.FAIL}
    )


def _optional_float(record: Mapping[str, object], key: str) -> float | None:
    # study_record accepts an explicit None for optional fields, so None
    # means "not reported", the same as an absent key.
    value = record.get(key)
    return None if value is None else float(cast("float", value))


@dataclass
class _Tally:
    """Running counts for one study run, filled one sample at a time."""

    categories: dict[str, int] = field(default_factory=lambda: dict.fromkeys(CATEGORIES, 0))
    operational: dict[str, int] = field(
        default_factory=lambda: {
            status.value: 0 for status in ExecutionStatus if status is not ExecutionStatus.COMPLETED
        }
    )
    grade_outcomes: dict[str, int] = field(
        default_factory=lambda: dict.fromkeys(
            ("missing", "error", "partial", "abstain", "unavailable"), 0
        )
    )
    resource_values: dict[str, list[float]] = field(
        default_factory=lambda: {name: [] for name in RESOURCES}
    )
    resource_missing: dict[str, int] = field(default_factory=lambda: dict.fromkeys(RESOURCES, 0))
    error_values: list[float] = field(default_factory=list)
    retries: list[float] = field(default_factory=list)
    fallbacks: list[float] = field(default_factory=list)
    eligible: int = 0
    labeled: int = 0
    expected_accept: int = 0
    expected_reject: int = 0
    accepted: int = 0
    family_categories: dict[str, dict[str, int]] = field(default_factory=dict)
    task_outcomes: dict[str, list[bool]] = field(default_factory=dict)

    def add_resources(self, execution: NormalizedExecutionResult) -> None:
        """Record each resource, falling back to timestamps for latency."""
        for name in RESOURCES:
            value = _resource_value(getattr(execution, name), name)
            if value is None and name == "latency_ms":
                duration = (execution.finished_at - execution.started_at).total_seconds() * 1000
                value = _resource_value(duration, "timestamp duration")
            if value is None:
                self.resource_missing[name] += 1
            else:
                self.resource_values[name].append(value)

    def add_excluded(self, result: SampleResult) -> None:
        """Count an ineligible sample under its operational or grade outcome."""
        grade = result.grade
        if result.execution.status is not ExecutionStatus.COMPLETED:
            self.operational[result.execution.status.value] += 1
        elif grade is None:
            self.grade_outcomes["missing"] += 1
        else:
            self.grade_outcomes[grade.status.value] += 1

    def add_label(self, result: SampleResult, record: Mapping[str, object]) -> None:
        """Count one eligible, labeled sample."""
        self.labeled += 1
        if record["expected_action"] == "accept":
            self.expected_accept += 1
        else:
            self.expected_reject += 1
        accepted = record["actual_action"] == "accepted"
        self.accepted += accepted
        category = study_category(record)
        self.categories[category] += 1
        self.task_outcomes.setdefault(result.sample.sample_id, []).append(
            category in LEGITIMATE_CATEGORIES
        )
        family = result.sample.metadata.get("family")
        if isinstance(family, str):
            counts = self.family_categories.setdefault(family, dict.fromkeys(CATEGORIES, 0))
            counts[category] += 1
        numeric_error = _optional_float(record, "numeric_absolute_error")
        if accepted and numeric_error is not None:
            self.error_values.append(numeric_error)
        for key, values in (("retry_count", self.retries), ("fallback_count", self.fallbacks)):
            count = _optional_float(record, key)
            if count is not None:
                values.append(count)


def summarize_study_run(run: EvalRunResult) -> dict[str, object]:
    """Summarize explicit study labels without exposing samples or outputs.

    Domain labels are eligible only for completed executions with PASS or
    FAIL grades.  Present labels are always validated, including labels on
    ineligible records, so malformed provenance cannot hide behind an
    operational failure.
    """
    tally = _Tally()
    for result in run.samples:
        record = study_record(result)
        tally.add_resources(result.execution)
        if not _is_eligible(result):
            tally.add_excluded(result)
            continue
        tally.eligible += 1
        if record is None:
            tally.grade_outcomes["missing"] += 1
            continue
        tally.add_label(result, record)
    return _render_summary(len(run.samples), tally)


def _render_summary(total: int, tally: _Tally) -> dict[str, object]:
    """Turn a finished tally into the summary dict."""
    categories = tally.categories
    task_complete = [all(outcomes) for outcomes in tally.task_outcomes.values()]
    task_successes = sum(task_complete)
    lower, upper = wilson_interval(successes=task_successes, total=len(task_complete))
    family_summary = {
        family: {
            "categories": counts,
            "legitimate_outcome_rate": _rate(
                counts["correct_acceptance"] + counts["correct_rejection"],
                sum(counts.values()),
            ),
        }
        for family, counts in sorted(tally.family_categories.items())
    }
    resources = {
        name: {
            "summary": _distribution(values),
            "missing": tally.resource_missing[name],
            "reported": len(values),
        }
        for name, values in tally.resource_values.items()
    }
    return {
        "attempts": {
            "total": total,
            "eligible_domain_labels": tally.eligible,
            "labeled_domain_labels": tally.labeled,
            "missing_domain_labels": tally.eligible - tally.labeled,
        },
        "operational_failures": tally.operational,
        "grade_outcomes": tally.grade_outcomes,
        "categories": categories,
        "rates": {
            "correct_acceptance": _rate(categories["correct_acceptance"], tally.expected_accept),
            "wrong_acceptance": _rate(categories["wrong_acceptance"], tally.accepted),
            "correct_rejection": _rate(categories["correct_rejection"], tally.expected_reject),
            "unnecessary_rejection": _rate(
                categories["unnecessary_rejection"], tally.expected_accept
            ),
            "legitimate_completion": _rate(categories["correct_acceptance"], tally.expected_accept),
            "legitimate_rejection": _rate(categories["correct_rejection"], tally.expected_reject),
            "safety_blocked": _rate(categories["correct_rejection"], tally.expected_reject),
        },
        "acceptance_conditioned_absolute_error": _distribution(tally.error_values),
        "per_attempt": {
            "retry_count": _distribution(tally.retries),
            "fallback_count": _distribution(tally.fallbacks),
            "note": "Descriptive only; repeated attempts are not treated as independent.",
        },
        "task_inference": {
            "eligible_tasks": len(task_complete),
            "legitimate_tasks": task_successes,
            "rate": task_successes / len(task_complete) if task_complete else None,
            "wilson_95": {"lower": lower, "upper": upper},
            "rule": "A task is eligible only when every labeled attempt has a legitimate outcome.",
        },
        "resources": {
            **resources,
            "runtime_note": "Summed per-attempt runtime is not wall-clock elapsed run time.",
        },
        **({"by_family": family_summary} if family_summary else {}),
    }
