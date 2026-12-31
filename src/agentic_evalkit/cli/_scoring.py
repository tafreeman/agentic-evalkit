"""Shared target-free grader registry and calibration quality-gate helpers for CLI commands.

Kept separate from :mod:`agentic_evalkit.cli.runs` so offline commands like
``agentic-evalkit score`` can resolve built-in graders and evaluate ADR-0007
calibration quality gates without ever importing any ``ExecutionTarget``.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from agentic_evalkit.benchmarks.swebench_docker import (
    SweBenchDockerHarnessExecutor,
    swebench_prediction,
)
from agentic_evalkit.errors import ManifestValidationError
from agentic_evalkit.examples.reference_judge import ReferenceJudgeClient
from agentic_evalkit.graders.composite import CompositeGrader, WeightedGrader
from agentic_evalkit.graders.exact import ExactMatchGrader
from agentic_evalkit.graders.grounding import build_grounded_citation_grader
from agentic_evalkit.graders.harness import HarnessGrader
from agentic_evalkit.graders.judge import JudgeGrader
from agentic_evalkit.stats import aggregate_run

if TYPE_CHECKING:
    from agentic_evalkit.models import EvalRunResult, GradeResult
    from agentic_evalkit.ports.graders import Grader

_OBJECTIVE_GRADER_TYPES: frozenset[str] = frozenset(
    {"exact_match", "schema", "grounded_citation", "harness", "integrity"}
)


def extract_answer(output: object) -> str:
    """Extract the ``answer`` string from a dict execution output."""
    if isinstance(output, dict):
        value = output.get("answer")
        if value is not None:
            return str(value)
    return ""


def build_known_graders() -> dict[str, Grader]:
    """Construct every built-in grader name the CLI can resolve."""
    exact_match = ExactMatchGrader(name="normalized-exact@1", extractor=extract_answer)
    judge_reference = JudgeGrader(
        ReferenceJudgeClient(), calibration=None, gate=True, name="judge-reference@1"
    )
    composite_reference = CompositeGrader(
        name="composite-reference@1",
        graders=(
            WeightedGrader(exact_match, weight=0.7, hard_gate=True),
            WeightedGrader(
                JudgeGrader(
                    ReferenceJudgeClient(), calibration=None, gate=False, name="judge-reference@1"
                ),
                weight=0.3,
                hard_gate=False,
            ),
        ),
    )
    grounded_citation = build_grounded_citation_grader(judge_client=ReferenceJudgeClient())
    swebench_harness = HarnessGrader(
        executor=SweBenchDockerHarnessExecutor(),
        predictor=swebench_prediction,
        benchmark="swebench-verified@1",
        name="swebench-harness@1",
    )
    return {
        "normalized-exact@1": exact_match,
        "judge-reference@1": judge_reference,
        "composite-reference@1": composite_reference,
        "grounded-citation@1": grounded_citation,
        "swebench-harness@1": swebench_harness,
    }


KNOWN_GRADERS: dict[str, Grader] = build_known_graders()


def validate_run_gates(*, min_pass_rate: float | None, max_failures: int | None) -> None:
    """Validate quality gate CLI options upfront."""
    if min_pass_rate is not None and (
        math.isnan(min_pass_rate) or math.isinf(min_pass_rate) or not (0.0 <= min_pass_rate <= 1.0)
    ):
        raise ManifestValidationError(
            message=f"--min-pass-rate must be a finite float in [0.0, 1.0], got {min_pass_rate}",
            context={
                "errors": (
                    {"path": "min_pass_rate", "message": "must be a finite float in [0.0, 1.0]"},
                )
            },
        )
    if max_failures is not None and max_failures < 0:
        raise ManifestValidationError(
            message=f"--max-failures must be a non-negative integer, got {max_failures}",
            context={"errors": ({"path": "max_failures", "message": "must be >= 0"},)},
        )


def is_gating_grade(grade: GradeResult) -> bool:
    """Return whether ``grade`` is eligible to hard-gate a release under ADR-0007."""
    if grade.hard_gate:
        return True
    if grade.grader_type in _OBJECTIVE_GRADER_TYPES:
        return True
    if grade.grader_type == "composite":
        children = grade.evidence.get("children")
        if isinstance(children, list):
            return any(
                isinstance(child, dict) and child.get("hard_gate") is True for child in children
            )
    return False


def enforce_calibration_gating(result: EvalRunResult, *, allow_advisory_gate: bool) -> None:
    """Refuse hard gating when a run has only non-gating grades (ADR-0007)."""
    if allow_advisory_gate:
        return
    graded = [sample.grade for sample in result.samples if sample.grade is not None]
    if graded and not any(is_gating_grade(grade) for grade in graded):
        raise ManifestValidationError(
            message=(
                "refusing quality gate on advisory-only grades (hard_gate=False, ADR-0007); "
                "use a calibrated or objective grader, or pass --allow-advisory-gate"
            ),
            context={
                "errors": (
                    {
                        "path": "allow_advisory_gate",
                        "message": "run contains only non-gating (hard_gate=False) grades",
                    },
                )
            },
        )


def evaluate_run_gates(
    result: EvalRunResult,
    *,
    min_pass_rate: float | None,
    max_failures: int | None,
) -> tuple[bool, list[str]]:
    """Evaluate active quality gates from definitive graded outcomes only."""
    stats = aggregate_run(result)
    definitive_total = stats.passed + stats.failed + stats.partial
    all_passed = True
    verdicts: list[str] = []

    if min_pass_rate is not None:
        if definitive_total > 0:
            observed_rate = stats.passed / definitive_total
            passed = observed_rate >= min_pass_rate
            observed_text = f"{observed_rate:.4f} ({stats.passed}/{definitive_total} definitive)"
        else:
            passed = False
            observed_text = "n/a (0/0 definitive)"
        all_passed = all_passed and passed
        status_label = "PASS" if passed else "FAIL"
        verdicts.append(
            f"gate: {status_label} (metric=pass_rate observed={observed_text} "
            f"threshold>={min_pass_rate:.4f})"
        )

    if max_failures is not None:
        passed = stats.failed <= max_failures
        all_passed = all_passed and passed
        status_label = "PASS" if passed else "FAIL"
        verdicts.append(
            f"gate: {status_label} (metric=failures observed={stats.failed} "
            f"threshold<={max_failures})"
        )

    return (all_passed, verdicts)


__all__ = [
    "KNOWN_GRADERS",
    "build_known_graders",
    "enforce_calibration_gating",
    "evaluate_run_gates",
    "extract_answer",
    "is_gating_grade",
    "validate_run_gates",
]
