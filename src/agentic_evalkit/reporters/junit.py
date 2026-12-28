"""JUnit XML reporter for CI test-summary integration (ADR-0008).

Renders each :class:`~agentic_evalkit.models.SampleResult` as a JUnit
``<testcase>`` element using only Python's standard library
``xml.etree.ElementTree``. Outcome mapping strictly follows ADR-0008's
operational-vs-task separation:

- ``GradeStatus.FAIL`` -> ``<failure>``
- Operational execution errors (``ExecutionStatus.ERROR``,
  ``ExecutionStatus.TIMEOUT``, ``ExecutionStatus.FAILED``),
  ``GradeStatus.ERROR``, or a completed execution with no grade -> ``<error>``
- ``GradeStatus.ABSTAIN``, ``GradeStatus.UNAVAILABLE``, or
  ``ExecutionStatus.CANCELLED`` -> ``<skipped>``
- ``GradeStatus.PASS`` -> passed ``<testcase>``
- ``GradeStatus.PARTIAL`` -> ``<testcase>`` with ``<system-out>`` recording
  the partial score/evidence without inflating ``failures`` or ``errors``
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from typing import TYPE_CHECKING

from agentic_evalkit.models.execution import ExecutionStatus
from agentic_evalkit.models.grades import GradeStatus
from agentic_evalkit.reporters.json import _atomic_write_text, _default_generated_at

if TYPE_CHECKING:
    from pathlib import Path

    from pydantic import JsonValue

    from agentic_evalkit.models import EvalRunResult, SampleResult

# Illegal XML 1.0 control characters (everything in 0x00-0x1F except TAB, LF, CR).
_INVALID_XML_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _sanitize_xml_text(text: str) -> str:
    """Remove control characters that are illegal in XML 1.0 documents."""
    return _INVALID_XML_CHARS.sub("", text)


def _sample_duration_seconds(sample: SampleResult) -> float:
    if sample.execution.latency_ms is not None:
        return max(0.0, sample.execution.latency_ms / 1000.0)
    delta = (sample.execution.finished_at - sample.execution.started_at).total_seconds()
    return max(0.0, delta)


def _format_details(payload: dict[str, JsonValue] | None) -> str:
    if not payload:
        return ""
    return _sanitize_xml_text(json.dumps(payload, sort_keys=True, ensure_ascii=False))


def _message_from_mapping(payload: dict[str, JsonValue] | None, *, fallback: str) -> str:
    if payload:
        for key in ("reason", "message", "error", "code"):
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                return _sanitize_xml_text(value.strip())
    return _sanitize_xml_text(fallback)


def _testcase_name(sample: SampleResult, *, multiple_attempts: bool) -> str:
    sample_id = sample.sample.sample_id
    if multiple_attempts:
        return _sanitize_xml_text(f"{sample_id}[attempt={sample.execution.attempt}]")
    return _sanitize_xml_text(sample_id)


def _attach_outcome(testcase: ET.Element, sample: SampleResult) -> str:
    """Attach the JUnit child element for ``sample`` and return its counter bucket.

    Returns one of ``"passed"``, ``"failures"``, ``"errors"``, or ``"skipped"``.
    """
    execution = sample.execution
    if execution.status is ExecutionStatus.ERROR:
        elem = ET.SubElement(
            testcase,
            "error",
            {
                "type": "execution_error",
                "message": _message_from_mapping(execution.error, fallback="execution error"),
            },
        )
        details = _format_details(execution.error)
        if details:
            elem.text = details
        return "errors"

    if execution.status is ExecutionStatus.TIMEOUT:
        elem = ET.SubElement(
            testcase,
            "error",
            {
                "type": "timeout",
                "message": _message_from_mapping(execution.error, fallback="execution timed out"),
            },
        )
        details = _format_details(execution.error)
        if details:
            elem.text = details
        return "errors"

    if execution.status is ExecutionStatus.FAILED:
        elem = ET.SubElement(
            testcase,
            "error",
            {
                "type": "execution_failed",
                "message": _message_from_mapping(execution.error, fallback="execution failed"),
            },
        )
        details = _format_details(execution.error)
        if details:
            elem.text = details
        return "errors"

    if execution.status is ExecutionStatus.CANCELLED:
        ET.SubElement(
            testcase,
            "skipped",
            {
                "type": "cancelled",
                "message": _message_from_mapping(execution.error, fallback="execution cancelled"),
            },
        )
        return "skipped"

    grade = sample.grade
    if grade is None:
        ET.SubElement(
            testcase,
            "error",
            {
                "type": "missing_grade",
                "message": "execution completed without a grade",
            },
        )
        return "errors"

    if grade.status is GradeStatus.PASS:
        return "passed"

    if grade.status is GradeStatus.FAIL:
        elem = ET.SubElement(
            testcase,
            "failure",
            {
                "type": "grade_fail",
                "message": _message_from_mapping(
                    grade.evidence, fallback=f"grade failed ({grade.grader})"
                ),
            },
        )
        details = _format_details(grade.evidence)
        if details:
            elem.text = details
        return "failures"

    if grade.status is GradeStatus.ERROR:
        elem = ET.SubElement(
            testcase,
            "error",
            {
                "type": "grader_error",
                "message": _message_from_mapping(
                    grade.evidence, fallback=f"grader error ({grade.grader})"
                ),
            },
        )
        details = _format_details(grade.evidence)
        if details:
            elem.text = details
        return "errors"

    if grade.status is GradeStatus.ABSTAIN:
        ET.SubElement(
            testcase,
            "skipped",
            {
                "type": "abstain",
                "message": _message_from_mapping(
                    grade.evidence, fallback=f"grader abstained ({grade.grader})"
                ),
            },
        )
        return "skipped"

    if grade.status is GradeStatus.UNAVAILABLE:
        ET.SubElement(
            testcase,
            "skipped",
            {
                "type": "unavailable",
                "message": _message_from_mapping(
                    grade.evidence, fallback=f"grader unavailable ({grade.grader})"
                ),
            },
        )
        return "skipped"

    if grade.status is GradeStatus.PARTIAL:
        score_text = f"score={grade.score}" if grade.score is not None else "score=none"
        details = _format_details(grade.evidence)
        out = ET.SubElement(testcase, "system-out")
        out.text = _sanitize_xml_text(
            f"partial ({score_text}): {details}" if details else f"partial ({score_text})"
        )
        return "passed"

    return "errors"  # pragma: no cover - exhaustive GradeStatus enum above


def render_junit_xml(
    run: EvalRunResult,
    *,
    aggregates: dict[str, JsonValue] | None = None,
    generated_at: str,
) -> str:
    """Render ``run`` as a deterministic, well-formed JUnit XML string."""
    del aggregates  # JUnit XML derives suite counters directly from rendered testcases.
    manifest = run.manifest
    resolved = run.resolved_dataset
    multiple_attempts = manifest.attempts > 1
    classname = _sanitize_xml_text(f"{resolved.dataset_id}.{manifest.grader}")

    counts = {"passed": 0, "failures": 0, "errors": 0, "skipped": 0}
    total_time = 0.0
    testcases: list[ET.Element] = []

    for sample in run.samples:
        duration = _sample_duration_seconds(sample)
        total_time += duration
        testcase = ET.Element(
            "testcase",
            {
                "classname": classname,
                "name": _testcase_name(sample, multiple_attempts=multiple_attempts),
                "time": f"{duration:.6f}",
            },
        )
        bucket = _attach_outcome(testcase, sample)
        counts[bucket] += 1
        testcases.append(testcase)

    suite_attrs = {
        "name": _sanitize_xml_text(manifest.run_name),
        "tests": str(len(run.samples)),
        "failures": str(counts["failures"]),
        "errors": str(counts["errors"]),
        "skipped": str(counts["skipped"]),
        "time": f"{total_time:.6f}",
    }
    root = ET.Element("testsuites", suite_attrs)
    testsuite = ET.SubElement(
        root,
        "testsuite",
        {
            **suite_attrs,
            "timestamp": _sanitize_xml_text(run.started_at.isoformat()),
        },
    )

    properties = ET.SubElement(testsuite, "properties")
    for prop_name, prop_value in (
        ("run_id", run.run_id),
        ("dataset_id", resolved.dataset_id),
        ("dataset_revision", resolved.revision),
        ("adapter", manifest.adapter),
        ("grader", manifest.grader),
        ("target_name", manifest.target_name),
        ("generated_at", generated_at),
    ):
        ET.SubElement(
            properties,
            "property",
            {"name": prop_name, "value": _sanitize_xml_text(prop_value)},
        )

    for testcase in testcases:
        testsuite.append(testcase)

    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode", xml_declaration=True) + "\n"


class JunitReporter:
    """Renders an evaluation run as standard JUnit XML for CI test summaries."""

    def write(
        self,
        run: EvalRunResult,
        destination: Path,
        *,
        aggregates: dict[str, JsonValue] | None = None,
        generated_at: str | None = None,
    ) -> Path:
        resolved_generated_at = (
            generated_at if generated_at is not None else _default_generated_at()
        )
        content = render_junit_xml(run, aggregates=aggregates, generated_at=resolved_generated_at)
        _atomic_write_text(destination, content)
        return destination


__all__ = ["JunitReporter", "render_junit_xml"]
