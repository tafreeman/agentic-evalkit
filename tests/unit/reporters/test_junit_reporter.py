"""Unit tests for the JUnit XML reporter (ADR-0008)."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from agentic_evalkit.models import (
    DatasetRef,
    DatasetSelection,
    EvalRunManifest,
    EvalRunResult,
    EvalSample,
    ExecutionStatus,
    GradeResult,
    GradeStatus,
    NormalizedExecutionResult,
    ResolvedDataset,
    RunSummary,
    SampleResult,
    SamplingPolicy,
)
from agentic_evalkit.redaction import DEFAULT_REDACTION_POLICY, apply_redaction
from agentic_evalkit.reporters import JunitReporter, Reporter

if TYPE_CHECKING:
    from pathlib import Path

_STARTED_AT = datetime(2026, 7, 2, 12, 0, 0, tzinfo=UTC)
_FINISHED_AT = datetime(2026, 7, 2, 12, 0, 2, tzinfo=UTC)


def _make_sample(
    sample_id: str,
    *,
    execution_status: ExecutionStatus = ExecutionStatus.COMPLETED,
    execution_error: dict[str, object] | None = None,
    grade_status: GradeStatus | None = GradeStatus.PASS,
    grade_score: float | None = 1.0,
    grade_evidence: dict[str, object] | None = None,
    latency_ms: float | None = 250.0,
    attempt: int = 1,
) -> SampleResult:
    sample = EvalSample(
        sample_id=sample_id,
        input={"question": f"q-{sample_id}"},
        reference="42",
        source_digest=f"sha256:{sample_id}",
        adapter="gsm8k@1",
    )
    execution = NormalizedExecutionResult(
        sample_id=sample_id,
        attempt=attempt,
        output={"answer": "42"} if execution_status is ExecutionStatus.COMPLETED else None,
        status=execution_status,
        error=execution_error,
        latency_ms=latency_ms,
        started_at=_STARTED_AT,
        finished_at=_FINISHED_AT,
    )
    grade = (
        GradeResult(
            sample_id=sample_id,
            grader="normalized-exact@1",
            grader_type="exact_match",
            status=grade_status,
            score=grade_score,
            hard_gate=False,
            evidence=grade_evidence or {},
            created_at=_FINISHED_AT,
        )
        if grade_status is not None
        else None
    )
    return SampleResult(sample=sample, execution=execution, grade=grade)


def _make_run(samples: tuple[SampleResult, ...], *, attempts: int = 1) -> EvalRunResult:
    manifest = EvalRunManifest(
        run_name="junit-suite",
        dataset_ref=DatasetRef(provider="huggingface", dataset_id="openai/gsm8k"),
        adapter="gsm8k@1",
        grader="normalized-exact@1",
        target_name="echo-target",
        selection=DatasetSelection(offset=0, limit=len(samples)),
        sampling=SamplingPolicy(seed=7, attempts=attempts),
        attempts=attempts,
        timeout_seconds=30.0,
        concurrency=1,
    )
    resolved = ResolvedDataset(
        dataset_id="openai/gsm8k",
        revision="rev-1",
        config="main",
        split="test",
        row_count=len(samples),
        retrieved_at=_STARTED_AT,
    )
    return EvalRunResult(
        run_id="run-junit-1",
        manifest=manifest,
        resolved_dataset=resolved,
        samples=samples,
        summary=RunSummary(total=len(samples)),
        started_at=_STARTED_AT,
        finished_at=_FINISHED_AT,
    )


def test_junit_reporter_implements_reporter_protocol() -> None:
    assert isinstance(JunitReporter(), Reporter)


def test_junit_reporter_maps_all_adr0008_outcomes_distinctly(tmp_path: Path) -> None:
    samples = (
        _make_sample("s-pass", grade_status=GradeStatus.PASS, grade_score=1.0),
        _make_sample(
            "s-fail",
            grade_status=GradeStatus.FAIL,
            grade_score=0.0,
            grade_evidence={"reason": "wrong answer", "extracted": "0", "reference": "42"},
        ),
        _make_sample(
            "s-partial",
            grade_status=GradeStatus.PARTIAL,
            grade_score=0.5,
            grade_evidence={"reason": "half credit"},
        ),
        _make_sample(
            "s-exec-error",
            execution_status=ExecutionStatus.ERROR,
            execution_error={"code": "target_failure", "message": "connection reset"},
            grade_status=None,
        ),
        _make_sample(
            "s-timeout",
            execution_status=ExecutionStatus.TIMEOUT,
            execution_error={"code": "target_timeout", "message": "exceeded 30s"},
            grade_status=None,
        ),
        _make_sample(
            "s-exec-failed",
            execution_status=ExecutionStatus.FAILED,
            execution_error={"message": "target crashed"},
            grade_status=None,
        ),
        _make_sample(
            "s-grader-error",
            grade_status=GradeStatus.ERROR,
            grade_score=None,
            grade_evidence={"error": "judge crashed"},
        ),
        _make_sample(
            "s-missing-grade",
            execution_status=ExecutionStatus.COMPLETED,
            grade_status=None,
            latency_ms=None,
        ),
        _make_sample(
            "s-abstain",
            grade_status=GradeStatus.ABSTAIN,
            grade_score=None,
            grade_evidence={"reason": "no reference"},
        ),
        _make_sample(
            "s-unavailable",
            grade_status=GradeStatus.UNAVAILABLE,
            grade_score=None,
            grade_evidence={"reason": "calibration expired"},
        ),
        _make_sample(
            "s-cancelled",
            execution_status=ExecutionStatus.CANCELLED,
            grade_status=None,
        ),
    )
    run = _make_run(samples)
    xml_path = JunitReporter().write(
        run, tmp_path / "results.xml", generated_at="2026-07-02T12:05:00+00:00"
    )
    content = xml_path.read_text(encoding="utf-8")
    assert content.startswith("<?xml version='1.0' encoding='utf-8'?>") or content.startswith(
        '<?xml version="1.0" encoding="utf-8"?>'
    )

    root = ET.fromstring(content)  # noqa: S314 - parsing XML generated by this test
    assert root.tag == "testsuites"
    assert root.attrib["tests"] == "11"
    assert root.attrib["failures"] == "1"
    assert root.attrib["errors"] == "5"
    assert root.attrib["skipped"] == "3"

    suite = root.find("testsuite")
    assert suite is not None
    assert suite.attrib["name"] == "junit-suite"
    assert suite.attrib["tests"] == "11"
    assert suite.attrib["failures"] == "1"
    assert suite.attrib["errors"] == "5"
    assert suite.attrib["skipped"] == "3"

    props = {p.attrib["name"]: p.attrib["value"] for p in suite.findall("properties/property")}
    assert props["run_id"] == "run-junit-1"
    assert props["dataset_id"] == "openai/gsm8k"
    assert props["dataset_revision"] == "rev-1"
    assert props["grader"] == "normalized-exact@1"

    cases = {tc.attrib["name"]: tc for tc in suite.findall("testcase")}
    assert len(cases) == 11

    # PASS: no failure, error, or skipped child
    assert list(cases["s-pass"]) == []

    # FAIL: <failure>
    fail_elem = cases["s-fail"].find("failure")
    assert fail_elem is not None
    assert fail_elem.attrib["type"] == "grade_fail"
    assert "wrong answer" in fail_elem.attrib["message"]
    assert fail_elem.text is not None and "extracted" in fail_elem.text

    # PARTIAL: <system-out>, not failure/error/skipped
    assert cases["s-partial"].find("failure") is None
    assert cases["s-partial"].find("error") is None
    assert cases["s-partial"].find("skipped") is None
    sys_out = cases["s-partial"].find("system-out")
    assert sys_out is not None and "partial" in (sys_out.text or "")

    # Operational errors & timeouts: <error>
    for name, expected_type in (
        ("s-exec-error", "execution_error"),
        ("s-timeout", "timeout"),
        ("s-exec-failed", "execution_failed"),
        ("s-grader-error", "grader_error"),
        ("s-missing-grade", "missing_grade"),
    ):
        err_elem = cases[name].find("error")
        assert err_elem is not None, name
        assert err_elem.attrib["type"] == expected_type

    # Missing latency_ms falls back to finished_at - started_at (2.0s)
    assert cases["s-missing-grade"].attrib["time"] == "2.000000"

    # Skipped outcomes: ABSTAIN, UNAVAILABLE, CANCELLED
    for name, expected_type in (
        ("s-abstain", "abstain"),
        ("s-unavailable", "unavailable"),
        ("s-cancelled", "cancelled"),
    ):
        skip_elem = cases[name].find("skipped")
        assert skip_elem is not None, name
        assert skip_elem.attrib["type"] == expected_type


def test_junit_reporter_is_deterministic_and_handles_repeated_attempts(
    tmp_path: Path, repeated_attempts_run: EvalRunResult
) -> None:
    first = JunitReporter().write(
        repeated_attempts_run, tmp_path / "first.xml", generated_at="2026-07-02T12:05:00+00:00"
    )
    second = JunitReporter().write(
        repeated_attempts_run, tmp_path / "second.xml", generated_at="2026-07-02T12:05:00+00:00"
    )
    assert first.read_text(encoding="utf-8") == second.read_text(encoding="utf-8")

    root = ET.fromstring(first.read_text(encoding="utf-8"))  # noqa: S314 - parsing test XML
    names = [tc.attrib["name"] for tc in root.findall("testsuite/testcase")]
    assert names == [
        "gsm8k:main:test:0[attempt=1]",
        "gsm8k:main:test:0[attempt=2]",
        "gsm8k:main:test:1[attempt=1]",
        "gsm8k:main:test:1[attempt=2]",
    ]


def test_junit_reporter_escapes_xml_special_and_control_characters(tmp_path: Path) -> None:
    sample = _make_sample(
        "s-special",
        grade_status=GradeStatus.FAIL,
        grade_score=0.0,
        grade_evidence={"reason": 'bad <tag> & "quotes" \x00\x07 control'},
    )
    run = _make_run((sample,))
    xml_path = JunitReporter().write(run, tmp_path / "special.xml", generated_at="fixed")
    root = ET.fromstring(xml_path.read_text(encoding="utf-8"))  # noqa: S314 - parsing test XML
    fail_elem = root.find("testsuite/testcase/failure")
    assert fail_elem is not None
    assert "<tag>" in fail_elem.attrib["message"]
    assert "\x00" not in fail_elem.attrib["message"]


def test_junit_reporter_respects_default_redaction_policy(tmp_path: Path) -> None:
    secret = "sk-proj-" + "1234567890abcdefghijklmnop"
    sample = _make_sample(
        "s-secret",
        grade_status=GradeStatus.FAIL,
        grade_score=0.0,
        grade_evidence={"reason": f"leaked {secret}", "api_key": secret},
    )
    run = _make_run((sample,))
    redacted = apply_redaction(run, DEFAULT_REDACTION_POLICY)
    xml_path = JunitReporter().write(redacted, tmp_path / "redacted.xml", generated_at="fixed")
    content = xml_path.read_text(encoding="utf-8")
    assert secret not in content
    ET.fromstring(content)  # noqa: S314 - parsing test XML
