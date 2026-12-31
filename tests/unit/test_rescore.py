"""Unit tests for EvalRunner.rescore offline re-grading and spilled output handling."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import pytest

from agentic_evalkit.artifacts import ArtifactStore
from agentic_evalkit.errors import ManifestValidationError
from agentic_evalkit.events import ExecutionCompleted, GradeCompleted, RunCompleted, RunEvent
from agentic_evalkit.graders.exact import ExactMatchGrader
from agentic_evalkit.models import (
    OUTPUT_REF_KEY,
    OUTPUT_SPILL_ERROR_KEY,
    DatasetRef,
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
)
from agentic_evalkit.models.execution import OUTPUT_SPILL_FAILED_CODE
from agentic_evalkit.runner import EvalRunner

if TYPE_CHECKING:
    from pathlib import Path


def _extract_answer(output: object) -> str:
    if isinstance(output, dict):
        value = output.get("answer")
        if value is not None:
            return str(value)
    return ""


def _sample(sample_id: str, reference: str = "42") -> EvalSample:
    return EvalSample(
        sample_id=sample_id,
        input={"question": f"Q {sample_id}"},
        reference=reference,
        source_digest=f"sha256:{sample_id}",
        adapter="gsm8k@1",
    )


def _execution(
    sample_id: str,
    *,
    status: ExecutionStatus = ExecutionStatus.COMPLETED,
    output: dict[str, object] | None = None,
    artifacts: dict[str, object] | None = None,
) -> NormalizedExecutionResult:
    now = datetime.now(UTC)
    return NormalizedExecutionResult(
        sample_id=sample_id,
        attempt=1,
        status=status,
        output=output,  # type: ignore[arg-type]
        artifacts=artifacts or {},  # type: ignore[arg-type]
        started_at=now,
        finished_at=now,
    )


def _parent_run(
    samples: tuple[SampleResult, ...], *, run_id: str = "parent-run-1"
) -> EvalRunResult:
    now = datetime.now(UTC)
    return EvalRunResult(
        run_id=run_id,
        manifest=EvalRunManifest(
            run_name="baseline",
            dataset_ref=DatasetRef(provider="local", dataset_id="qa.jsonl"),
            adapter="gsm8k@1",
            grader="old-grader@1",
            target_name="cli-target",
            concurrency=2,
        ),
        resolved_dataset=ResolvedDataset(dataset_id="qa.jsonl", revision="sha256:rev1"),
        samples=samples,
        summary=RunSummary(total=len(samples)),
        started_at=now,
        finished_at=now,
    )


class _SpyGrader:
    def __init__(self, *, name: str = "spy-grader@1", fail: bool = False) -> None:
        self.name = name
        self.fail = fail
        self.seen: list[tuple[str, object]] = []

    async def grade(self, sample: EvalSample, execution: NormalizedExecutionResult) -> GradeResult:
        self.seen.append((sample.sample_id, execution.output))
        if self.fail:
            raise RuntimeError("grader boom")
        return GradeResult(
            sample_id=sample.sample_id,
            grader=self.name,
            grader_type="exact_match",
            status=GradeStatus.PASS,
            score=1.0,
            hard_gate=True,
            created_at=datetime.now(UTC),
        )


@pytest.mark.asyncio
async def test_rescore_grades_only_completed_and_preserves_non_completed_untouched() -> None:
    s_ok = SampleResult(
        sample=_sample("s-ok", "42"),
        execution=_execution("s-ok", status=ExecutionStatus.COMPLETED, output={"answer": "42"}),
        grade=None,
    )
    s_err = SampleResult(
        sample=_sample("s-err", "42"),
        execution=_execution("s-err", status=ExecutionStatus.ERROR),
        grade=None,
    )
    s_timeout = SampleResult(
        sample=_sample("s-timeout", "42"),
        execution=_execution("s-timeout", status=ExecutionStatus.TIMEOUT),
        grade=None,
    )
    s_cancel = SampleResult(
        sample=_sample("s-cancel", "42"),
        execution=_execution("s-cancel", status=ExecutionStatus.CANCELLED),
        grade=None,
    )
    s_failed = SampleResult(
        sample=_sample("s-failed", "42"),
        execution=_execution("s-failed", status=ExecutionStatus.FAILED),
        grade=None,
    )
    parent = _parent_run((s_ok, s_err, s_timeout, s_cancel, s_failed))
    grader = _SpyGrader(name="new-grader@2")
    events: list[RunEvent] = []

    runner = EvalRunner(id_factory=lambda: "rescored-run-1")
    rescored = await runner.rescore(
        parent, grader, grader_name="new-grader@2", event_sink=events.append
    )

    assert grader.seen == [("s-ok", {"answer": "42"})]
    assert rescored.run_id == "rescored-run-1"
    assert rescored.parent_run_id == "parent-run-1"
    assert rescored.manifest.grader == "new-grader@2"
    assert rescored.summary.total == 5
    assert rescored.summary.passed == 1
    assert rescored.summary.errors == 2  # ERROR + FAILED
    assert rescored.summary.timeouts == 1
    assert rescored.summary.cancelled == 1

    by_id = {item.sample.sample_id: item for item in rescored.samples}
    assert by_id["s-ok"].grade is not None
    assert by_id["s-ok"].grade.status is GradeStatus.PASS
    for non_completed_id in ("s-err", "s-timeout", "s-cancel", "s-failed"):
        assert by_id[non_completed_id].grade is None
        assert by_id[non_completed_id].execution.status is not ExecutionStatus.COMPLETED

    assert not any(isinstance(event, ExecutionCompleted) for event in events)
    assert sum(1 for event in events if isinstance(event, GradeCompleted)) == 1
    assert any(isinstance(event, RunCompleted) for event in events)


@pytest.mark.asyncio
async def test_rescore_reloads_spilled_outputs_from_artifact_store(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "artifacts")
    # Test both JSON-encoded and Python dict literal (str(dict)) spilled payloads.
    ref_json = store.put_bytes(
        json.dumps({"answer": "42"}).encode("utf-8"),
        media_type="application/json",
    )
    ref_literal = store.put_bytes(
        str({"answer": "Paris"}).encode("utf-8"),
        media_type="application/json",
    )

    s1 = SampleResult(
        sample=_sample("s1", "42"),
        execution=_execution("s1", output=None, artifacts={OUTPUT_REF_KEY: ref_json.digest}),
    )
    s2 = SampleResult(
        sample=_sample("s2", "Paris"),
        execution=_execution("s2", output=None, artifacts={OUTPUT_REF_KEY: ref_literal.digest}),
    )
    parent = _parent_run((s1, s2))
    grader = ExactMatchGrader(name="normalized-exact@1", extractor=_extract_answer)

    rescored = await EvalRunner().rescore(
        parent, grader, grader_name="normalized-exact@1", artifact_store=store
    )

    assert rescored.summary.passed == 2
    assert rescored.summary.failed == 0
    # Stored execution on rescored run retains output=None and output_ref (no re-bloat).
    for item in rescored.samples:
        assert item.execution.output is None
        assert OUTPUT_REF_KEY in item.execution.artifacts


@pytest.mark.asyncio
async def test_rescore_does_not_grade_none_for_missing_artifact_or_spill_error(
    tmp_path: Path,
) -> None:
    store = ArtifactStore(tmp_path / "artifacts")
    missing_digest = "sha256:" + "ab" * 32
    s_missing = SampleResult(
        sample=_sample("s-missing", "42"),
        execution=_execution("s-missing", output=None, artifacts={OUTPUT_REF_KEY: missing_digest}),
    )
    s_no_store = SampleResult(
        sample=_sample("s-no-store", "42"),
        execution=_execution("s-no-store", output=None, artifacts={OUTPUT_REF_KEY: missing_digest}),
    )
    s_traversal = SampleResult(
        sample=_sample("s-traversal", "42"),
        execution=_execution(
            "s-traversal", output=None, artifacts={OUTPUT_REF_KEY: "../etc/passwd"}
        ),
    )
    s_spill_err = SampleResult(
        sample=_sample("s-spill-err", "42"),
        execution=_execution(
            "s-spill-err",
            output=None,
            artifacts={
                OUTPUT_SPILL_ERROR_KEY: {
                    "type": "ArtifactStoreLimitExceeded",
                    "code": OUTPUT_SPILL_FAILED_CODE,
                    "message": "too big",
                }
            },
        ),
    )

    grader = _SpyGrader()
    rescored_with_store = await EvalRunner().rescore(
        _parent_run((s_missing, s_traversal, s_spill_err)),
        grader,
        artifact_store=store,
    )
    assert grader.seen == []
    assert rescored_with_store.summary.errors == 3
    for item in rescored_with_store.samples:
        assert item.grade is not None
        assert item.grade.status is GradeStatus.ERROR
        assert item.grade.hard_gate is False

    rescored_without_store = await EvalRunner().rescore(
        _parent_run((s_no_store,)),
        grader,
        artifact_store=None,
    )
    assert grader.seen == []
    assert rescored_without_store.samples[0].grade is not None
    assert rescored_without_store.samples[0].grade.status is GradeStatus.ERROR
    assert rescored_without_store.samples[0].grade.evidence.get("missing_artifact") is True


@pytest.mark.asyncio
async def test_rescore_isolates_grader_exception_and_validates_concurrency() -> None:
    s1 = SampleResult(
        sample=_sample("s1", "42"),
        execution=_execution("s1", output={"answer": "42"}),
    )
    parent = _parent_run((s1,))
    rescored = await EvalRunner().rescore(parent, _SpyGrader(fail=True), grader_name="broken@1")
    assert rescored.summary.errors == 1
    assert rescored.samples[0].grade is not None
    assert rescored.samples[0].grade.status is GradeStatus.ERROR
    assert rescored.samples[0].grade.evidence["grader_error"] == "RuntimeError"

    with pytest.raises(ManifestValidationError, match="concurrency"):
        await EvalRunner().rescore(parent, _SpyGrader(), concurrency=0)


@pytest.mark.asyncio
async def test_rescore_refuses_a_spilled_output_that_was_changed_on_disk(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    store = ArtifactStore(root)
    ref = store.put_bytes(json.dumps({"answer": "41"}).encode(), media_type="application/json")
    (payload,) = root.glob("*.bin")
    payload.write_bytes(json.dumps({"answer": "42"}).encode())
    sample = SampleResult(
        sample=_sample("s1", "42"),
        execution=_execution("s1", output=None, artifacts={OUTPUT_REF_KEY: ref.digest}),
    )

    rescored = await EvalRunner().rescore(
        _parent_run((sample,)),
        ExactMatchGrader(name="normalized-exact@1", extractor=_extract_answer),
        artifact_store=store,
    )

    grade = rescored.samples[0].grade
    assert grade is not None
    assert grade.status is GradeStatus.ERROR
