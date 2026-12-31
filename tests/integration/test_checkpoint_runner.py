"""A cancelled runner preserves completed work and requires an explicit retry."""

from __future__ import annotations

import asyncio
import threading
import time
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import pytest

from agentic_evalkit.artifacts import ArtifactStore
from agentic_evalkit.checkpoints import RunCheckpoint
from agentic_evalkit.errors import ManifestValidationError
from agentic_evalkit.models import (
    DatasetRef,
    EvalRunManifest,
    EvalSample,
    ExecutionStatus,
    GradeResult,
    GradeStatus,
    NormalizedExecutionResult,
    ResolvedDataset,
    SourceRecord,
)
from agentic_evalkit.runner import EvalRunner

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path


class _Catalog:
    async def resolve(self, ref: DatasetRef) -> ResolvedDataset:
        return ResolvedDataset(dataset_id=ref.dataset_id, revision="sha256:fixture")

    async def iter_records(
        self, dataset: ResolvedDataset, *, offset: int = 0, limit: int | None = None
    ) -> AsyncIterator[SourceRecord]:
        records = (
            SourceRecord(row_id="one", data={"answer": "one"}, digest="sha256:one"),
            SourceRecord(row_id="two", data={"answer": "two"}, digest="sha256:two"),
        )
        for record in records[offset:limit]:
            yield record


class _Adapter:
    def prepare(self, record: SourceRecord) -> EvalSample:
        return EvalSample(
            sample_id=record.row_id,
            input={},
            reference=record.data["answer"],
            source_digest=record.digest,
            adapter="fixture",
        )


class _Grader:
    async def grade(self, sample: EvalSample, execution: NormalizedExecutionResult) -> GradeResult:
        return GradeResult(
            sample_id=sample.sample_id,
            grader="fixture",
            status=GradeStatus.PASS,
            score=1.0,
            created_at=datetime.now(UTC),
        )


class _Target:
    def __init__(self) -> None:
        self.first_complete = asyncio.Event()
        self.second_started = asyncio.Event()
        self.release = asyncio.Event()
        self.calls: list[str] = []

    async def execute(
        self, sample: EvalSample, *, attempt: int, timeout_seconds: float | None
    ) -> NormalizedExecutionResult:
        self.calls.append(sample.sample_id)
        if sample.sample_id == "two":
            self.second_started.set()
            await self.release.wait()
        now = datetime.now(UTC)
        result = NormalizedExecutionResult(
            sample_id=sample.sample_id,
            attempt=attempt,
            status=ExecutionStatus.COMPLETED,
            output={"answer": sample.reference},
            started_at=now,
            finished_at=now,
        )
        if sample.sample_id == "one":
            self.first_complete.set()
        return result


def _manifest() -> EvalRunManifest:
    return EvalRunManifest(
        run_name="checkpoint",
        dataset_ref=DatasetRef(provider="local", dataset_id="fixture.jsonl"),
        adapter="fixture",
        grader="fixture",
        target_name="fixture",
        concurrency=1,
    )


@pytest.mark.asyncio
async def test_cancelled_run_does_not_replay_completed_attempts_without_opt_in(
    tmp_path: Path,
) -> None:
    target = _Target()
    runner = EvalRunner(
        catalog=_Catalog(),
        adapters={"fixture": _Adapter()},
        targets={"fixture": target},
        graders={"fixture": _Grader()},
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
    )
    checkpoint_dir = tmp_path / "checkpoint"
    with RunCheckpoint(checkpoint_dir) as checkpoint:
        task = asyncio.create_task(runner.run(_manifest(), checkpoint=checkpoint))
        await asyncio.wait_for(target.second_started.wait(), timeout=2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert set(checkpoint.completed()) == {("one", 1)}

    with (
        RunCheckpoint(checkpoint_dir, resume=True) as checkpoint,
        pytest.raises(ManifestValidationError, match="interrupted"),
    ):
        checkpoint.begin(
            _manifest(),
            ResolvedDataset(dataset_id="fixture.jsonl", revision="sha256:fixture"),
            (
                _Adapter().prepare(
                    SourceRecord(row_id="one", data={"answer": "one"}, digest="sha256:one")
                ),
                _Adapter().prepare(
                    SourceRecord(row_id="two", data={"answer": "two"}, digest="sha256:two")
                ),
            ),
        )


class _MultiCatalog:
    def __init__(self, count: int) -> None:
        self._count = count

    async def resolve(self, ref: DatasetRef) -> ResolvedDataset:
        return ResolvedDataset(dataset_id=ref.dataset_id, revision="sha256:multi")

    async def iter_records(
        self, dataset: ResolvedDataset, *, offset: int = 0, limit: int | None = None
    ) -> AsyncIterator[SourceRecord]:
        end = self._count if limit is None else min(self._count, offset + limit)
        for index in range(offset, end):
            yield SourceRecord(
                row_id=f"s{index}",
                data={"answer": f"ans-{index}"},
                digest=f"sha256:{index}",
            )


class _ConcurrentTarget:
    def __init__(self, delay_seconds: float = 0.01) -> None:
        self._delay_seconds = delay_seconds

    async def execute(
        self, sample: EvalSample, *, attempt: int, timeout_seconds: float | None
    ) -> NormalizedExecutionResult:
        await asyncio.sleep(self._delay_seconds)
        now = datetime.now(UTC)
        return NormalizedExecutionResult(
            sample_id=sample.sample_id,
            attempt=attempt,
            status=ExecutionStatus.COMPLETED,
            output={"answer": sample.reference, "token": "sk-abcdefghijklmnopqrstuv"},
            started_at=now,
            finished_at=now,
        )


@pytest.mark.asyncio
async def test_checkpoint_writes_do_not_block_concurrent_event_loop_heartbeat(
    tmp_path: Path,
) -> None:
    sample_count = 16
    runner = EvalRunner(
        catalog=_MultiCatalog(sample_count),
        adapters={"fixture": _Adapter()},
        targets={"fixture": _ConcurrentTarget(delay_seconds=0.01)},
        graders={"fixture": _Grader()},
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
    )
    manifest = _manifest().model_copy(update={"concurrency": 4})
    checkpoint_dir = tmp_path / "checkpoint"

    with RunCheckpoint(checkpoint_dir) as checkpoint:
        # Inject a 120 ms stall into the writer thread via a queued operation
        # while the heartbeat task runs on the asyncio event loop. If SQLite
        # work ran on the event loop, this delay would freeze the heartbeat.
        ticks_during_slow_write = 0
        stop_slow_hb = False

        async def _slow_write_heartbeat() -> None:
            nonlocal ticks_during_slow_write
            while not stop_slow_hb:
                await asyncio.sleep(0.005)
                ticks_during_slow_write += 1

        hb_slow = asyncio.create_task(_slow_write_heartbeat())
        await checkpoint._call_async(lambda _conn: time.sleep(0.12))
        stop_slow_hb = True
        await hb_slow
        assert ticks_during_slow_write >= 5

        # Now run a concurrent evaluation with checkpointing active and verify
        # the heartbeat continues ticking smoothly without stalling the loop.
        run_ticks = 0
        stop_run_hb = False

        async def _run_heartbeat() -> None:
            nonlocal run_ticks
            while not stop_run_hb:
                await asyncio.sleep(0.005)
                run_ticks += 1

        hb_run = asyncio.create_task(_run_heartbeat())
        run_result = await runner.run(manifest, checkpoint=checkpoint)
        stop_run_hb = True
        await hb_run

        assert len(run_result.samples) == sample_count
        assert run_ticks >= 4
        completed = checkpoint.completed()
        assert len(completed) == sample_count
        for saved in completed.values():
            assert "abcdefghijklmnopqrstuv" not in saved.model_dump_json()

    # Verify clean writer thread shutdown after exiting RunCheckpoint.
    writer_threads = [
        t for t in threading.enumerate() if t.name == "agentic-evalkit-checkpoint-writer"
    ]
    assert writer_threads == []


class _CountingTarget:
    def __init__(self, *, fail_sample_id: str | None = None) -> None:
        self.calls: list[str] = []
        self._fail_sample_id = fail_sample_id

    async def execute(
        self, sample: EvalSample, *, attempt: int, timeout_seconds: float | None
    ) -> NormalizedExecutionResult:
        self.calls.append(sample.sample_id)
        now = datetime.now(UTC)
        if sample.sample_id == self._fail_sample_id:
            return NormalizedExecutionResult(
                sample_id=sample.sample_id,
                attempt=attempt,
                status=ExecutionStatus.TIMEOUT,
                output=None,
                started_at=now,
                finished_at=now,
            )
        return NormalizedExecutionResult(
            sample_id=sample.sample_id,
            attempt=attempt,
            status=ExecutionStatus.COMPLETED,
            output={"answer": sample.reference},
            started_at=now,
            finished_at=now,
        )


class _TaggedGrader:
    def __init__(self, name: str, *, status: GradeStatus, score: float) -> None:
        self.name = name
        self._status = status
        self._score = score
        self.calls: list[str] = []

    async def grade(self, sample: EvalSample, execution: NormalizedExecutionResult) -> GradeResult:
        self.calls.append(sample.sample_id)
        return GradeResult(
            sample_id=sample.sample_id,
            grader=self.name,
            status=self._status,
            score=self._score,
            created_at=datetime.now(UTC),
        )


@pytest.mark.asyncio
async def test_checkpoint_resume_with_changed_grader_reuses_executions(tmp_path: Path) -> None:
    checkpoint_dir = tmp_path / "checkpoint"
    artifacts_dir = tmp_path / "artifacts"

    target_a = _CountingTarget(fail_sample_id="two")
    grader_a = _TaggedGrader("grader-a", status=GradeStatus.PASS, score=1.0)
    runner_a = EvalRunner(
        catalog=_Catalog(),
        adapters={"fixture": _Adapter()},
        targets={"fixture": target_a},
        graders={"grader-a": grader_a},
        artifact_store=ArtifactStore(artifacts_dir),
    )
    manifest_a = _manifest().model_copy(update={"grader": "grader-a"})
    with RunCheckpoint(checkpoint_dir) as checkpoint:
        result_a = await runner_a.run(manifest_a, checkpoint=checkpoint)

    assert target_a.calls == ["one", "two"]
    assert grader_a.calls == ["one"]
    assert result_a.summary.passed == 1
    assert result_a.summary.timeouts == 1

    # Resume with grader B: zero target calls, COMPLETED sample re-graded, TIMEOUT untouched.
    target_b = _CountingTarget(fail_sample_id="two")
    grader_b = _TaggedGrader("grader-b", status=GradeStatus.FAIL, score=0.0)
    runner_b = EvalRunner(
        catalog=_Catalog(),
        adapters={"fixture": _Adapter()},
        targets={"fixture": target_b},
        graders={"grader-b": grader_b},
        artifact_store=ArtifactStore(artifacts_dir),
    )
    manifest_b = _manifest().model_copy(update={"grader": "grader-b"})
    with RunCheckpoint(checkpoint_dir, resume=True) as checkpoint:
        result_b = await runner_b.run(manifest_b, checkpoint=checkpoint)

    assert target_b.calls == []
    assert grader_b.calls == ["one"]
    assert result_b.summary.failed == 1
    assert result_b.summary.timeouts == 1
    by_id = {item.sample.sample_id: item for item in result_b.samples}
    assert by_id["one"].grade is not None
    assert by_id["one"].grade.grader == "grader-b"
    assert by_id["one"].grade.status is GradeStatus.FAIL
    assert by_id["two"].execution.status is ExecutionStatus.TIMEOUT
    assert by_id["two"].grade is None

    # Resuming again with grader B skips both execution and grading.
    grader_b_repeat = _TaggedGrader("grader-b", status=GradeStatus.PASS, score=1.0)
    runner_b_repeat = EvalRunner(
        catalog=_Catalog(),
        adapters={"fixture": _Adapter()},
        targets={"fixture": target_b},
        graders={"grader-b": grader_b_repeat},
        artifact_store=ArtifactStore(artifacts_dir),
    )
    with RunCheckpoint(checkpoint_dir, resume=True) as checkpoint:
        result_repeat = await runner_b_repeat.run(manifest_b, checkpoint=checkpoint)

    assert target_b.calls == []
    assert grader_b_repeat.calls == []
    assert result_repeat.summary.failed == 1
