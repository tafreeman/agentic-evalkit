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


class _FiveSampleCatalog:
    def __init__(self, sample_ids: tuple[str, ...]) -> None:
        self._sample_ids = sample_ids

    async def resolve(self, ref: DatasetRef) -> ResolvedDataset:
        return ResolvedDataset(dataset_id=ref.dataset_id, revision="sha256:five")

    async def iter_records(
        self, dataset: ResolvedDataset, *, offset: int = 0, limit: int | None = None
    ) -> AsyncIterator[SourceRecord]:
        end = len(self._sample_ids) if limit is None else min(len(self._sample_ids), offset + limit)
        for sample_id in self._sample_ids[offset:end]:
            yield SourceRecord(
                row_id=sample_id,
                data={"answer": sample_id},
                digest=f"sha256:{sample_id}",
            )


class _MixedTarget:
    def __init__(
        self,
        *,
        fail_ids: set[str],
        timeout_ids: set[str],
        cost_by_id: dict[str, float] | None = None,
        tokens_by_id: dict[str, int] | None = None,
    ) -> None:
        self.fail_ids = fail_ids
        self.timeout_ids = timeout_ids
        self.cost_by_id = cost_by_id or {}
        self.tokens_by_id = tokens_by_id or {}
        self.calls: list[str] = []

    async def execute(
        self, sample: EvalSample, *, attempt: int, timeout_seconds: float | None
    ) -> NormalizedExecutionResult:
        self.calls.append(sample.sample_id)
        now = datetime.now(UTC)
        cost = self.cost_by_id.get(sample.sample_id)
        tokens = self.tokens_by_id.get(sample.sample_id)
        if sample.sample_id in self.fail_ids:
            return NormalizedExecutionResult(
                sample_id=sample.sample_id,
                attempt=attempt,
                status=ExecutionStatus.ERROR,
                started_at=now,
                finished_at=now,
                cost_usd=cost,
                input_tokens=tokens,
                error={"message": "transient error"},
            )
        if sample.sample_id in self.timeout_ids:
            return NormalizedExecutionResult(
                sample_id=sample.sample_id,
                attempt=attempt,
                status=ExecutionStatus.TIMEOUT,
                started_at=now,
                finished_at=now,
                cost_usd=cost,
                input_tokens=tokens,
                error={"message": "timed out"},
            )
        return NormalizedExecutionResult(
            sample_id=sample.sample_id,
            attempt=attempt,
            status=ExecutionStatus.COMPLETED,
            output={"answer": sample.reference},
            started_at=now,
            finished_at=now,
            cost_usd=cost,
            input_tokens=tokens,
        )


class _MixedGrader:
    def __init__(self, *, fail_ids: set[str], error_ids: set[str]) -> None:
        self.fail_ids = fail_ids
        self.error_ids = error_ids
        self.calls: list[str] = []

    async def grade(self, sample: EvalSample, execution: NormalizedExecutionResult) -> GradeResult:
        self.calls.append(sample.sample_id)
        if sample.sample_id in self.error_ids:
            status = GradeStatus.ERROR
            score = None
        elif sample.sample_id in self.fail_ids:
            status = GradeStatus.FAIL
            score = 0.0
        else:
            status = GradeStatus.PASS
            score = 1.0
        return GradeResult(
            sample_id=sample.sample_id,
            grader="fixture",
            status=status,
            score=score,
            created_at=datetime.now(UTC),
        )


@pytest.mark.asyncio
async def test_retry_errors_reexecutes_only_operational_errors_and_preserves_graded_attempts(
    tmp_path: Path,
) -> None:
    sample_ids = ("s_pass", "s_fail", "s_err", "s_timeout", "s_grade_err")
    catalog = _FiveSampleCatalog(sample_ids)
    checkpoint_dir = tmp_path / "checkpoint"

    first_target = _MixedTarget(fail_ids={"s_err"}, timeout_ids={"s_timeout"})
    first_grader = _MixedGrader(fail_ids={"s_fail"}, error_ids={"s_grade_err"})
    first_runner = EvalRunner(
        catalog=catalog,
        adapters={"fixture": _Adapter()},
        targets={"fixture": first_target},
        graders={"fixture": first_grader},
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
    )
    with RunCheckpoint(checkpoint_dir) as checkpoint:
        first_result = await first_runner.run(_manifest(), checkpoint=checkpoint)

    by_id_first = {item.sample.sample_id: item for item in first_result.samples}
    assert first_result.summary.passed == 1
    assert first_result.summary.failed == 1
    assert first_result.summary.errors == 2
    assert first_result.summary.timeouts == 1

    # Plain resume skips all saved attempts.
    plain_target = _MixedTarget(fail_ids=set(), timeout_ids=set())
    plain_grader = _MixedGrader(fail_ids={"s_fail"}, error_ids=set())
    plain_runner = EvalRunner(
        catalog=catalog,
        adapters={"fixture": _Adapter()},
        targets={"fixture": plain_target},
        graders={"fixture": plain_grader},
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
    )
    with RunCheckpoint(checkpoint_dir, resume=True) as checkpoint:
        plain_result = await plain_runner.run(_manifest(), checkpoint=checkpoint)
    assert plain_target.calls == []
    assert plain_grader.calls == []
    assert plain_result.summary.errors == 2
    assert plain_result.summary.timeouts == 1

    # Resume with retry_errors re-runs only operational errors and keeps graded results intact.
    retry_target = _MixedTarget(fail_ids=set(), timeout_ids=set())
    retry_grader = _MixedGrader(fail_ids={"s_fail"}, error_ids=set())
    retry_runner = EvalRunner(
        catalog=catalog,
        adapters={"fixture": _Adapter()},
        targets={"fixture": retry_target},
        graders={"fixture": retry_grader},
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
    )
    with RunCheckpoint(checkpoint_dir, resume=True, retry_errors=True) as checkpoint:
        retry_result = await retry_runner.run(_manifest(), checkpoint=checkpoint)
        executions = dict(
            checkpoint.connection.execute("SELECT sample_id, executions FROM attempts").fetchall()
        )

    assert retry_target.calls == ["s_err", "s_timeout", "s_grade_err"]
    assert retry_grader.calls == ["s_err", "s_timeout", "s_grade_err"]
    assert retry_result.summary.passed == 4
    assert retry_result.summary.failed == 1
    assert retry_result.summary.errors == 0
    assert retry_result.summary.timeouts == 0

    by_id_retry = {item.sample.sample_id: item for item in retry_result.samples}
    assert by_id_retry["s_pass"] == by_id_first["s_pass"]
    assert by_id_retry["s_fail"] == by_id_first["s_fail"]
    assert executions == {
        "s_pass": 1,
        "s_fail": 1,
        "s_err": 2,
        "s_timeout": 2,
        "s_grade_err": 2,
    }


@pytest.mark.asyncio
async def test_retry_errors_seeds_run_limits_only_from_preserved_attempts(
    tmp_path: Path,
) -> None:
    from agentic_evalkit.models import RunLimits

    sample_ids = ("s_ok", "s_err_1", "s_err_2")
    catalog = _FiveSampleCatalog(sample_ids)
    checkpoint_dir = tmp_path / "checkpoint"

    # First run: s_ok passes (cost=2.0, tokens=100), s_err_1 errors (cost=5.0, tokens=500)
    # and trips fail_on_error=1, skipping s_err_2.
    first_target = _MixedTarget(
        fail_ids={"s_err_1", "s_err_2"},
        timeout_ids=set(),
        cost_by_id={"s_ok": 2.0, "s_err_1": 5.0, "s_err_2": 5.0},
        tokens_by_id={"s_ok": 100, "s_err_1": 500, "s_err_2": 500},
    )
    first_runner = EvalRunner(
        catalog=catalog,
        adapters={"fixture": _Adapter()},
        targets={"fixture": first_target},
        graders={"fixture": _Grader()},
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
    )
    with RunCheckpoint(checkpoint_dir) as checkpoint:
        first_result = await first_runner.run(
            _manifest(), checkpoint=checkpoint, limits=RunLimits(fail_on_error=1)
        )
    assert first_result.halt_reason is not None
    assert first_target.calls == ["s_ok", "s_err_1"]

    # On retry_errors resume, s_err_1 is reset so its prior error, cost (5.0), and tokens (500)
    # must NOT seed RunLimitController. Only s_ok (cost=2.0, tokens=100, errors=0) is seeded.
    retry_target = _MixedTarget(
        fail_ids=set(),
        timeout_ids=set(),
        cost_by_id={"s_err_1": 1.5, "s_err_2": 1.5},
        tokens_by_id={"s_err_1": 50, "s_err_2": 50},
    )
    retry_runner = EvalRunner(
        catalog=catalog,
        adapters={"fixture": _Adapter()},
        targets={"fixture": retry_target},
        graders={"fixture": _Grader()},
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
    )
    with RunCheckpoint(checkpoint_dir, resume=True, retry_errors=True) as checkpoint:
        retry_result = await retry_runner.run(
            _manifest(),
            checkpoint=checkpoint,
            limits=RunLimits(fail_on_error=1, cost_limit_usd=6.0, token_limit=300),
        )
    assert retry_result.halt_reason is None
    assert retry_target.calls == ["s_err_1", "s_err_2"]
    assert retry_result.summary.passed == 3
    assert retry_result.summary.errors == 0
