"""A cancelled runner preserves completed work and requires an explicit retry."""

from __future__ import annotations

import asyncio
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
    def __init__(self, count: int = 2) -> None:
        self._count = count

    async def resolve(self, ref: DatasetRef) -> ResolvedDataset:
        return ResolvedDataset(dataset_id=ref.dataset_id, revision="sha256:fixture")

    async def iter_records(
        self, dataset: ResolvedDataset, *, offset: int = 0, limit: int | None = None
    ) -> AsyncIterator[SourceRecord]:
        if self._count == 2:
            records = (
                SourceRecord(row_id="one", data={"answer": "one"}, digest="sha256:one"),
                SourceRecord(row_id="two", data={"answer": "two"}, digest="sha256:two"),
            )
        else:
            records = tuple(
                SourceRecord(
                    row_id=f"sample-{i:03d}",
                    data={"answer": f"ans-{i}"},
                    digest=f"sha256:{i:064x}",
                )
                for i in range(self._count)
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


class _FastConcurrentTarget:
    async def execute(
        self, sample: EvalSample, *, attempt: int, timeout_seconds: float | None
    ) -> NormalizedExecutionResult:
        await asyncio.sleep(0.002)
        now = datetime.now(UTC)
        return NormalizedExecutionResult(
            sample_id=sample.sample_id,
            attempt=attempt,
            status=ExecutionStatus.COMPLETED,
            output={"answer": sample.reference},
            started_at=now,
            finished_at=now,
        )


def _manifest(*, concurrency: int = 1) -> EvalRunManifest:
    return EvalRunManifest(
        run_name="checkpoint",
        dataset_ref=DatasetRef(provider="local", dataset_id="fixture.jsonl"),
        adapter="fixture",
        grader="fixture",
        target_name="fixture",
        concurrency=concurrency,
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
    async with RunCheckpoint(checkpoint_dir) as checkpoint:
        task = asyncio.create_task(runner.run(_manifest(), checkpoint=checkpoint))
        await asyncio.wait_for(target.second_started.wait(), timeout=2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert set(await checkpoint.completed()) == {("one", 1)}

    async with RunCheckpoint(checkpoint_dir, resume=True) as checkpoint:
        with pytest.raises(ManifestValidationError, match="interrupted"):
            await checkpoint.begin(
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


@pytest.mark.asyncio
async def test_concurrent_checkpointed_run_batches_commits_without_blocking_event_loop(
    tmp_path: Path,
) -> None:
    sample_count = 64
    runner = EvalRunner(
        catalog=_Catalog(count=sample_count),
        adapters={"fixture": _Adapter()},
        targets={"fixture": _FastConcurrentTarget()},
        graders={"fixture": _Grader()},
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
    )
    checkpoint_dir = tmp_path / "checkpoint"
    lags_ms: list[float] = []
    stop = asyncio.Event()

    async def _probe_loop() -> None:
        interval = 0.002
        while not stop.is_set():
            t0 = time.perf_counter()
            await asyncio.sleep(interval)
            lags_ms.append(max(0.0, (time.perf_counter() - t0 - interval) * 1000.0))

    probe = asyncio.create_task(_probe_loop())
    try:
        async with RunCheckpoint(
            checkpoint_dir, batch_size=32, flush_interval_seconds=0.15
        ) as checkpoint:
            commits = 0
            orig_commit = checkpoint.connection.commit

            async def _counting_commit() -> None:
                nonlocal commits
                commits += 1
                await orig_commit()

            checkpoint.connection.commit = _counting_commit  # type: ignore[method-assign]
            result = await runner.run(_manifest(concurrency=16), checkpoint=checkpoint)
    finally:
        stop.set()
        await probe

    assert len(result.samples) == sample_count
    # 64 attempts = 128 start/save ops; with batch_size=32, commits are dramatically
    # lower than the legacy 2 * sample_count + 1 = 129 commits.
    assert commits < sample_count // 2
    assert lags_ms
    # Average stall per attempt stays well below 10 ms.
    assert max(lags_ms) / sample_count < 10.0

    # Verify all 64 samples are durably persisted and resumable.
    async with RunCheckpoint(checkpoint_dir, resume=True) as checkpoint:
        assert len(await checkpoint.completed()) == sample_count
