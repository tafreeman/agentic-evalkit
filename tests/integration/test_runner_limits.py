"""Integration tests for EvalRunner run-level limits, concurrency, and checkpoint resume."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

import pytest

from agentic_evalkit.artifacts import ArtifactStore
from agentic_evalkit.checkpoints import RunCheckpoint
from agentic_evalkit.events import RunEvent, RunLimitReached
from agentic_evalkit.models import (
    DatasetRef,
    EvalRunManifest,
    EvalSample,
    ExecutionStatus,
    GradeResult,
    GradeStatus,
    NormalizedExecutionResult,
    ResolvedDataset,
    RunLimitKind,
    RunLimits,
    SourceRecord,
)
from agentic_evalkit.runner import EvalRunner
from agentic_evalkit.stats import aggregate_run

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path


class _FixedCatalog:
    def __init__(self, count: int) -> None:
        self._records = tuple(
            SourceRecord(
                row_id=f"s{i}",
                data={"answer": f"ans-{i}"},
                digest=f"sha256:s{i}",
            )
            for i in range(count)
        )

    async def resolve(self, ref: DatasetRef) -> ResolvedDataset:
        return ResolvedDataset(dataset_id=ref.dataset_id, revision="sha256:fixture")

    async def iter_records(
        self, dataset: ResolvedDataset, *, offset: int = 0, limit: int | None = None
    ) -> AsyncIterator[SourceRecord]:
        end = None if limit is None else offset + limit
        for record in self._records[offset:end]:
            yield record


class _Adapter:
    def prepare(self, record: SourceRecord) -> EvalSample:
        return EvalSample(
            sample_id=record.row_id,
            input={"id": record.row_id},
            reference=str(record.data["answer"]),
            source_digest=record.digest,
            adapter="fixture@1",
        )


class _PassGrader:
    async def grade(self, sample: EvalSample, execution: NormalizedExecutionResult) -> GradeResult:
        return GradeResult(
            sample_id=sample.sample_id,
            grader="fixture@1",
            status=GradeStatus.PASS,
            score=1.0,
            created_at=datetime.now(UTC),
        )


class _ConfigurableTarget:
    def __init__(
        self,
        *,
        cost_usd: float | None = None,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        fail_ids: set[str] | None = None,
        delay_by_id: dict[str, float] | None = None,
    ) -> None:
        self.cost_usd = cost_usd
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.fail_ids = fail_ids or set()
        self.delay_by_id = delay_by_id or {}
        self.calls: list[tuple[str, int]] = []

    async def execute(
        self, sample: EvalSample, *, attempt: int, timeout_seconds: float | None
    ) -> NormalizedExecutionResult:
        del timeout_seconds
        self.calls.append((sample.sample_id, attempt))
        delay = self.delay_by_id.get(sample.sample_id, 0.0)
        if delay > 0:
            await asyncio.sleep(delay)
        if sample.sample_id in self.fail_ids:
            raise RuntimeError(f"boom on {sample.sample_id}")
        now = datetime.now(UTC)
        return NormalizedExecutionResult(
            sample_id=sample.sample_id,
            attempt=attempt,
            output={"answer": sample.reference},
            cost_usd=self.cost_usd,
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            status=ExecutionStatus.COMPLETED,
            started_at=now,
            finished_at=now,
        )


def _manifest(*, concurrency: int = 1, attempts: int = 1) -> EvalRunManifest:
    return EvalRunManifest(
        run_name="limits-run",
        dataset_ref=DatasetRef(provider="local", dataset_id="fixture.jsonl"),
        adapter="fixture@1",
        grader="fixture@1",
        target_name="target",
        concurrency=concurrency,
        attempts=attempts,
        sampling={"attempts": attempts},
    )


async def test_cost_limit_halts_and_preserves_summary_and_aggregate(tmp_path: Path) -> None:
    target = _ConfigurableTarget(cost_usd=2.5)
    runner = EvalRunner(
        catalog=_FixedCatalog(5),
        adapters={"fixture@1": _Adapter()},
        targets={"target": target},
        graders={"fixture@1": _PassGrader()},
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
    )
    seen_events: list[RunEvent] = []
    result = await runner.run(
        _manifest(concurrency=1),
        event_sink=seen_events.append,
        limits=RunLimits(cost_limit_usd=5.0),
    )

    assert [s.sample.sample_id for s in result.samples] == ["s0", "s1"]
    assert result.halt_reason is not None
    assert result.halt_reason.limit_kind is RunLimitKind.COST
    assert result.halt_reason.threshold == 5.0
    assert result.halt_reason.observed == 5.0
    assert result.halt_reason.skipped_attempts == 3

    limit_events = [e for e in seen_events if isinstance(e, RunLimitReached)]
    assert len(limit_events) == 1
    assert limit_events[0].limit_kind is RunLimitKind.COST

    # Skipped attempts are never folded into failed or errors.
    assert result.summary.total == 2
    assert result.summary.passed == 2
    assert result.summary.failed == 0
    assert result.summary.errors == 0
    agg = aggregate_run(result)
    assert agg.total == 2
    assert agg.passed == 2
    assert agg.failed == 0
    assert agg.errors == 0


async def test_token_limit_halts_cleanly(tmp_path: Path) -> None:
    target = _ConfigurableTarget(input_tokens=60, output_tokens=40)
    runner = EvalRunner(
        catalog=_FixedCatalog(5),
        adapters={"fixture@1": _Adapter()},
        targets={"target": target},
        graders={"fixture@1": _PassGrader()},
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
    )
    result = await runner.run(_manifest(concurrency=1), limits=RunLimits(token_limit=200))
    assert len(result.samples) == 2
    assert result.halt_reason is not None
    assert result.halt_reason.limit_kind is RunLimitKind.TOKENS
    assert result.halt_reason.threshold == 200
    assert result.halt_reason.observed == 200
    assert result.halt_reason.skipped_attempts == 3


async def test_time_limit_halts_with_deterministic_clock(tmp_path: Path) -> None:
    now = [datetime(2026, 8, 1, 12, 0, 0, tzinfo=UTC)]

    def _clock() -> datetime:
        return now[0]

    class _TickingTarget(_ConfigurableTarget):
        async def execute(
            self, sample: EvalSample, *, attempt: int, timeout_seconds: float | None
        ) -> NormalizedExecutionResult:
            now[0] = now[0] + timedelta(seconds=6.0)
            return await super().execute(sample, attempt=attempt, timeout_seconds=timeout_seconds)

    target = _TickingTarget()
    runner = EvalRunner(
        catalog=_FixedCatalog(5),
        adapters={"fixture@1": _Adapter()},
        targets={"target": target},
        graders={"fixture@1": _PassGrader()},
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
        clock=_clock,
    )
    result = await runner.run(_manifest(concurrency=1), limits=RunLimits(time_limit_seconds=10.0))
    assert [s.sample.sample_id for s in result.samples] == ["s0", "s1"]
    assert result.halt_reason is not None
    assert result.halt_reason.limit_kind is RunLimitKind.TIME
    assert result.halt_reason.threshold == 10.0
    assert result.halt_reason.observed == 12.0
    assert result.halt_reason.skipped_attempts == 3


@pytest.mark.parametrize(
    ("fail_on_error", "expected_kind", "expected_completed", "expected_skipped"),
    [
        (2, RunLimitKind.ERROR_COUNT, 2, 3),
        (0.4, RunLimitKind.ERROR_RATE, 2, 3),
    ],
)
async def test_fail_on_error_count_and_rate(
    tmp_path: Path,
    fail_on_error: int | float,
    expected_kind: RunLimitKind,
    expected_completed: int,
    expected_skipped: int,
) -> None:
    target = _ConfigurableTarget(fail_ids={"s0", "s1", "s2", "s3", "s4"})
    runner = EvalRunner(
        catalog=_FixedCatalog(5),
        adapters={"fixture@1": _Adapter()},
        targets={"target": target},
        graders={"fixture@1": _PassGrader()},
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
    )
    result = await runner.run(
        _manifest(concurrency=1), limits=RunLimits(fail_on_error=fail_on_error)
    )
    assert len(result.samples) == expected_completed
    assert result.summary.errors == expected_completed
    assert result.summary.failed == 0
    assert result.halt_reason is not None
    assert result.halt_reason.limit_kind is expected_kind
    assert result.halt_reason.skipped_attempts == expected_skipped


async def test_in_flight_attempts_finish_and_preserve_deterministic_order(tmp_path: Path) -> None:
    # concurrency=2: s0 and s1 both start; s0 finishes faster and hits cost limit,
    # while s1 is already in-flight and must finish cleanly (not cancelled).
    # s2, s3, s4 must be skipped.
    target = _ConfigurableTarget(
        cost_usd=5.0,
        delay_by_id={"s0": 0.01, "s1": 0.05},
    )
    runner = EvalRunner(
        catalog=_FixedCatalog(5),
        adapters={"fixture@1": _Adapter()},
        targets={"target": target},
        graders={"fixture@1": _PassGrader()},
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
    )
    seen_events: list[RunEvent] = []
    result = await runner.run(
        _manifest(concurrency=2),
        event_sink=seen_events.append,
        limits=RunLimits(cost_limit_usd=5.0),
    )

    # Both in-flight attempts completed in deterministic plan order [s0, s1].
    assert [s.sample.sample_id for s in result.samples] == ["s0", "s1"]
    assert result.halt_reason is not None
    assert result.halt_reason.limit_kind is RunLimitKind.COST
    assert result.halt_reason.skipped_attempts == 3
    assert sum(1 for e in seen_events if isinstance(e, RunLimitReached)) == 1


async def test_checkpoint_resume_with_higher_cost_and_time_limits(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "ckpt"
    manifest = _manifest(concurrency=1)

    target1 = _ConfigurableTarget(cost_usd=2.5)
    runner1 = EvalRunner(
        catalog=_FixedCatalog(4),
        adapters={"fixture@1": _Adapter()},
        targets={"target": target1},
        graders={"fixture@1": _PassGrader()},
        artifact_store=ArtifactStore(tmp_path / "artifacts1"),
    )
    with RunCheckpoint(ckpt_dir) as ckpt:
        first = await runner1.run(manifest, checkpoint=ckpt, limits=RunLimits(cost_limit_usd=5.0))
    assert [s.sample.sample_id for s in first.samples] == ["s0", "s1"]
    assert first.halt_reason is not None
    assert first.halt_reason.skipped_attempts == 2

    # Resume with higher cost_limit_usd and time_limit_seconds without retry_interrupted.
    target2 = _ConfigurableTarget(cost_usd=2.5)
    runner2 = EvalRunner(
        catalog=_FixedCatalog(4),
        adapters={"fixture@1": _Adapter()},
        targets={"target": target2},
        graders={"fixture@1": _PassGrader()},
        artifact_store=ArtifactStore(tmp_path / "artifacts2"),
    )
    with RunCheckpoint(ckpt_dir, resume=True) as ckpt:
        resumed = await runner2.run(
            manifest,
            checkpoint=ckpt,
            limits=RunLimits(cost_limit_usd=15.0, time_limit_seconds=60.0),
        )
    assert [s.sample.sample_id for s in resumed.samples] == ["s0", "s1", "s2", "s3"]
    assert target2.calls == [("s2", 1), ("s3", 1)]
    assert resumed.halt_reason is None
    assert resumed.summary.total == 4
    assert resumed.summary.passed == 4
