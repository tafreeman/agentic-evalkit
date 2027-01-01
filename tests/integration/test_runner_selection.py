"""Integration tests for runner-side sample_id and predicate filtering."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING

import pytest

from agentic_evalkit.artifacts import ArtifactStore
from agentic_evalkit.checkpoints import RunCheckpoint
from agentic_evalkit.errors import DatasetIntegrityError, ManifestValidationError
from agentic_evalkit.models import (
    DatasetRef,
    DatasetSelection,
    EvalRunManifest,
    EvalSample,
    ExecutionStatus,
    GradeResult,
    GradeStatus,
    NormalizedExecutionResult,
    ResolvedDataset,
    SamplingPolicy,
    SourceRecord,
)
from agentic_evalkit.runner import EvalRunner
from agentic_evalkit.stats import compare_runs

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path


class _TrackingCatalog:
    """Fake catalog that records how many rows were yielded to verify early stopping."""

    def __init__(self, records: tuple[SourceRecord, ...]) -> None:
        self._records = records
        self.resolve_calls = 0
        self.yielded_row_ids: list[str] = []

    async def resolve(self, ref: DatasetRef) -> ResolvedDataset:
        self.resolve_calls += 1
        return ResolvedDataset(
            dataset_id=ref.dataset_id,
            revision="sha256:" + "a" * 64,
            config=ref.config,
            split=ref.split,
            row_count=len(self._records),
        )

    async def iter_records(
        self, dataset: ResolvedDataset, *, offset: int = 0, limit: int | None = None
    ) -> AsyncIterator[SourceRecord]:
        del dataset
        end = len(self._records) if limit is None else offset + limit
        for record in self._records[offset:end]:
            self.yielded_row_ids.append(record.row_id)
            yield record


class _TaggedAdapter:
    api_version = "1"
    name = "tagged@1"

    def prepare(self, record: SourceRecord) -> EvalSample:
        question = record.data["question"]
        answer = record.data["answer"]
        raw_tags = record.data.get("tags", [])
        raw_meta = record.data.get("metadata", {})
        assert isinstance(question, str)
        assert isinstance(answer, str)
        assert isinstance(raw_tags, list)
        assert isinstance(raw_meta, dict)
        return EvalSample(
            sample_id=f"gsm8k:{record.row_id}",
            input={"question": question},
            reference=answer,
            tags=tuple(str(tag) for tag in raw_tags),
            metadata=raw_meta,
            source_row_id=record.row_id,
            source_digest=record.digest,
            adapter=self.name,
        )


class _AnswerTarget:
    def __init__(self, *, answers: dict[str, str] | None = None) -> None:
        self._answers = answers or {}

    async def execute(
        self, sample: EvalSample, *, attempt: int, timeout_seconds: float | None
    ) -> NormalizedExecutionResult:
        del timeout_seconds
        now = datetime.now(UTC)
        answer = self._answers.get(sample.sample_id, sample.reference or "")
        return NormalizedExecutionResult(
            sample_id=sample.sample_id,
            attempt=attempt,
            output={"answer": answer},
            status=ExecutionStatus.COMPLETED,
            started_at=now,
            finished_at=now,
        )


class _ExactGrader:
    async def grade(self, sample: EvalSample, execution: NormalizedExecutionResult) -> GradeResult:
        actual = execution.output.get("answer") if isinstance(execution.output, dict) else None
        passed = actual == sample.reference
        return GradeResult(
            sample_id=sample.sample_id,
            grader="exact@1",
            status=GradeStatus.PASS if passed else GradeStatus.FAIL,
            score=1.0 if passed else 0.0,
            created_at=datetime.now(UTC),
        )


def _records() -> tuple[SourceRecord, ...]:
    return (
        SourceRecord(
            row_id="0",
            data={
                "question": "q0",
                "answer": "0",
                "tags": ["math"],
                "metadata": {"difficulty": "easy"},
            },
            digest="sha256:r0",
        ),
        SourceRecord(
            row_id="1",
            data={
                "question": "q1",
                "answer": "1",
                "tags": ["math", "algebra"],
                "metadata": {"difficulty": "hard"},
            },
            digest="sha256:r1",
        ),
        SourceRecord(
            row_id="2",
            data={
                "question": "q2",
                "answer": "2",
                "tags": ["code"],
                "metadata": {"difficulty": "hard"},
            },
            digest="sha256:r2",
        ),
        SourceRecord(
            row_id="3",
            data={
                "question": "q3",
                "answer": "3",
                "tags": ["math"],
                "metadata": {"difficulty": "hard"},
            },
            digest="sha256:r3",
        ),
        SourceRecord(
            row_id="4",
            data={
                "question": "q4",
                "answer": "4",
                "tags": ["math"],
                "metadata": {"difficulty": "hard"},
            },
            digest="sha256:r4",
        ),
    )


def _manifest(selection: DatasetSelection, *, sampling_seed: int | None = 7) -> EvalRunManifest:
    return EvalRunManifest(
        run_name="selection-test",
        dataset_ref=DatasetRef(provider="local", dataset_id="fixture", split="test"),
        adapter="tagged@1",
        grader="exact@1",
        target_name="target-a",
        selection=selection,
        sampling=SamplingPolicy(seed=sampling_seed, temperature=0.0, attempts=1),
        attempts=1,
    )


def _runner(
    catalog: _TrackingCatalog,
    tmp_path: Path,
    *,
    target: _AnswerTarget | None = None,
) -> EvalRunner:
    return EvalRunner(
        catalog=catalog,
        adapters={"tagged@1": _TaggedAdapter()},
        targets={"target-a": target or _AnswerTarget()},
        graders={"exact@1": _ExactGrader()},
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
    )


async def test_sample_ids_run_in_dataset_order_and_stop_iterating_early(tmp_path: Path) -> None:
    catalog = _TrackingCatalog(_records())
    # Request IDs out of dataset order; runner must preserve dataset order and stop at row 2.
    manifest = _manifest(DatasetSelection(sample_ids=("gsm8k:2", "gsm8k:0")))
    result = await _runner(catalog, tmp_path).run(manifest)

    assert [item.sample.sample_id for item in result.samples] == ["gsm8k:0", "gsm8k:2"]
    assert catalog.yielded_row_ids == ["0", "1", "2"]


async def test_filter_applies_offset_and_limit_and_stops_early(tmp_path: Path) -> None:
    catalog = _TrackingCatalog(_records())
    # Hard math rows are 1, 3, 4. offset=1, limit=1 should select row 3 and stop before row 4.
    manifest = _manifest(
        DatasetSelection(filter="tag=math and metadata.difficulty=hard", offset=1, limit=1)
    )
    result = await _runner(catalog, tmp_path).run(manifest)

    assert [item.sample.sample_id for item in result.samples] == ["gsm8k:3"]
    assert catalog.yielded_row_ids == ["0", "1", "2", "3"]


async def test_missing_sample_id_raises_manifest_validation_error(tmp_path: Path) -> None:
    catalog = _TrackingCatalog(_records())
    manifest = _manifest(DatasetSelection(sample_ids=("gsm8k:1", "gsm8k:999")))

    with pytest.raises(ManifestValidationError, match=r"gsm8k:999"):
        await _runner(catalog, tmp_path).run(manifest)


async def test_zero_match_filter_raises_manifest_validation_error(tmp_path: Path) -> None:
    catalog = _TrackingCatalog(_records())
    manifest = _manifest(DatasetSelection(filter="tag=nonexistent"))

    with pytest.raises(ManifestValidationError, match="matched zero samples"):
        await _runner(catalog, tmp_path).run(manifest)


async def test_sample_ids_and_filter_combined_stops_early_and_checks_zero_match(
    tmp_path: Path,
) -> None:
    catalog = _TrackingCatalog(_records())
    manifest = _manifest(
        DatasetSelection(sample_ids=("gsm8k:0", "gsm8k:2"), filter="metadata.difficulty=hard")
    )
    result = await _runner(catalog, tmp_path).run(manifest)
    assert [item.sample.sample_id for item in result.samples] == ["gsm8k:2"]
    assert catalog.yielded_row_ids == ["0", "1", "2"]

    catalog2 = _TrackingCatalog(_records())
    manifest2 = _manifest(DatasetSelection(sample_ids=("gsm8k:0",), filter="tag=code"))
    with pytest.raises(ManifestValidationError, match="matched zero samples"):
        await _runner(catalog2, tmp_path).run(manifest2)
    assert catalog2.yielded_row_ids == ["0"]


async def test_invalid_filter_and_negative_offset_fail_fast_before_resolve(
    tmp_path: Path,
) -> None:
    catalog = _TrackingCatalog(_records())
    runner = _runner(catalog, tmp_path)

    with pytest.raises(ManifestValidationError):
        await runner.run(_manifest(DatasetSelection(filter="tag=")))
    assert catalog.resolve_calls == 0

    with pytest.raises(ManifestValidationError, match="offset"):
        await runner.run(_manifest(DatasetSelection(offset=-1)))
    assert catalog.resolve_calls == 0

    with pytest.raises(ManifestValidationError, match="limit"):
        await runner.run(_manifest(DatasetSelection(limit=-2)))
    assert catalog.resolve_calls == 0


async def test_changed_sample_ids_or_filter_triggers_checkpoint_integrity_error(
    tmp_path: Path,
) -> None:
    checkpoint_dir = tmp_path / "ckpt"
    runner = _runner(_TrackingCatalog(_records()), tmp_path)

    with RunCheckpoint(checkpoint_dir) as checkpoint:
        await runner.run(
            _manifest(DatasetSelection(sample_ids=("gsm8k:1",))), checkpoint=checkpoint
        )

    with (
        pytest.raises(DatasetIntegrityError),
        RunCheckpoint(checkpoint_dir, resume=True) as checkpoint,
    ):
        await runner.run(
            _manifest(DatasetSelection(sample_ids=("gsm8k:2",))), checkpoint=checkpoint
        )

    filter_ckpt = tmp_path / "filter-ckpt"
    with RunCheckpoint(filter_ckpt) as checkpoint:
        await runner.run(
            _manifest(DatasetSelection(filter="tag=math and metadata.difficulty=hard")),
            checkpoint=checkpoint,
        )

    with (
        pytest.raises(DatasetIntegrityError),
        RunCheckpoint(filter_ckpt, resume=True) as checkpoint,
    ):
        await runner.run(
            _manifest(DatasetSelection(filter="tag=code")),
            checkpoint=checkpoint,
        )


async def test_compare_runs_succeeds_between_targeted_subset_and_full_baseline(
    tmp_path: Path,
) -> None:
    baseline_runner = _runner(
        _TrackingCatalog(_records()),
        tmp_path / "baseline",
        target=_AnswerTarget(answers={"gsm8k:1": "wrong", "gsm8k:3": "wrong"}),
    )
    baseline = await baseline_runner.run(_manifest(DatasetSelection()))

    targeted_runner = _runner(
        _TrackingCatalog(_records()), tmp_path / "targeted", target=_AnswerTarget()
    )
    targeted = await targeted_runner.run(
        _manifest(DatasetSelection(sample_ids=("gsm8k:1", "gsm8k:3")))
    )

    comparison = compare_runs(baseline, targeted, seed=0)
    assert comparison.paired_count == 2
    assert comparison.left_only_count == 3
    assert comparison.right_only_count == 0
    assert comparison.estimate == pytest.approx(1.0)


async def test_shuffle_is_deterministic_and_depends_on_seed(tmp_path: Path) -> None:
    import random

    all_ids = [f"gsm8k:{i}" for i in range(5)]
    expected_11 = list(all_ids)
    random.Random(11).shuffle(expected_11)  # noqa: S311 -- deterministic test fixture
    expected_99 = list(all_ids)
    random.Random(99).shuffle(expected_99)  # noqa: S311 -- deterministic test fixture
    assert expected_11 != all_ids
    assert expected_11 != expected_99

    catalog_a = _TrackingCatalog(_records())
    result_a = await _runner(catalog_a, tmp_path / "a").run(
        _manifest(DatasetSelection(shuffle=True, shuffle_seed=11))
    )
    catalog_b = _TrackingCatalog(_records())
    result_b = await _runner(catalog_b, tmp_path / "b").run(
        _manifest(DatasetSelection(shuffle=True, shuffle_seed=11))
    )
    catalog_c = _TrackingCatalog(_records())
    result_c = await _runner(catalog_c, tmp_path / "c").run(
        _manifest(DatasetSelection(shuffle=True, shuffle_seed=99))
    )

    assert [item.sample.sample_id for item in result_a.samples] == expected_11
    assert [item.sample.sample_id for item in result_b.samples] == expected_11
    assert [item.sample.sample_id for item in result_c.samples] == expected_99
    assert catalog_a.yielded_row_ids == ["0", "1", "2", "3", "4"]


async def test_shuffle_seed_falls_back_to_sampling_seed_and_zero(tmp_path: Path) -> None:
    import random

    all_ids = [f"gsm8k:{i}" for i in range(5)]
    expected_13 = list(all_ids)
    random.Random(13).shuffle(expected_13)  # noqa: S311 -- deterministic test fixture
    expected_0 = list(all_ids)
    random.Random(0).shuffle(expected_0)  # noqa: S311 -- deterministic test fixture

    from_sampling = await _runner(_TrackingCatalog(_records()), tmp_path / "sampling").run(
        _manifest(DatasetSelection(shuffle=True), sampling_seed=13)
    )
    assert [item.sample.sample_id for item in from_sampling.samples] == expected_13

    from_default = await _runner(_TrackingCatalog(_records()), tmp_path / "default").run(
        _manifest(DatasetSelection(shuffle=True), sampling_seed=None)
    )
    assert [item.sample.sample_id for item in from_default.samples] == expected_0

    explicit_zero = await _runner(_TrackingCatalog(_records()), tmp_path / "zero").run(
        _manifest(DatasetSelection(shuffle=True, shuffle_seed=0), sampling_seed=13)
    )
    assert [item.sample.sample_id for item in explicit_zero.samples] == expected_0


async def test_shuffle_composes_with_filter_sample_ids_offset_and_limit(tmp_path: Path) -> None:
    import random

    math_ids = ["gsm8k:0", "gsm8k:1", "gsm8k:3", "gsm8k:4"]
    expected_math = list(math_ids)
    random.Random(5).shuffle(expected_math)  # noqa: S311 -- deterministic test fixture

    catalog = _TrackingCatalog(_records())
    result = await _runner(catalog, tmp_path / "filter").run(
        _manifest(
            DatasetSelection(filter="tag=math", shuffle=True, shuffle_seed=5, offset=1, limit=2)
        )
    )
    assert [item.sample.sample_id for item in result.samples] == expected_math[1:3]
    assert catalog.yielded_row_ids == ["0", "1", "2", "3", "4"]

    subset_ids = ["gsm8k:0", "gsm8k:2", "gsm8k:4"]
    expected_subset = list(subset_ids)
    random.Random(3).shuffle(expected_subset)  # noqa: S311 -- deterministic test fixture

    result_ids = await _runner(_TrackingCatalog(_records()), tmp_path / "ids").run(
        _manifest(
            DatasetSelection(
                sample_ids=("gsm8k:4", "gsm8k:0", "gsm8k:2"),
                shuffle=True,
                shuffle_seed=3,
                offset=1,
                limit=1,
            )
        )
    )
    assert [item.sample.sample_id for item in result_ids.samples] == expected_subset[1:2]


async def test_shuffle_seed_without_shuffle_fails_fast_before_resolve(tmp_path: Path) -> None:
    catalog = _TrackingCatalog(_records())
    runner = _runner(catalog, tmp_path)

    with pytest.raises(ManifestValidationError, match="shuffle_seed"):
        await runner.run(_manifest(DatasetSelection(shuffle=False, shuffle_seed=42)))
    assert catalog.resolve_calls == 0


async def test_shuffle_with_limit_zero_validates_filter_and_sample_ids(tmp_path: Path) -> None:
    runner = _runner(_TrackingCatalog(_records()), tmp_path)

    with pytest.raises(ManifestValidationError, match="matched zero samples"):
        await runner.run(
            _manifest(DatasetSelection(shuffle=True, limit=0, filter="tag=nonexistent"))
        )

    with pytest.raises(ManifestValidationError, match=r"gsm8k:999"):
        await runner.run(
            _manifest(DatasetSelection(shuffle=True, limit=0, sample_ids=("gsm8k:999",)))
        )

    empty = await runner.run(_manifest(DatasetSelection(shuffle=True, limit=0)))
    assert empty.samples == ()


async def test_changed_shuffle_or_seed_triggers_checkpoint_integrity_error(tmp_path: Path) -> None:
    checkpoint_dir = tmp_path / "shuffle-ckpt"
    runner = _runner(_TrackingCatalog(_records()), tmp_path)

    with RunCheckpoint(checkpoint_dir) as checkpoint:
        await runner.run(
            _manifest(DatasetSelection(shuffle=True, shuffle_seed=7, limit=2)),
            checkpoint=checkpoint,
        )

    with RunCheckpoint(checkpoint_dir, resume=True) as checkpoint:
        resumed = await runner.run(
            _manifest(DatasetSelection(shuffle=True, shuffle_seed=7, limit=2)),
            checkpoint=checkpoint,
        )
    assert len(resumed.samples) == 2

    with (
        pytest.raises(DatasetIntegrityError),
        RunCheckpoint(checkpoint_dir, resume=True) as checkpoint,
    ):
        await runner.run(
            _manifest(DatasetSelection(shuffle=True, shuffle_seed=8, limit=2)),
            checkpoint=checkpoint,
        )

    with (
        pytest.raises(DatasetIntegrityError),
        RunCheckpoint(checkpoint_dir, resume=True) as checkpoint,
    ):
        await runner.run(
            _manifest(DatasetSelection(shuffle=False, limit=2)),
            checkpoint=checkpoint,
        )
