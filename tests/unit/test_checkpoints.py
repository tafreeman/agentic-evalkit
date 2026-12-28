"""Crash recovery must preserve completed evidence and reject changed inputs."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import pytest

from agentic_evalkit import checkpoints as checkpoints_module
from agentic_evalkit.checkpoints import RunCheckpoint
from agentic_evalkit.errors import DatasetIntegrityError, ManifestValidationError
from agentic_evalkit.models import (
    DatasetRef,
    EvalRunManifest,
    EvalRunResult,
    EvalSample,
    ExecutionStatus,
    GradeResult,
    GradeStatus,
    NormalizedExecutionResult,
    ResolvedDataset,
    SampleResult,
)
from agentic_evalkit.redaction import DEFAULT_REDACTION_POLICY, RedactionPolicy, apply_redaction
from agentic_evalkit.redaction.scrub import CompiledRedactionPolicy, redact_sample

if TYPE_CHECKING:
    from pathlib import Path


def _manifest() -> EvalRunManifest:
    return EvalRunManifest(
        run_name="test",
        dataset_ref=DatasetRef(provider="local", dataset_id="data"),
        adapter="mapped",
        grader="exact",
        target_name="target",
    )


def _sample(sample_id: str = "case") -> EvalSample:
    return EvalSample(
        sample_id=sample_id,
        input={"question": "hi"},
        source_digest=f"sha256:{sample_id}",
        adapter="mapped",
    )


def _result(sample_id: str = "case", attempt: int = 1) -> SampleResult:
    now = datetime.now(UTC)
    return SampleResult(
        sample=_sample(sample_id),
        execution=NormalizedExecutionResult(
            sample_id=sample_id,
            attempt=attempt,
            status=ExecutionStatus.COMPLETED,
            started_at=now,
            finished_at=now,
            output={"answer": "ok", "token": "sk-abcdefghijklmnopqrstuv"},
        ),
    )


async def _begin(
    store: RunCheckpoint,
    manifest: EvalRunManifest | None = None,
    samples: tuple[EvalSample, ...] | None = None,
) -> None:
    await store.begin(
        manifest or _manifest(),
        ResolvedDataset(dataset_id="data", revision="sha256:data"),
        samples or (_sample(),),
    )


async def test_resume_reuses_saved_run_identity_and_completed_result(tmp_path: Path) -> None:
    async with RunCheckpoint(tmp_path) as store:
        await _begin(store)
        run_id = store.run_id
        await store.start("case", 1)
        await store.save(_result())
    async with RunCheckpoint(tmp_path, resume=True) as store:
        await _begin(store)
        assert store.run_id == run_id
        saved = (await store.completed())["case", 1]
        assert saved.execution.output["answer"] == "ok"
        assert "abcdefghijklmnopqrstuv" not in saved.model_dump_json()


async def test_inflight_work_requires_explicit_retry(tmp_path: Path) -> None:
    async with RunCheckpoint(tmp_path) as store:
        await _begin(store)
        await store.start("case", 1)
    async with RunCheckpoint(tmp_path, resume=True) as store:
        with pytest.raises(ManifestValidationError, match="interrupted"):
            await _begin(store)
    async with RunCheckpoint(tmp_path, resume=True, retry_interrupted=True) as store:
        await _begin(store)
        assert await store.completed() == {}


async def test_changed_manifest_refuses_resume(tmp_path: Path) -> None:
    async with RunCheckpoint(tmp_path) as store:
        await _begin(store)
    async with RunCheckpoint(tmp_path, resume=True) as store:
        with pytest.raises(DatasetIntegrityError):
            await _begin(store, _manifest().model_copy(update={"grader": "different"}))


async def test_existing_checkpoint_requires_resume(tmp_path: Path) -> None:
    async with RunCheckpoint(tmp_path) as store:
        await _begin(store)
    with pytest.raises(ManifestValidationError, match="resume"):
        async with RunCheckpoint(tmp_path):
            pass


async def test_only_one_writer_can_own_a_checkpoint(tmp_path: Path) -> None:
    async with RunCheckpoint(tmp_path):
        with pytest.raises(ManifestValidationError, match="locked"):
            async with RunCheckpoint(tmp_path, resume=True):
                pass


async def test_checksum_corruption_is_detected_before_a_result_is_reused(tmp_path: Path) -> None:
    async with RunCheckpoint(tmp_path) as store:
        await _begin(store)
        await store.start("case", 1)
        await store.save(_result())

    async with RunCheckpoint(tmp_path, resume=True) as store:
        await store.connection.execute("UPDATE attempts SET payload='{}' WHERE sample_id='case'")
        await store.connection.commit()
        await _begin(store)
        with pytest.raises(DatasetIntegrityError, match="checksum"):
            await store.completed()


async def test_wal_mode_synchronous_normal_and_busy_timeout_are_enabled(tmp_path: Path) -> None:
    async with RunCheckpoint(tmp_path) as store:
        journal_cursor = await store.connection.execute("PRAGMA journal_mode")
        journal_row = await journal_cursor.fetchone()
        sync_cursor = await store.connection.execute("PRAGMA synchronous")
        sync_row = await sync_cursor.fetchone()
        busy_cursor = await store.connection.execute("PRAGMA busy_timeout")
        busy_row = await busy_cursor.fetchone()
        assert journal_row is not None and str(journal_row[0]).lower() == "wal"
        # SQLite PRAGMA synchronous=NORMAL reports integer 1.
        assert sync_row is not None and sync_row[0] == 1
        assert busy_row is not None and int(busy_row[0]) >= 1000


async def test_batched_flushes_on_threshold_and_timer(tmp_path: Path) -> None:
    samples = tuple(_sample(f"case-{i}") for i in range(6))
    async with RunCheckpoint(tmp_path, batch_size=6, flush_interval_seconds=0.05) as store:
        await _begin(store, samples=samples)
        commits = 0
        orig_commit = store.connection.commit

        async def _counting_commit() -> None:
            nonlocal commits
            commits += 1
            await orig_commit()

        store.connection.commit = _counting_commit  # type: ignore[method-assign]

        # 3 starts + 3 saves = 6 ops -> triggers exactly 1 batch-threshold commit.
        for i in range(3):
            await store.start(f"case-{i}", 1)
            await store.save(_result(f"case-{i}", 1))
        assert commits == 1

        # 1 start + 1 save = 2 ops (< batch_size=6) -> stays buffered until timer fires.
        await store.start("case-3", 1)
        await store.save(_result("case-3", 1))
        assert commits == 1

        await asyncio.sleep(0.12)
        assert commits == 2

        # Remaining 2 samples stay buffered and flush on context exit.
        for i in range(4, 6):
            await store.start(f"case-{i}", 1)
            await store.save(_result(f"case-{i}", 1))

    async with RunCheckpoint(tmp_path, resume=True) as store:
        await _begin(store, samples=samples)
        assert set(await store.completed()) == {(f"case-{i}", 1) for i in range(6)}


async def test_save_redacts_sample_without_envelope_and_pre_redacts_header(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = _manifest().model_copy(
        update={
            "artifact_policy": {"endpoint": "https://example.com?token=sk-abcdefghijklmnopqrstuv"}
        }
    )
    dataset = ResolvedDataset(
        dataset_id="data",
        revision="sha256:data",
        card_metadata={"note": "secret sk-abcdefghijklmnopqrstuv"},
    )
    assert not hasattr(checkpoints_module, "EvalRunResult")

    async with RunCheckpoint(tmp_path) as store:
        await store.begin(manifest, dataset, (_sample(),))
        assert store._manifest is not None
        assert store._dataset is not None
        assert "abcdefghijklmnopqrstuv" not in store._manifest.model_dump_json()
        assert "abcdefghijklmnopqrstuv" not in store._dataset.model_dump_json()

        await store.start("case", 1)
        await store.save(_result())
        saved = (await store.completed())["case", 1]
        assert "abcdefghijklmnopqrstuv" not in saved.model_dump_json()


def test_redact_sample_matches_apply_redaction_exactly() -> None:
    now = datetime.now(UTC)
    sample_result = SampleResult(
        sample=EvalSample(
            sample_id="case",
            input={"question": "use key sk-abcdefghijklmnopqrstuv"},
            source_digest="sha256:one",
            adapter="mapped",
        ),
        execution=NormalizedExecutionResult(
            sample_id="case",
            attempt=1,
            status=ExecutionStatus.COMPLETED,
            started_at=now,
            finished_at=now,
            output={"answer": "ok", "token": "sk-abcdefghijklmnopqrstuv"},
            error={"message": "leaked sk-abcdefghijklmnopqrstuv"},
        ),
        grade=GradeResult(
            sample_id="case",
            grader="exact",
            status=GradeStatus.PASS,
            score=1.0,
            evidence={
                "secret_key": "drop-me",
                "note": "saw sk-abcdefghijklmnopqrstuv",
            },
            created_at=now,
        ),
    )
    policy = RedactionPolicy(
        secret_patterns=DEFAULT_REDACTION_POLICY.secret_patterns,
        evidence_keys=("secret_key",),
    )
    envelope = EvalRunResult(
        run_id="run-1",
        manifest=_manifest(),
        resolved_dataset=ResolvedDataset(dataset_id="data", revision="sha256:data"),
        samples=(sample_result,),
        started_at=now,
    )
    expected = apply_redaction(envelope, policy).samples[0]
    compiled = CompiledRedactionPolicy.from_policy(policy)

    assert redact_sample(sample_result, policy) == expected
    assert redact_sample(sample_result, compiled) == expected

    noop_policy = RedactionPolicy()
    copied = redact_sample(sample_result, noop_policy)
    assert copied == sample_result
    assert copied is not sample_result


async def test_save_without_start_raises_integrity_error_on_flush(tmp_path: Path) -> None:
    async with RunCheckpoint(tmp_path, batch_size=1) as store:
        await _begin(store)
        with pytest.raises(DatasetIntegrityError, match="not running"):
            await store.save(_result())


async def test_validation_guards(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="batch_size"):
        RunCheckpoint(tmp_path, batch_size=0)
    with pytest.raises(ValueError, match="flush_interval_seconds"):
        RunCheckpoint(tmp_path, flush_interval_seconds=0)

    store = RunCheckpoint(tmp_path)
    assert not store.is_open
    with pytest.raises(RuntimeError, match="context manager"):
        _ = store.connection

    async with RunCheckpoint(tmp_path) as opened:
        assert opened.is_open
        with pytest.raises(RuntimeError, match="begin must precede save"):
            await opened.save(_result())
    assert not opened.is_open
    with pytest.raises(RuntimeError, match="context manager"):
        await opened.completed()
