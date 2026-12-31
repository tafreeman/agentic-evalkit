"""Crash recovery must preserve completed evidence and reject changed inputs."""

import threading
from datetime import UTC, datetime
from pathlib import Path

import pytest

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


def _manifest() -> EvalRunManifest:
    return EvalRunManifest(
        run_name="test",
        dataset_ref=DatasetRef(provider="local", dataset_id="data"),
        adapter="mapped",
        grader="exact",
        target_name="target",
    )


def _sample() -> EvalSample:
    return EvalSample(
        sample_id="case", input={"question": "hi"}, source_digest="sha256:one", adapter="mapped"
    )


def _result() -> SampleResult:
    now = datetime.now(UTC)
    return SampleResult(
        sample=_sample(),
        execution=NormalizedExecutionResult(
            sample_id="case",
            attempt=1,
            status=ExecutionStatus.COMPLETED,
            started_at=now,
            finished_at=now,
            output={"answer": "ok", "token": "sk-abcdefghijklmnopqrstuv"},
        ),
    )


def _begin(store: RunCheckpoint, manifest: EvalRunManifest | None = None) -> None:
    store.begin(
        manifest or _manifest(),
        ResolvedDataset(dataset_id="data", revision="sha256:data"),
        (_sample(),),
    )


def test_resume_reuses_saved_run_identity_and_completed_result(tmp_path: Path) -> None:
    with RunCheckpoint(tmp_path) as store:
        _begin(store)
        run_id = store.run_id
        store.start("case", 1)
        store.save(_result())
    with RunCheckpoint(tmp_path, resume=True) as store:
        _begin(store)
        assert store.run_id == run_id
        saved = store.completed()["case", 1]
        assert saved.execution.output["answer"] == "ok"
        assert "abcdefghijklmnopqrstuv" not in saved.model_dump_json()


def test_inflight_work_requires_explicit_retry(tmp_path: Path) -> None:
    with RunCheckpoint(tmp_path) as store:
        _begin(store)
        store.start("case", 1)
    with (
        RunCheckpoint(tmp_path, resume=True) as store,
        pytest.raises(ManifestValidationError, match="interrupted"),
    ):
        _begin(store)
    with RunCheckpoint(tmp_path, resume=True, retry_interrupted=True) as store:
        _begin(store)
        assert store.completed() == {}


def test_changed_execution_inputs_refuse_resume(tmp_path: Path) -> None:
    with RunCheckpoint(tmp_path) as store:
        _begin(store)
    for update in (
        {"target_name": "other-target"},
        {"attempts": 2, "sampling": _manifest().sampling.model_copy(update={"attempts": 2})},
        {"sampling": _manifest().sampling.model_copy(update={"seed": 99})},
    ):
        with RunCheckpoint(tmp_path, resume=True) as store, pytest.raises(DatasetIntegrityError):
            _begin(store, _manifest().model_copy(update=update))
    with RunCheckpoint(tmp_path, resume=True) as store, pytest.raises(DatasetIntegrityError):
        store.begin(
            _manifest(),
            ResolvedDataset(dataset_id="data", revision="sha256:changed"),
            (_sample(),),
        )


def test_changed_grader_allows_resume_and_regrade_persistence(tmp_path: Path) -> None:
    with RunCheckpoint(tmp_path) as store:
        _begin(store)
        assert not store.grader_changed
        store.start("case", 1)
        store.save(_result())

    updated_manifest = _manifest().model_copy(update={"grader": "different"})
    with RunCheckpoint(tmp_path, resume=True) as store:
        _begin(store, updated_manifest)
        assert store.grader_changed
        prior = store.completed()["case", 1]
        regraded = prior.model_copy(
            update={
                "grade": GradeResult(
                    sample_id="case",
                    grader="different",
                    status=GradeStatus.PASS,
                    score=1.0,
                    evidence={"token": "sk-abcdefghijklmnopqrstuv"},
                    created_at=datetime.now(UTC),
                )
            }
        )
        store.update_grade(regraded)
        store.commit_grading_identity()
        assert not store.grader_changed

    with RunCheckpoint(tmp_path, resume=True) as store:
        _begin(store, updated_manifest)
        assert not store.grader_changed
        saved = store.completed()["case", 1]
        assert saved.grade is not None
        assert saved.grade.grader == "different"
        assert "abcdefghijklmnopqrstuv" not in saved.model_dump_json()


def test_interrupted_regrade_is_not_mistaken_for_the_old_grader(tmp_path: Path) -> None:
    with RunCheckpoint(tmp_path) as store:
        _begin(store)
        store.start("case", 1)
        store.save(_result())

    # A crash here: re-grading started, and commit_grading_identity never ran.
    with RunCheckpoint(tmp_path, resume=True) as store:
        _begin(store, _manifest().model_copy(update={"grader": "different"}))

    with RunCheckpoint(tmp_path, resume=True) as store:
        _begin(store)
        assert store.grader_changed


def test_existing_checkpoint_requires_resume(tmp_path: Path) -> None:
    with RunCheckpoint(tmp_path) as store:
        _begin(store)
    with pytest.raises(ManifestValidationError, match="resume"), RunCheckpoint(tmp_path):
        pass


def test_only_one_writer_can_own_a_checkpoint(tmp_path: Path) -> None:
    with (
        RunCheckpoint(tmp_path),
        pytest.raises(ManifestValidationError, match="locked"),
        RunCheckpoint(tmp_path, resume=True),
    ):
        pass


def test_checksum_corruption_is_detected_before_a_result_is_reused(tmp_path: Path) -> None:
    with RunCheckpoint(tmp_path) as store:
        _begin(store)
        store.start("case", 1)
        store.save(_result())

    with RunCheckpoint(tmp_path, resume=True) as store:
        store.connection.execute("UPDATE attempts SET payload='{}' WHERE sample_id='case'")
        store.connection.commit()
        _begin(store)
        with pytest.raises(DatasetIntegrityError, match="checksum"):
            store.completed()


def test_checkpoint_configures_wal_full_sync_and_busy_timeout(tmp_path: Path) -> None:
    with RunCheckpoint(tmp_path) as store:
        journal_mode = store.connection.execute("PRAGMA journal_mode").fetchone()
        synchronous = store.connection.execute("PRAGMA synchronous").fetchone()
        busy_timeout = store.connection.execute("PRAGMA busy_timeout").fetchone()

        assert journal_mode is not None
        assert str(journal_mode[0]).lower() == "wal"
        assert synchronous == (2,)  # SQLite FULL: a started attempt survives power loss
        assert busy_timeout is not None
        assert int(busy_timeout[0]) >= 1000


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


def test_save_before_begin_raises_runtime_error(tmp_path: Path) -> None:
    with RunCheckpoint(tmp_path) as store:
        store.start("case", 1)
        with pytest.raises(RuntimeError, match="begin must precede save"):
            store.save(_result())


def test_checkpoint_closes_writer_thread_cleanly_on_exit(tmp_path: Path) -> None:
    before_names = {t.name for t in threading.enumerate()}
    with RunCheckpoint(tmp_path) as store:
        _begin(store)
        store.start("case", 1)
        store.save(_result())
        store.flush()
        active_names = {t.name for t in threading.enumerate()}
        assert "agentic-evalkit-checkpoint-writer" in active_names

    after_names = {t.name for t in threading.enumerate()}
    assert "agentic-evalkit-checkpoint-writer" not in (after_names - before_names)
    with pytest.raises(RuntimeError, match="context manager"):
        _ = store.connection
    with pytest.raises(RuntimeError, match="context manager"):
        store.completed()


def _sample_with_id(sample_id: str) -> EvalSample:
    return EvalSample(
        sample_id=sample_id,
        input={"question": sample_id},
        source_digest=f"sha256:{sample_id}",
        adapter="mapped",
    )


def _sample_result(
    sample_id: str,
    *,
    exec_status: ExecutionStatus = ExecutionStatus.COMPLETED,
    grade_status: GradeStatus | None = None,
) -> SampleResult:
    now = datetime.now(UTC)
    grade = (
        GradeResult(
            sample_id=sample_id,
            grader="exact",
            status=grade_status,
            score=1.0 if grade_status is GradeStatus.PASS else 0.0,
            created_at=now,
        )
        if grade_status is not None
        else None
    )
    return SampleResult(
        sample=_sample_with_id(sample_id),
        execution=NormalizedExecutionResult(
            sample_id=sample_id,
            attempt=1,
            status=exec_status,
            started_at=now,
            finished_at=now,
            output={"answer": "ok"} if exec_status is ExecutionStatus.COMPLETED else None,
        ),
        grade=grade,
    )


def test_retry_errors_resets_only_operational_errors_and_increments_executions(
    tmp_path: Path,
) -> None:
    cases = (
        ("pass", ExecutionStatus.COMPLETED, GradeStatus.PASS),
        ("fail", ExecutionStatus.COMPLETED, GradeStatus.FAIL),
        ("partial", ExecutionStatus.COMPLETED, GradeStatus.PARTIAL),
        ("abstain", ExecutionStatus.COMPLETED, GradeStatus.ABSTAIN),
        ("unavailable", ExecutionStatus.COMPLETED, GradeStatus.UNAVAILABLE),
        ("exec_error", ExecutionStatus.ERROR, None),
        ("exec_failed", ExecutionStatus.FAILED, None),
        ("exec_timeout", ExecutionStatus.TIMEOUT, None),
        ("exec_cancelled", ExecutionStatus.CANCELLED, None),
        ("grade_error", ExecutionStatus.COMPLETED, GradeStatus.ERROR),
    )
    samples = tuple(_sample_with_id(name) for name, _, _ in cases)
    dataset = ResolvedDataset(dataset_id="data", revision="sha256:data")

    with RunCheckpoint(tmp_path) as store:
        store.begin(_manifest(), dataset, samples)
        for name, exec_status, grade_status in cases:
            store.start(name, 1)
            store.save(_sample_result(name, exec_status=exec_status, grade_status=grade_status))

    # Plain --resume preserves all saved attempts without resetting operational errors.
    with RunCheckpoint(tmp_path, resume=True) as store:
        store.begin(_manifest(), dataset, samples)
        assert len(store.completed()) == len(cases)

    # --resume --retry-errors resets only operational-error attempts and keeps definitive grades.
    with RunCheckpoint(tmp_path, resume=True, retry_errors=True) as store:
        store.begin(_manifest(), dataset, samples)
        completed = store.completed()
        assert set(completed) == {
            ("pass", 1),
            ("fail", 1),
            ("partial", 1),
            ("abstain", 1),
            ("unavailable", 1),
        }
        row = store.connection.execute(
            "SELECT status, payload, checksum, executions FROM attempts "
            "WHERE sample_id='exec_error'"
        ).fetchone()
        assert row == ("pending", None, None, 1)

        # Re-starting a reset attempt increments executions from 1 to 2.
        store.start("exec_error", 1)
        store.save(_sample_result("exec_error", grade_status=GradeStatus.PASS))
        after = store.connection.execute(
            "SELECT status, executions FROM attempts WHERE sample_id='exec_error'"
        ).fetchone()
        assert after == ("completed", 2)


def test_retry_errors_requires_resume(tmp_path: Path) -> None:
    with (
        pytest.raises(ManifestValidationError, match="requires --resume"),
        RunCheckpoint(tmp_path, retry_errors=True),
    ):
        pass


def test_retry_errors_preserves_provenance_verification(tmp_path: Path) -> None:
    with RunCheckpoint(tmp_path) as store:
        _begin(store)
        store.start("case", 1)
        store.save(_sample_result("case", exec_status=ExecutionStatus.ERROR))

    with (
        RunCheckpoint(tmp_path, resume=True, retry_errors=True) as store,
        pytest.raises(DatasetIntegrityError),
    ):
        _begin(store, _manifest().model_copy(update={"target_name": "other-target"}))

    # Row must remain untouched after provenance rejection.
    with RunCheckpoint(tmp_path, resume=True) as store:
        _begin(store)
        assert ("case", 1) in store.completed()


def test_retry_errors_combines_with_retry_interrupted(tmp_path: Path) -> None:
    samples = (_sample_with_id("ok"), _sample_with_id("err"), _sample_with_id("crashed"))
    dataset = ResolvedDataset(dataset_id="data", revision="sha256:data")

    with RunCheckpoint(tmp_path) as store:
        store.begin(_manifest(), dataset, samples)
        store.start("ok", 1)
        store.save(_sample_result("ok", grade_status=GradeStatus.PASS))
        store.start("err", 1)
        store.save(_sample_result("err", exec_status=ExecutionStatus.TIMEOUT))
        store.start("crashed", 1)

    # retry_errors alone must still reject interrupted (running) attempts.
    with (
        RunCheckpoint(tmp_path, resume=True, retry_errors=True) as store,
        pytest.raises(ManifestValidationError, match="interrupted"),
    ):
        store.begin(_manifest(), dataset, samples)

    # Combining retry_errors and retry_interrupted resets both while preserving ok.
    with RunCheckpoint(tmp_path, resume=True, retry_interrupted=True, retry_errors=True) as store:
        store.begin(_manifest(), dataset, samples)
        assert set(store.completed()) == {("ok", 1)}


def test_retry_errors_detects_checksum_corruption_during_begin(tmp_path: Path) -> None:
    with RunCheckpoint(tmp_path) as store:
        _begin(store)
        store.start("case", 1)
        store.save(_result())

    with RunCheckpoint(tmp_path, resume=True, retry_errors=True) as store:
        store.connection.execute("UPDATE attempts SET payload='{}' WHERE sample_id='case'")
        store.connection.commit()
        with pytest.raises(DatasetIntegrityError, match="checksum"):
            _begin(store)
