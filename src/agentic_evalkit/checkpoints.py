"""Transactional, redacted sample checkpoints with an exclusive process lock.

Completed attempts are immutable. Interrupted attempts are never replayed
without explicit opt-in: a target may already have performed a side effect.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import hashlib
import json
import queue
import sqlite3
import sys
import threading
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, TypeVar
from uuid import uuid4

from agentic_evalkit.errors import DatasetIntegrityError, ManifestValidationError
from agentic_evalkit.models import SampleResult, is_operational_error
from agentic_evalkit.redaction import DEFAULT_REDACTION_POLICY
from agentic_evalkit.redaction.scrub import CompiledRedactionPolicy, redact_sample

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path
    from types import TracebackType
    from typing import BinaryIO

    from agentic_evalkit.models import EvalRunManifest, EvalSample, ResolvedDataset

_T = TypeVar("_T")
_BUSY_TIMEOUT_MS = 5000

_SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);"
    "CREATE TABLE IF NOT EXISTS attempts ("
    "sample_id TEXT NOT NULL, attempt INTEGER NOT NULL, status TEXT NOT NULL,"
    "payload TEXT, checksum TEXT, executions INTEGER NOT NULL DEFAULT 0,"
    "PRIMARY KEY (sample_id, attempt));"
)


def digest(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return "sha256:" + hashlib.sha256(encoded.encode()).hexdigest()


#: Stands in for the grading identity while saved attempts are being re-graded.
_REGRADE_IN_PROGRESS = "regrade-in-progress"


def execution_identity_digest(
    manifest: EvalRunManifest,
    dataset: ResolvedDataset,
    samples: tuple[EvalSample, ...],
) -> str:
    """Hash all execution-determining inputs while excluding the grader."""
    manifest_payload = manifest.model_dump(mode="json")
    manifest_payload.pop("grader", None)
    return digest(
        {
            "manifest": manifest_payload,
            "dataset": dataset.model_dump(mode="json"),
            "samples": [sample.model_dump(mode="json") for sample in samples],
        }
    )


def grading_identity_digest(manifest: EvalRunManifest) -> str:
    """Hash the grading identity separately so grader edits can reuse executions."""
    return digest({"grader": manifest.grader})


class ProcessLock:
    """An OS lock released even when the owner process crashes."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._file: BinaryIO | None = None

    def __enter__(self) -> ProcessLock:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = self.path.open("a+b")
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        try:
            if sys.platform == "win32":
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            handle.close()
            raise ManifestValidationError(
                message="run directory is locked by another process"
            ) from error
        self._file = handle
        return self

    def __exit__(self, *args: object) -> None:
        if self._file is not None:
            # Closing the descriptor releases either platform's advisory lock.
            self._file.close()
            self._file = None


class _CursorResult:
    """Materialized result of a SQLite query executed on the writer thread."""

    def __init__(self, rows: list[tuple[Any, ...]], rowcount: int) -> None:
        self._rows = rows
        self._index = 0
        self.rowcount = rowcount

    def fetchone(self) -> tuple[Any, ...] | None:
        if self._index >= len(self._rows):
            return None
        row = self._rows[self._index]
        self._index += 1
        return row

    def fetchall(self) -> list[tuple[Any, ...]]:
        remaining = self._rows[self._index :]
        self._index = len(self._rows)
        return remaining

    def __iter__(self) -> Iterator[tuple[Any, ...]]:
        return iter(self.fetchall())


class _ConnectionProxy:
    """Thread-safe proxy dispatching SQLite calls onto the checkpoint writer thread."""

    def __init__(self, checkpoint: RunCheckpoint) -> None:
        self._checkpoint = checkpoint

    def execute(self, sql: str, parameters: Any = ()) -> _CursorResult:
        def _run(conn: sqlite3.Connection) -> _CursorResult:
            cursor = conn.execute(sql, parameters)
            return _CursorResult(cursor.fetchall(), cursor.rowcount)

        return self._checkpoint._call(_run)

    def commit(self) -> None:
        self._checkpoint._call(lambda conn: conn.commit())


class _CheckpointWorker:
    """Single-owner SQLite connection confined to a dedicated background thread."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._queue: queue.Queue[
            tuple[Callable[[sqlite3.Connection], Any], concurrent.futures.Future[Any]] | None
        ] = queue.Queue()
        self._thread = threading.Thread(
            target=self._run,
            name="agentic-evalkit-checkpoint-writer",
            daemon=True,
        )
        self._open_future: concurrent.futures.Future[None] = concurrent.futures.Future()
        self._closed = False
        self._thread.start()
        self._open_future.result()

    def _run(self) -> None:
        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(self._path)
            conn.execute(f"PRAGMA busy_timeout={_BUSY_TIMEOUT_MS}")
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=FULL")
            conn.executescript(_SCHEMA_SQL)
        except BaseException as exc:
            if conn is not None:
                conn.close()
            self._open_future.set_exception(exc)
            return
        self._open_future.set_result(None)

        try:
            while True:
                item = self._queue.get()
                if item is None:
                    break
                fn, future = item
                try:
                    result = fn(conn)
                except BaseException as exc:
                    if not future.cancelled():
                        with contextlib.suppress(concurrent.futures.InvalidStateError):
                            future.set_exception(exc)
                else:
                    if not future.cancelled():
                        with contextlib.suppress(concurrent.futures.InvalidStateError):
                            future.set_result(result)
        finally:
            conn.close()

    def submit(self, fn: Callable[[sqlite3.Connection], _T]) -> concurrent.futures.Future[_T]:
        if self._closed:
            raise RuntimeError("checkpoint must be opened as a context manager")
        future: concurrent.futures.Future[_T] = concurrent.futures.Future()
        self._queue.put((fn, future))
        return future

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._queue.put(None)
        self._thread.join()

    @property
    def is_alive(self) -> bool:
        return self._thread.is_alive()


class RunCheckpoint:
    def __init__(
        self,
        directory: Path,
        *,
        resume: bool = False,
        retry_interrupted: bool = False,
        retry_errors: bool = False,
    ) -> None:
        self.directory = directory
        self.resume = resume
        self.retry_interrupted = retry_interrupted
        self.retry_errors = retry_errors
        self.run_id = str(uuid4())
        self.started_at = datetime.now(UTC)
        self._lock = ProcessLock(directory / ".checkpoint.lock")
        self._worker: _CheckpointWorker | None = None
        self._proxy: _ConnectionProxy | None = None
        self._begun = False
        self._grader_changed = False
        self._grading_identity: str | None = None
        self._redaction_policy = CompiledRedactionPolicy.from_policy(DEFAULT_REDACTION_POLICY)

    @property
    def is_open(self) -> bool:
        return self._worker is not None

    @property
    def grader_changed(self) -> bool:
        """Whether the resumed manifest's grading identity differs from the checkpoint."""
        return self._grader_changed

    @property
    def connection(self) -> _ConnectionProxy:
        if self._proxy is None or self._worker is None:
            raise RuntimeError("checkpoint must be opened as a context manager")
        return self._proxy

    def _submit(self, fn: Callable[[sqlite3.Connection], _T]) -> concurrent.futures.Future[_T]:
        if self._worker is None:
            raise RuntimeError("checkpoint must be opened as a context manager")
        return self._worker.submit(fn)

    def _call(self, fn: Callable[[sqlite3.Connection], _T]) -> _T:
        return self._submit(fn).result()

    async def _call_async(self, fn: Callable[[sqlite3.Connection], _T]) -> _T:
        future = self._submit(fn)
        return await asyncio.wrap_future(future, loop=asyncio.get_running_loop())

    def __enter__(self) -> RunCheckpoint:
        if self.retry_errors and not self.resume:
            raise ManifestValidationError(message="--retry-errors requires --resume")
        self._lock.__enter__()
        try:
            path = self.directory / "checkpoint.sqlite3"
            exists = path.exists()
            if exists and not self.resume:
                raise ManifestValidationError(
                    message="checkpoint exists; use resume or a new run directory"
                )
            if not exists and self.resume:
                raise ManifestValidationError(message="cannot resume: checkpoint does not exist")
            self._worker = _CheckpointWorker(path)
            self._proxy = _ConnectionProxy(self)

            def _init_metadata(conn: sqlite3.Connection) -> tuple[str, datetime]:
                saved = dict(conn.execute("SELECT key, value FROM metadata"))
                if exists:
                    return saved["run_id"], datetime.fromisoformat(saved["started_at"])
                with conn:
                    conn.executemany(
                        "INSERT INTO metadata VALUES (?, ?)",
                        (
                            ("run_id", self.run_id),
                            ("started_at", self.started_at.isoformat()),
                        ),
                    )
                return self.run_id, self.started_at

            self.run_id, self.started_at = self._call(_init_metadata)
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._worker is not None:
            self._worker.close()
            self._worker = None
        self._proxy = None
        self._begun = False
        self._grader_changed = False
        self._grading_identity = None
        self._lock.__exit__()

    def _begin_op(
        self,
        manifest: EvalRunManifest,
        dataset: ResolvedDataset,
        samples: tuple[EvalSample, ...],
    ) -> Callable[[sqlite3.Connection], None]:
        def _run(conn: sqlite3.Connection) -> None:
            exec_identity = execution_identity_digest(manifest, dataset, samples)
            grade_identity = grading_identity_digest(manifest)
            saved_exec = conn.execute(
                "SELECT value FROM metadata WHERE key='execution_identity'"
            ).fetchone()
            saved_grade = conn.execute(
                "SELECT value FROM metadata WHERE key='grading_identity'"
            ).fetchone()
            if saved_exec is not None:
                if saved_exec[0] != exec_identity:
                    raise DatasetIntegrityError(
                        message="checkpoint execution inputs or provenance changed; start a new run"
                    )
                grader_changed = saved_grade is not None and saved_grade[0] != grade_identity
            else:
                saved_legacy = conn.execute(
                    "SELECT value FROM metadata WHERE key='identity'"
                ).fetchone()
                if saved_legacy is not None:
                    legacy_identity = digest(
                        {
                            "manifest": manifest.model_dump(mode="json"),
                            "dataset": dataset.model_dump(mode="json"),
                            "samples": [sample.model_dump(mode="json") for sample in samples],
                        }
                    )
                    if saved_legacy[0] != legacy_identity:
                        raise DatasetIntegrityError(
                            message="checkpoint inputs or provenance changed; start a new run"
                        )
                grader_changed = False
            if len({sample.sample_id for sample in samples}) != len(samples):
                raise ManifestValidationError(message="duplicate sample ids cannot be checkpointed")
            inflight = conn.execute(
                "SELECT COUNT(*) FROM attempts WHERE status='running'"
            ).fetchone()[0]
            if inflight and not self.retry_interrupted:
                raise ManifestValidationError(
                    message=(
                        f"{inflight} interrupted attempt(s) may have performed side effects; "
                        "resume with --retry-interrupted only after checking target isolation"
                    )
                )
            retryable_keys: list[tuple[str, int]] = []
            if self.retry_errors:
                rows = conn.execute(
                    "SELECT sample_id, attempt, payload, checksum "
                    "FROM attempts WHERE status='completed'"
                )
                for sample_id, attempt, payload, checksum in rows:
                    result = self._load_completed_row(sample_id, attempt, payload, checksum)
                    if is_operational_error(result):
                        retryable_keys.append((sample_id, attempt))
            with conn:
                conn.execute(
                    "INSERT OR IGNORE INTO metadata VALUES ('execution_identity', ?)",
                    (exec_identity,),
                )
                # Attempts get their new grade one at a time. Forget the old grader
                # first, so a resume after a crash halfway re-grades them all, even
                # if the manifest has gone back to the old one.
                conn.execute(
                    "INSERT OR REPLACE INTO metadata VALUES ('grading_identity', ?)",
                    (_REGRADE_IN_PROGRESS if grader_changed else grade_identity,),
                )
                conn.execute("UPDATE attempts SET status='pending' WHERE status='running'")
                if retryable_keys:
                    conn.executemany(
                        "UPDATE attempts SET status='pending', payload=NULL, checksum=NULL "
                        "WHERE sample_id=? AND attempt=? AND status='completed'",
                        retryable_keys,
                    )
            self._begun = True
            self._grader_changed = grader_changed
            self._grading_identity = grade_identity

        return _run

    def begin(
        self, manifest: EvalRunManifest, dataset: ResolvedDataset, samples: tuple[EvalSample, ...]
    ) -> None:
        self._call(self._begin_op(manifest, dataset, samples))

    async def begin_async(
        self, manifest: EvalRunManifest, dataset: ResolvedDataset, samples: tuple[EvalSample, ...]
    ) -> None:
        await self._call_async(self._begin_op(manifest, dataset, samples))

    @staticmethod
    def _load_completed_row(
        sample_id: str, attempt: int, payload: str, checksum: str
    ) -> SampleResult:
        if digest(payload) != checksum:
            raise DatasetIntegrityError(message="checkpoint result checksum mismatch")
        result = SampleResult.model_validate_json(payload)
        if result.sample.sample_id != sample_id or result.execution.attempt != attempt:
            raise DatasetIntegrityError(message="checkpoint result identity mismatch")
        return result

    @classmethod
    def _completed_op(cls, conn: sqlite3.Connection) -> dict[tuple[str, int], SampleResult]:
        results: dict[tuple[str, int], SampleResult] = {}
        rows = conn.execute(
            "SELECT sample_id, attempt, payload, checksum FROM attempts WHERE status='completed'"
        )
        for sample_id, attempt, payload, checksum in rows:
            results[sample_id, attempt] = cls._load_completed_row(
                sample_id, attempt, payload, checksum
            )
        return results

    def completed(self) -> dict[tuple[str, int], SampleResult]:
        return self._call(self._completed_op)

    async def completed_async(self) -> dict[tuple[str, int], SampleResult]:
        return await self._call_async(self._completed_op)

    @staticmethod
    def _start_op(sample_id: str, attempt: int) -> Callable[[sqlite3.Connection], None]:
        def _run(conn: sqlite3.Connection) -> None:
            with conn:
                conn.execute(
                    "INSERT INTO attempts(sample_id, attempt, status, executions) "
                    "VALUES (?, ?, 'running', 1) "
                    "ON CONFLICT(sample_id, attempt) DO UPDATE "
                    "SET status='running', executions=executions+1 "
                    "WHERE status != 'completed'",
                    (sample_id, attempt),
                )

        return _run

    def start(self, sample_id: str, attempt: int) -> None:
        self._call(self._start_op(sample_id, attempt))

    async def start_async(self, sample_id: str, attempt: int) -> None:
        await self._call_async(self._start_op(sample_id, attempt))

    def _save_op(self, result: SampleResult) -> Callable[[sqlite3.Connection], None]:
        policy = self._redaction_policy

        def _run(conn: sqlite3.Connection) -> None:
            if not self._begun:
                raise RuntimeError("begin must precede save")
            redacted = redact_sample(result, policy)
            payload = redacted.model_dump_json()
            with conn:
                cursor = conn.execute(
                    "UPDATE attempts SET status='completed', payload=?, checksum=? "
                    "WHERE sample_id=? AND attempt=? AND status='running'",
                    (payload, digest(payload), result.sample.sample_id, result.execution.attempt),
                )
                if cursor.rowcount != 1:
                    raise DatasetIntegrityError(
                        message="checkpoint attempt was not running or is already complete"
                    )

        return _run

    def save(self, result: SampleResult) -> None:
        self._call(self._save_op(result))

    async def save_async(self, result: SampleResult) -> None:
        await self._call_async(self._save_op(result))

    def _update_grade_op(self, result: SampleResult) -> Callable[[sqlite3.Connection], None]:
        policy = self._redaction_policy

        def _run(conn: sqlite3.Connection) -> None:
            if not self._begun:
                raise RuntimeError("begin must precede update_grade")
            redacted = redact_sample(result, policy)
            payload = redacted.model_dump_json()
            with conn:
                cursor = conn.execute(
                    "UPDATE attempts SET payload=?, checksum=? "
                    "WHERE sample_id=? AND attempt=? AND status='completed'",
                    (payload, digest(payload), result.sample.sample_id, result.execution.attempt),
                )
                if cursor.rowcount != 1:
                    raise DatasetIntegrityError(
                        message="checkpoint attempt is not completed and cannot be re-graded"
                    )

        return _run

    def update_grade(self, result: SampleResult) -> None:
        """Persist a re-graded payload for an already-completed checkpoint attempt."""
        self._call(self._update_grade_op(result))

    async def update_grade_async(self, result: SampleResult) -> None:
        """Async counterpart to :meth:`update_grade`."""
        await self._call_async(self._update_grade_op(result))

    def _commit_grading_identity_op(self) -> Callable[[sqlite3.Connection], None]:
        def _run(conn: sqlite3.Connection) -> None:
            if not self._begun or self._grading_identity is None:
                raise RuntimeError("begin must precede commit_grading_identity")
            with conn:
                conn.execute(
                    "INSERT OR REPLACE INTO metadata VALUES ('grading_identity', ?)",
                    (self._grading_identity,),
                )
            self._grader_changed = False

        return _run

    def commit_grading_identity(self) -> None:
        """Record the active grading identity once all re-grading has succeeded."""
        self._call(self._commit_grading_identity_op())

    async def commit_grading_identity_async(self) -> None:
        """Async counterpart to :meth:`commit_grading_identity`."""
        await self._call_async(self._commit_grading_identity_op())

    def flush(self) -> None:
        self._call(lambda _conn: None)

    async def flush_async(self) -> None:
        await self._call_async(lambda _conn: None)
