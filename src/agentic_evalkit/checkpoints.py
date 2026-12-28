"""Async, batched, redacted sample checkpoints with an exclusive process lock.

Completed attempts are immutable. Interrupted attempts are never replayed
without explicit opt-in: a target may already have performed a side effect.

Writes are buffered in memory and flushed in batched SQLite WAL transactions
(``PRAGMA journal_mode=WAL``, ``PRAGMA synchronous=NORMAL``) whenever the
pending buffer reaches ``batch_size``, the short ``flush_interval_seconds``
timer expires (default 200 ms), a run completes or is cancelled, or the async
context manager exits.

Bounded crash window: graceful shutdowns, exceptions, and task cancellations
flush all buffered updates before closing. An uncatchable process kill
(``SIGKILL``) or power loss can drop buffered updates that have not yet been
flushed within the current ``flush_interval_seconds`` window.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING
from uuid import uuid4

import aiosqlite

from agentic_evalkit.errors import DatasetIntegrityError, ManifestValidationError
from agentic_evalkit.models import SampleResult
from agentic_evalkit.redaction import DEFAULT_REDACTION_POLICY
from agentic_evalkit.redaction.scrub import CompiledRedactor

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl

if TYPE_CHECKING:
    from pathlib import Path
    from types import TracebackType
    from typing import BinaryIO

    from agentic_evalkit.models import EvalRunManifest, EvalSample, ResolvedDataset

DEFAULT_BATCH_SIZE = 32
DEFAULT_FLUSH_INTERVAL_SECONDS = 0.2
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


@dataclass(frozen=True, slots=True)
class _StartOp:
    sample_id: str
    attempt: int


@dataclass(frozen=True, slots=True)
class _SaveOp:
    sample_id: str
    attempt: int
    payload: str
    checksum: str


_PendingOp = _StartOp | _SaveOp


class RunCheckpoint:
    """Async checkpoint store backed by ``aiosqlite`` with batched WAL writes.

    Attempt start/save updates are buffered and committed in batched
    transactions on ``batch_size``, ``flush_interval_seconds`` expiry, explicit
    :meth:`flush`, run completion/cancellation, and context exit. An uncatchable
    ``SIGKILL`` may lose updates buffered within the current flush interval.
    """

    def __init__(
        self,
        directory: Path,
        *,
        resume: bool = False,
        retry_interrupted: bool = False,
        batch_size: int = DEFAULT_BATCH_SIZE,
        flush_interval_seconds: float = DEFAULT_FLUSH_INTERVAL_SECONDS,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if flush_interval_seconds <= 0:
            raise ValueError(f"flush_interval_seconds must be > 0, got {flush_interval_seconds}")
        self.directory = directory
        self.resume = resume
        self.retry_interrupted = retry_interrupted
        self.batch_size = batch_size
        self.flush_interval_seconds = flush_interval_seconds
        self.run_id = str(uuid4())
        self.started_at = datetime.now(UTC)
        self._lock = ProcessLock(directory / ".checkpoint.lock")
        self._connection: aiosqlite.Connection | None = None
        self._manifest: EvalRunManifest | None = None
        self._dataset: ResolvedDataset | None = None
        self._redactor = CompiledRedactor(DEFAULT_REDACTION_POLICY)
        self._pending: list[_PendingOp] = []
        self._flush_lock = asyncio.Lock()
        self._in_flight_flush: asyncio.Task[None] | None = None
        self._timer_task: asyncio.Task[None] | None = None
        self._flush_error: BaseException | None = None

    @property
    def is_open(self) -> bool:
        return self._connection is not None

    @property
    def connection(self) -> aiosqlite.Connection:
        if self._connection is None:
            raise RuntimeError("checkpoint must be opened as a context manager")
        return self._connection

    async def __aenter__(self) -> RunCheckpoint:
        self._lock.__enter__()
        try:
            path = self.directory / "checkpoint.sqlite3"
            exists = await asyncio.to_thread(path.exists)
            if exists and not self.resume:
                raise ManifestValidationError(
                    message="checkpoint exists; use resume or a new run directory"
                )
            if not exists and self.resume:
                raise ManifestValidationError(message="cannot resume: checkpoint does not exist")
            self._connection = await aiosqlite.connect(path)
            await self.connection.execute(f"PRAGMA busy_timeout={_BUSY_TIMEOUT_MS}")
            await self.connection.execute("PRAGMA journal_mode=WAL")
            await self.connection.execute("PRAGMA synchronous=NORMAL")
            await self.connection.executescript(_SCHEMA_SQL)
            cursor = await self.connection.execute("SELECT key, value FROM metadata")
            saved = {str(key): str(value) for key, value in await cursor.fetchall()}
            if exists:
                self.run_id = saved["run_id"]
                self.started_at = datetime.fromisoformat(saved["started_at"])
            else:
                await self.connection.executemany(
                    "INSERT INTO metadata VALUES (?, ?)",
                    (
                        ("run_id", self.run_id),
                        ("started_at", self.started_at.isoformat()),
                    ),
                )
                await self.connection.commit()
            return self
        except BaseException:
            await self.__aexit__(None, None, None)
            raise

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        try:
            await self._cancel_timer()
            if self._connection is not None:
                try:
                    await self._drain_on_close(suppress_errors=exc_type is not None)
                finally:
                    conn = self._connection
                    self._connection = None
                    await conn.close()
        finally:
            self._lock.__exit__()

    async def _cancel_timer(self) -> None:
        timer = self._timer_task
        self._timer_task = None
        if timer is not None and not timer.done():
            timer.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await timer

    async def _drain_on_close(self, *, suppress_errors: bool) -> None:
        try:
            if self._in_flight_flush is not None:
                in_flight = self._in_flight_flush
                self._in_flight_flush = None
                await in_flight
            if self._pending:
                await self._flush_pending()
            self._raise_if_flush_error()
        except Exception:
            if not suppress_errors:
                raise

    def _raise_if_flush_error(self) -> None:
        if self._flush_error is not None:
            error = self._flush_error
            self._flush_error = None
            raise error

    def _ensure_flush_timer(self) -> None:
        if self._timer_task is None or self._timer_task.done():
            self._timer_task = asyncio.create_task(self._delayed_flush())

    async def _delayed_flush(self) -> None:
        try:
            await asyncio.sleep(self.flush_interval_seconds)
            await self.flush()
        except asyncio.CancelledError:
            raise
        except Exception as error:
            self._flush_error = error
        finally:
            if self._timer_task is asyncio.current_task():
                self._timer_task = None

    async def _maybe_flush(self) -> None:
        if len(self._pending) >= self.batch_size:
            await self.flush()
        else:
            self._ensure_flush_timer()

    async def flush(self) -> None:
        """Commit all buffered attempt updates in batched SQLite transactions."""
        self._raise_if_flush_error()
        while self._pending or (
            self._in_flight_flush is not None and not self._in_flight_flush.done()
        ):
            if self._in_flight_flush is None or self._in_flight_flush.done():
                self._in_flight_flush = asyncio.create_task(self._flush_pending())
            await asyncio.shield(self._in_flight_flush)

    async def _flush_pending(self) -> None:
        try:
            async with self._flush_lock:
                while self._pending:
                    batch = self._pending
                    self._pending = []
                    conn = self.connection
                    try:
                        for op in batch:
                            if isinstance(op, _StartOp):
                                await conn.execute(
                                    "INSERT INTO attempts(sample_id, attempt, status, executions) "
                                    "VALUES (?, ?, 'running', 1) "
                                    "ON CONFLICT(sample_id, attempt) DO UPDATE "
                                    "SET status='running', executions=executions+1 "
                                    "WHERE status != 'completed'",
                                    (op.sample_id, op.attempt),
                                )
                            else:
                                cursor = await conn.execute(
                                    "UPDATE attempts SET status='completed', payload=?, checksum=? "
                                    "WHERE sample_id=? AND attempt=? AND status='running'",
                                    (op.payload, op.checksum, op.sample_id, op.attempt),
                                )
                                if cursor.rowcount != 1:
                                    raise DatasetIntegrityError(
                                        message=(
                                            "checkpoint attempt was not running "
                                            "or is already complete"
                                        )
                                    )
                        await conn.commit()
                    except BaseException:
                        await conn.rollback()
                        raise
        finally:
            if self._in_flight_flush is asyncio.current_task():
                self._in_flight_flush = None

    async def begin(
        self, manifest: EvalRunManifest, dataset: ResolvedDataset, samples: tuple[EvalSample, ...]
    ) -> None:
        identity = digest(
            {
                "manifest": manifest.model_dump(mode="json"),
                "dataset": dataset.model_dump(mode="json"),
                "samples": [sample.model_dump(mode="json") for sample in samples],
            }
        )
        cursor = await self.connection.execute("SELECT value FROM metadata WHERE key='identity'")
        saved = await cursor.fetchone()
        if saved is not None and saved[0] != identity:
            raise DatasetIntegrityError(
                message="checkpoint inputs or provenance changed; start a new run"
            )
        if len({sample.sample_id for sample in samples}) != len(samples):
            raise ManifestValidationError(message="duplicate sample ids cannot be checkpointed")
        cursor = await self.connection.execute(
            "SELECT COUNT(*) FROM attempts WHERE status='running'"
        )
        row = await cursor.fetchone()
        inflight = int(row[0]) if row is not None else 0
        if inflight and not self.retry_interrupted:
            raise ManifestValidationError(
                message=(
                    f"{inflight} interrupted attempt(s) may have performed side effects; "
                    "resume with --retry-interrupted only after checking target isolation"
                )
            )
        try:
            await self.connection.execute(
                "INSERT OR IGNORE INTO metadata VALUES ('identity', ?)", (identity,)
            )
            await self.connection.execute(
                "UPDATE attempts SET status='pending' WHERE status='running'"
            )
            await self.connection.commit()
        except BaseException:
            await self.connection.rollback()
            raise
        self._manifest = self._redactor.redact_manifest(manifest)
        self._dataset = self._redactor.redact_resolved_dataset(dataset)

    async def completed(self) -> dict[tuple[str, int], SampleResult]:
        await self.flush()
        results: dict[tuple[str, int], SampleResult] = {}
        cursor = await self.connection.execute(
            "SELECT sample_id, attempt, payload, checksum FROM attempts WHERE status='completed'"
        )
        rows = await cursor.fetchall()
        for sample_id, attempt, payload, checksum in rows:
            if digest(payload) != checksum:
                raise DatasetIntegrityError(message="checkpoint result checksum mismatch")
            result = SampleResult.model_validate_json(payload)
            if result.sample.sample_id != sample_id or result.execution.attempt != attempt:
                raise DatasetIntegrityError(message="checkpoint result identity mismatch")
            results[sample_id, attempt] = result
        return results

    async def start(self, sample_id: str, attempt: int) -> None:
        self._raise_if_flush_error()
        self._pending.append(_StartOp(sample_id=sample_id, attempt=attempt))
        await self._maybe_flush()

    async def save(self, result: SampleResult) -> None:
        if self._manifest is None or self._dataset is None:
            raise RuntimeError("begin must precede save")
        self._raise_if_flush_error()
        redacted = self._redactor.redact_sample(result)
        payload = redacted.model_dump_json()
        self._pending.append(
            _SaveOp(
                sample_id=result.sample.sample_id,
                attempt=result.execution.attempt,
                payload=payload,
                checksum=digest(payload),
            )
        )
        await self._maybe_flush()
