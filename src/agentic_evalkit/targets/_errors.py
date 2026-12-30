"""Shared error-result builder for execution target adapters.

Kept package-private and free of optional SDK imports so importing any
target adapter never pulls in unrelated transports or slows down CLI startup.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING, Final

from agentic_evalkit.models import ExecutionStatus, NormalizedExecutionResult

if TYPE_CHECKING:
    from pydantic import JsonValue

    from agentic_evalkit.models import EvalSample

_MS_PER_SECOND: Final[float] = 1000.0


def build_target_error_result(
    sample: EvalSample,
    *,
    attempt: int,
    status: ExecutionStatus,
    started_at: datetime,
    error_type: str,
    message: str,
    target_fingerprint: str | None = None,
    error_code: str | None = None,
    stderr_bytes: bytes | None = None,
    extra: dict[str, JsonValue] | None = None,
    tool_calls: tuple[dict[str, JsonValue], ...] = (),
    environment_metadata: dict[str, JsonValue] | None = None,
    model_name: str | None = None,
    include_latency: bool = False,
) -> NormalizedExecutionResult:
    """Assemble a ``NormalizedExecutionResult`` for a failed or timed-out attempt."""
    # Same stable taxonomy codes the runner's isolation path records, so
    # ``error["code"]`` has one schema regardless of the producing layer.
    error: dict[str, JsonValue] = {
        "type": error_type,
        "code": error_code
        or ("target_timeout" if status is ExecutionStatus.TIMEOUT else "target_failure"),
        "message": message,
    }
    if extra:
        error.update(extra)
    if stderr_bytes:
        # Turn the raw bytes into text so it reads naturally in reports.
        # Callers cap `stderr_bytes` before reaching here so this cannot
        # make the report unexpectedly huge.
        error["stderr"] = stderr_bytes.decode("utf-8", errors="replace")
    # `finished_at` is captured once and reused for the latency when enabled,
    # so the two fields can never disagree.
    finished_at = datetime.now(UTC)
    latency_ms = (
        (finished_at - started_at).total_seconds() * _MS_PER_SECOND if include_latency else None
    )
    return NormalizedExecutionResult(
        sample_id=sample.sample_id,
        attempt=attempt,
        tool_calls=tool_calls,
        latency_ms=latency_ms,
        model_name=model_name,
        status=status,
        error=error,
        environment_metadata=environment_metadata or {},
        target_fingerprint=target_fingerprint,
        started_at=started_at,
        finished_at=finished_at,
    )
