"""Unit tests for the shared target error-result builder."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

import pytest

from agentic_evalkit.models import EvalSample, ExecutionStatus
from agentic_evalkit.targets._errors import build_target_error_result

if TYPE_CHECKING:
    from pydantic import JsonValue


def _sample(sample_id: str = "s1") -> EvalSample:
    return EvalSample(
        sample_id=sample_id,
        input={"prompt": "hi"},
        source_digest="sha256:0000",
        adapter="unit-test",
    )


@pytest.mark.parametrize(
    ("status", "expected_code"),
    [
        (ExecutionStatus.TIMEOUT, "target_timeout"),
        (ExecutionStatus.ERROR, "target_failure"),
        (ExecutionStatus.FAILED, "target_failure"),
        (ExecutionStatus.CANCELLED, "target_failure"),
    ],
)
def test_taxonomy_code_fallback_by_status(status: ExecutionStatus, expected_code: str) -> None:
    started_at = datetime.now(UTC)
    result = build_target_error_result(
        _sample(),
        attempt=2,
        status=status,
        started_at=started_at,
        error_type="RuntimeError",
        message="boom",
    )

    assert result.sample_id == "s1"
    assert result.attempt == 2
    assert result.status is status
    assert result.error == {
        "type": "RuntimeError",
        "code": expected_code,
        "message": "boom",
    }
    assert result.latency_ms is None
    assert result.tool_calls == ()
    assert result.environment_metadata == {}
    assert result.model_name is None
    assert result.target_fingerprint is None
    assert result.started_at == started_at
    assert result.finished_at >= started_at


def test_error_code_override_and_empty_fallback() -> None:
    started_at = datetime.now(UTC)

    overridden = build_target_error_result(
        _sample(),
        attempt=1,
        status=ExecutionStatus.TIMEOUT,
        started_at=started_at,
        error_type="TimeoutError",
        message="custom timeout",
        error_code="custom_code",
    )
    assert overridden.error is not None
    assert overridden.error["code"] == "custom_code"

    empty_override = build_target_error_result(
        _sample(),
        attempt=1,
        status=ExecutionStatus.TIMEOUT,
        started_at=started_at,
        error_type="TimeoutError",
        message="fallback timeout",
        error_code="",
    )
    assert empty_override.error is not None
    assert empty_override.error["code"] == "target_timeout"


def test_extra_merge_order_and_stderr_precedence() -> None:
    started_at = datetime.now(UTC)
    extra: dict[str, JsonValue] = {
        "code": "from_extra",
        "detail": {"exit_code": 2},
        "stderr": "from_extra_stderr",
    }
    result = build_target_error_result(
        _sample(),
        attempt=1,
        status=ExecutionStatus.ERROR,
        started_at=started_at,
        error_type="ServerError",
        message="failed",
        extra=extra,
        stderr_bytes=b"from_bytes",
    )

    assert result.error == {
        "type": "ServerError",
        "code": "from_extra",
        "message": "failed",
        "detail": {"exit_code": 2},
        "stderr": "from_bytes",
    }
    # Caller dict is not mutated.
    assert extra == {
        "code": "from_extra",
        "detail": {"exit_code": 2},
        "stderr": "from_extra_stderr",
    }


def test_stderr_bytes_invalid_utf8_and_empty_omission() -> None:
    started_at = datetime.now(UTC)

    invalid_utf8 = build_target_error_result(
        _sample(),
        attempt=1,
        status=ExecutionStatus.ERROR,
        started_at=started_at,
        error_type="ProcessError",
        message="bad bytes",
        stderr_bytes=b"prefix \xff\xfe suffix",
    )
    assert invalid_utf8.error is not None
    assert invalid_utf8.error["stderr"] == "prefix \ufffd\ufffd suffix"

    for empty in (None, b""):
        omitted = build_target_error_result(
            _sample(),
            attempt=1,
            status=ExecutionStatus.ERROR,
            started_at=started_at,
            error_type="ProcessError",
            message="no stderr",
            stderr_bytes=empty,
        )
        assert omitted.error is not None
        assert "stderr" not in omitted.error


def test_include_latency_and_optional_metadata_fields() -> None:
    started_at = datetime.now(UTC) - timedelta(milliseconds=25)
    tool_calls: tuple[dict[str, JsonValue], ...] = ({"name": "search", "arguments": {"q": "a"}},)
    env_meta: dict[str, JsonValue] = {"transport": "mcp", "pid": 42}

    without_latency = build_target_error_result(
        _sample(),
        attempt=1,
        status=ExecutionStatus.ERROR,
        started_at=started_at,
        error_type="Error",
        message="no latency",
    )
    assert without_latency.latency_ms is None

    with_latency = build_target_error_result(
        _sample(),
        attempt=3,
        status=ExecutionStatus.ERROR,
        started_at=started_at,
        error_type="Error",
        message="with latency",
        target_fingerprint="mcp:demo:abc123",
        tool_calls=tool_calls,
        environment_metadata=env_meta,
        model_name="claude-sonnet-4-6",
        include_latency=True,
    )
    assert with_latency.latency_ms is not None
    expected_ms = (with_latency.finished_at - started_at).total_seconds() * 1000.0
    assert with_latency.latency_ms == pytest.approx(expected_ms)
    assert with_latency.latency_ms >= 25.0
    assert with_latency.tool_calls == tool_calls
    assert with_latency.environment_metadata == env_meta
    assert with_latency.model_name == "claude-sonnet-4-6"
    assert with_latency.target_fingerprint == "mcp:demo:abc123"
