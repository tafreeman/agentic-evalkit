"""HttpTarget: calls an HTTP endpoint as the system under test (design §8).

Each request and response is a JSON object tagged with a schema/protocol
version number, so both sides agree on the message format.

Rather than creating its own HTTP client, this class is handed an
already-configured ``httpx.AsyncClient`` from outside. That lets tests
pass in a fake client (a ``MockTransport``) that never makes a real
network call, while production code can pass in a client that is already
set up with connection pooling, proxy settings, and TLS/certificate
configuration -- none of which this class needs to know about.

Retry, timeout, and header-redaction behavior are shared with the built-in
provider targets via :mod:`agentic_evalkit.targets._http_common`.
"""

import hashlib
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Final

import httpx

from agentic_evalkit.models import EvalSample, ExecutionStatus, NormalizedExecutionResult
from agentic_evalkit.targets._http_common import (
    DEFAULT_BASE_DELAY_SECONDS,
    DEFAULT_MAX_DELAY_SECONDS,
    DEFAULT_MAX_RETRIES,
    DEFAULT_RETRYABLE_STATUS_CODES,
    HeaderProvider,
    SleepFn,
    build_http_error_result,
    default_sleep,
    post_json_with_retries,
    redact_headers,
)

if TYPE_CHECKING:
    from pydantic import JsonValue

_PROTOCOL_VERSION: Final[str] = "1"
_RETRYABLE_STATUS_CODES: Final[frozenset[int]] = DEFAULT_RETRYABLE_STATUS_CODES
_DEFAULT_MAX_RETRIES: Final[int] = DEFAULT_MAX_RETRIES
_DEFAULT_BASE_DELAY_SECONDS: Final[float] = DEFAULT_BASE_DELAY_SECONDS
_DEFAULT_MAX_DELAY_SECONDS: Final[float] = DEFAULT_MAX_DELAY_SECONDS

_default_sleep = default_sleep
_redact_headers = redact_headers


def _fingerprint(name: str, url: str) -> str:
    digest = hashlib.sha256(f"{name}:{url}".encode()).hexdigest()[:16]
    return f"http:{name}:{digest}"


class HttpTarget:
    """Invokes a remote HTTP endpoint as the system under test."""

    def __init__(
        self,
        *,
        client: httpx.AsyncClient,
        url: str,
        name: str,
        headers: HeaderProvider | None = None,
        max_retries: int = _DEFAULT_MAX_RETRIES,
        base_delay_seconds: float = _DEFAULT_BASE_DELAY_SECONDS,
        max_delay_seconds: float = _DEFAULT_MAX_DELAY_SECONDS,
        sleep: SleepFn = _default_sleep,
        allow_private_targets: bool = False,
    ) -> None:
        self._client = client
        self._url = url
        self._name = name
        self._headers = headers
        self._max_retries = max_retries
        self._base_delay_seconds = base_delay_seconds
        self._max_delay_seconds = max_delay_seconds
        self._sleep = sleep
        self._allow_private_targets = allow_private_targets
        self._fingerprint = _fingerprint(name, url)

    async def execute(
        self,
        sample: EvalSample,
        *,
        attempt: int,
        timeout_seconds: float | None,
        trace_id: str | None = None,
    ) -> NormalizedExecutionResult:
        started_at = datetime.now(UTC)
        outcome = await post_json_with_retries(
            client=self._client,
            url=self._url,
            payload={
                "schema_version": _PROTOCOL_VERSION,
                "sample_id": sample.sample_id,
                "input": sample.input,
                "attempt": attempt,
                "trace_id": trace_id,
            },
            headers=self._headers,
            timeout_seconds=timeout_seconds,
            timeout_label=f"http target {self._name!r}",
            max_retries=self._max_retries,
            base_delay_seconds=self._base_delay_seconds,
            max_delay_seconds=self._max_delay_seconds,
            retryable_status_codes=_RETRYABLE_STATUS_CODES,
            sleep=self._sleep,
            allow_private_targets=self._allow_private_targets,
        )
        if outcome.response is None:
            return self._error_result(
                sample,
                attempt=attempt,
                status=outcome.status or ExecutionStatus.ERROR,
                started_at=started_at,
                error_type=outcome.error_type or "UnknownError",
                message=outcome.error_message or "HTTP request failed",
                request_headers=(
                    None if outcome.status is ExecutionStatus.TIMEOUT else outcome.request_headers
                ),
                response_status=outcome.response_status,
            )

        return self._parse_response(
            sample,
            attempt=attempt,
            started_at=started_at,
            response=outcome.response,
            request_headers=outcome.request_headers,
        )

    def _parse_response(
        self,
        sample: EvalSample,
        *,
        attempt: int,
        started_at: datetime,
        response: httpx.Response,
        request_headers: dict[str, str],
    ) -> NormalizedExecutionResult:
        try:
            payload = response.json()
        except ValueError as exc:
            return self._error_result(
                sample,
                attempt=attempt,
                status=ExecutionStatus.ERROR,
                started_at=started_at,
                error_type="JSONDecodeError",
                message=f"malformed JSON response: {exc}",
                request_headers=request_headers,
                response_status=response.status_code,
            )

        if not isinstance(payload, dict):
            return self._error_result(
                sample,
                attempt=attempt,
                status=ExecutionStatus.ERROR,
                started_at=started_at,
                error_type="TypeError",
                message=f"response must be a JSON object, got {type(payload).__name__}",
                request_headers=request_headers,
                response_status=response.status_code,
            )

        response_sample_id = payload.get("sample_id")
        if response_sample_id != sample.sample_id:
            return self._error_result(
                sample,
                attempt=attempt,
                status=ExecutionStatus.ERROR,
                started_at=started_at,
                error_type="SampleIdMismatch",
                message=(
                    f"response sample_id {response_sample_id!r} did not match "
                    f"request sample_id {sample.sample_id!r}"
                ),
                request_headers=request_headers,
                response_status=response.status_code,
            )

        output = payload.get("output")
        if output is not None and not isinstance(output, dict):
            return self._error_result(
                sample,
                attempt=attempt,
                status=ExecutionStatus.ERROR,
                started_at=started_at,
                error_type="TypeError",
                message=f"response output must be a JSON object, got {type(output).__name__}",
                request_headers=request_headers,
                response_status=response.status_code,
            )

        completed_metadata: dict[str, JsonValue] = {
            "request_headers": dict(request_headers),
            "response_status": response.status_code,
        }
        return NormalizedExecutionResult(
            sample_id=sample.sample_id,
            attempt=attempt,
            output=output,
            status=ExecutionStatus.COMPLETED,
            target_fingerprint=self._fingerprint,
            environment_metadata=completed_metadata,
            started_at=started_at,
            finished_at=datetime.now(UTC),
        )

    def _error_result(
        self,
        sample: EvalSample,
        *,
        attempt: int,
        status: ExecutionStatus,
        started_at: datetime,
        error_type: str,
        message: str,
        request_headers: dict[str, str] | None = None,
        response_status: int | None = None,
    ) -> NormalizedExecutionResult:
        return build_http_error_result(
            sample,
            attempt=attempt,
            status=status,
            started_at=started_at,
            error_type=error_type,
            message=message,
            target_fingerprint=self._fingerprint,
            request_headers=request_headers,
            response_status=response_status,
        )
