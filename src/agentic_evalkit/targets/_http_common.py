"""Shared HTTP transport, retry, timeout, header-redaction, and prompt helpers.

Used by :class:`~agentic_evalkit.targets.http.HttpTarget`,
:class:`~agentic_evalkit.targets.openai.OpenAiTarget`, and
:class:`~agentic_evalkit.targets.anthropic.AnthropicTarget` so retry backoff,
``Retry-After`` handling, timeout isolation, and credential header redaction
stay consistent across all HTTP-backed targets.
"""

from __future__ import annotations

import asyncio
import json
import math
import random
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import httpx
from jinja2 import StrictUndefined, Template
from jinja2.sandbox import SandboxedEnvironment

from agentic_evalkit.models import ExecutionStatus, NormalizedExecutionResult
from agentic_evalkit.models._http_security import (
    ALLOWED_CREDENTIAL_HOOK_NAMES as ALLOWED_CREDENTIAL_HOOK_NAMES,
)
from agentic_evalkit.models._http_security import (
    ALLOWED_CREDENTIAL_HOOK_PREFIXES as ALLOWED_CREDENTIAL_HOOK_PREFIXES,
)
from agentic_evalkit.models._http_security import (
    HostResolver as HostResolver,
)
from agentic_evalkit.models._http_security import (
    is_custom_base_url as is_custom_base_url,
)
from agentic_evalkit.models._http_security import (
    validate_credential_hook as validate_credential_hook,
)
from agentic_evalkit.models._http_security import (
    validate_outbound_url as validate_outbound_url,
)
from agentic_evalkit.targets._errors import build_target_error_result

if TYPE_CHECKING:
    from datetime import datetime

    from pydantic import JsonValue

    from agentic_evalkit.models import EvalSample

DEFAULT_RETRYABLE_STATUS_CODES: Final[frozenset[int]] = frozenset({429, 502, 503, 504})
PROVIDER_RETRYABLE_STATUS_CODES: Final[frozenset[int]] = frozenset({429, 500, 502, 503, 504, 529})
REDACTED_HEADER_NAMES: Final[frozenset[str]] = frozenset(
    {"authorization", "proxy-authorization", "x-api-key"}
)
DEFAULT_MAX_RETRIES: Final[int] = 3
DEFAULT_BASE_DELAY_SECONDS: Final[float] = 0.1
DEFAULT_MAX_DELAY_SECONDS: Final[float] = 5.0

_AUTO_PROMPT_KEYS: Final[tuple[str, ...]] = ("prompt", "question", "input", "text", "query")

HeaderProvider = Callable[[], Mapping[str, str]]
SleepFn = Callable[[float], Awaitable[None]]

_JINJA_ENV = SandboxedEnvironment(
    autoescape=False,
    undefined=StrictUndefined,
)


async def default_sleep(seconds: float) -> None:
    await asyncio.sleep(seconds)


def redact_headers(headers: Mapping[str, str]) -> dict[str, str]:
    """Return a copy of ``headers`` with sensitive credential values redacted."""
    return {
        key: ("***redacted***" if key.lower() in REDACTED_HEADER_NAMES else value)
        for key, value in headers.items()
    }


def parse_retry_after(response: httpx.Response) -> float | None:
    """Parse a finite numeric ``Retry-After`` header in seconds, clamping negatives to 0."""
    header_value = response.headers.get("Retry-After")
    if header_value is None:
        return None
    try:
        value = float(header_value)
    except ValueError:
        return None
    if not math.isfinite(value):
        return None
    return max(0.0, value)


def _transport_error_message(exc: httpx.TransportError) -> str:
    """Describe a transport error without repeating a credential.

    httpx refuses an illegal header before sending it, and its error quotes the
    whole value. A key with a trailing newline would end up in the saved result.
    """
    if isinstance(exc, httpx.LocalProtocolError):
        return (
            "the request could not be sent because a header or the URL is not valid; "
            "check the credential for spaces or line breaks"
        )
    return str(exc)


async def backoff(
    retry_index: int,
    *,
    base_delay_seconds: float,
    max_delay_seconds: float,
    retry_after: float | None,
    sleep: SleepFn,
) -> None:
    """Wait either a capped ``Retry-After`` delay or a capped jittered exponential delay."""
    if retry_after is not None and math.isfinite(retry_after):
        await sleep(min(max(0.0, retry_after), max_delay_seconds))
        return
    exponential = base_delay_seconds * (2**retry_index)
    capped = min(exponential, max_delay_seconds)
    jittered = capped * (0.5 + random.random() / 2)  # noqa: S311 -- backoff jitter, not security-sensitive
    await sleep(jittered)


def compile_prompt_template(prompt_template: str | None) -> Template | None:
    """Compile an optional Jinja2 prompt template in a sandboxed strict environment."""
    if prompt_template is None:
        return None
    return _JINJA_ENV.from_string(prompt_template)


def render_prompt(
    sample: EvalSample,
    *,
    prompt_field: str | None,
    prompt_template: Template | None,
) -> str:
    """Extract or render the user prompt text from ``sample``."""
    if prompt_template is not None:
        context: dict[str, object] = dict(sample.input)
        context.setdefault("input", sample.input)
        context.setdefault("sample", sample)
        return prompt_template.render(**context)

    if prompt_field is not None:
        value = sample.input.get(prompt_field)
        if not isinstance(value, str):
            found = type(value).__name__ if prompt_field in sample.input else "nothing"
            raise TypeError(
                f"sample input field {prompt_field!r} must hold a string prompt, found {found}"
            )
        return value

    for key in _AUTO_PROMPT_KEYS:
        candidate = sample.input.get(key)
        if isinstance(candidate, str):
            return candidate

    if len(sample.input) == 1:
        sole_value = next(iter(sample.input.values()))
        if isinstance(sole_value, str):
            return sole_value

    return json.dumps(sample.input, sort_keys=True)


def normalize_endpoint_url(base_url: str, *, version_prefix: str, path_suffix: str) -> str:
    """Join ``base_url`` with a provider API path without duplicating ``/v1`` or the endpoint."""
    cleaned = base_url.rstrip("/")
    if cleaned.endswith(path_suffix):
        return cleaned
    if cleaned.endswith(version_prefix):
        return f"{cleaned}{path_suffix}"
    return f"{cleaned}{version_prefix}{path_suffix}"


@dataclass(frozen=True)
class HttpAttemptResult:
    """Outcome of a retried HTTP POST attempt."""

    response: httpx.Response | None
    request_headers: dict[str, str]
    status: ExecutionStatus | None = None
    error_type: str | None = None
    error_message: str | None = None
    response_status: int | None = None


async def post_json_with_retries(
    *,
    client: httpx.AsyncClient,
    url: str,
    payload: Mapping[str, object],
    headers: HeaderProvider | None,
    timeout_seconds: float | None,
    timeout_label: str,
    max_retries: int = DEFAULT_MAX_RETRIES,
    base_delay_seconds: float = DEFAULT_BASE_DELAY_SECONDS,
    max_delay_seconds: float = DEFAULT_MAX_DELAY_SECONDS,
    retryable_status_codes: frozenset[int] = DEFAULT_RETRYABLE_STATUS_CODES,
    sleep: SleepFn = default_sleep,
    allow_private_targets: bool = False,
    resolver: HostResolver | None = None,
) -> HttpAttemptResult:
    """POST ``payload`` as JSON with timeout isolation, bounded retries, and header redaction."""
    try:
        async with asyncio.timeout(timeout_seconds):
            return await _post_loop(
                client=client,
                url=url,
                payload=payload,
                headers=headers,
                max_retries=max_retries,
                base_delay_seconds=base_delay_seconds,
                max_delay_seconds=max_delay_seconds,
                retryable_status_codes=retryable_status_codes,
                sleep=sleep,
                allow_private_targets=allow_private_targets,
                resolver=resolver,
            )
    except TimeoutError:
        return HttpAttemptResult(
            response=None,
            request_headers=redact_headers(dict(headers())) if headers else {},
            status=ExecutionStatus.TIMEOUT,
            error_type="TimeoutError",
            error_message=f"{timeout_label} exceeded {timeout_seconds}s timeout",
        )


async def _post_loop(
    *,
    client: httpx.AsyncClient,
    url: str,
    payload: Mapping[str, object],
    headers: HeaderProvider | None,
    max_retries: int,
    base_delay_seconds: float,
    max_delay_seconds: float,
    retryable_status_codes: frozenset[int],
    sleep: SleepFn,
    allow_private_targets: bool = False,
    resolver: HostResolver | None = None,
) -> HttpAttemptResult:
    request_headers = redact_headers(dict(headers())) if headers else {}
    last_error_type = "UnknownError"
    last_error_message = "no request attempt was made"

    for retry_index in range(max_retries + 1):
        try:
            validate_outbound_url(
                url,
                allow_private=allow_private_targets,
                resolver=resolver,
            )
        except ValueError as exc:
            return HttpAttemptResult(
                response=None,
                request_headers=request_headers,
                status=ExecutionStatus.ERROR,
                error_type="InvalidTargetUrl",
                error_message=str(exc),
            )

        try:
            raw_headers = dict(headers()) if headers else {}
            response = await client.post(
                url,
                json=payload,
                headers=raw_headers,
                follow_redirects=False,
            )
        except httpx.TransportError as exc:
            last_error_type = type(exc).__name__
            last_error_message = _transport_error_message(exc)
            if retry_index < max_retries:
                await backoff(
                    retry_index,
                    base_delay_seconds=base_delay_seconds,
                    max_delay_seconds=max_delay_seconds,
                    retry_after=None,
                    sleep=sleep,
                )
                continue
            return HttpAttemptResult(
                response=None,
                request_headers=request_headers,
                status=ExecutionStatus.ERROR,
                error_type=last_error_type,
                error_message=last_error_message,
            )

        if response.is_redirect or 300 <= response.status_code < 400:
            return HttpAttemptResult(
                response=None,
                request_headers=request_headers,
                status=ExecutionStatus.ERROR,
                error_type="RedirectBlockedError",
                error_message=(
                    "HTTP redirects are disabled for target requests "
                    f"(received status {response.status_code})"
                ),
                response_status=response.status_code,
            )

        if response.status_code in retryable_status_codes:
            last_error_type = "RetryableHttpStatus"
            last_error_message = f"received retryable status {response.status_code}"
            if retry_index < max_retries:
                await backoff(
                    retry_index,
                    base_delay_seconds=base_delay_seconds,
                    max_delay_seconds=max_delay_seconds,
                    retry_after=parse_retry_after(response),
                    sleep=sleep,
                )
                continue
            return HttpAttemptResult(
                response=None,
                request_headers=request_headers,
                status=ExecutionStatus.ERROR,
                error_type=last_error_type,
                error_message=last_error_message,
                response_status=response.status_code,
            )

        if response.status_code >= 400:
            return HttpAttemptResult(
                response=None,
                request_headers=request_headers,
                status=ExecutionStatus.ERROR,
                error_type="HttpStatusError",
                error_message=f"received non-retryable status {response.status_code}",
                response_status=response.status_code,
            )

        return HttpAttemptResult(response=response, request_headers=request_headers)

    return HttpAttemptResult(
        response=None,
        request_headers=request_headers,
        status=ExecutionStatus.ERROR,
        error_type=last_error_type,
        error_message=last_error_message,
    )


def build_http_error_result(
    sample: EvalSample,
    *,
    attempt: int,
    status: ExecutionStatus,
    started_at: datetime,
    error_type: str,
    message: str,
    target_fingerprint: str,
    request_headers: dict[str, str] | None = None,
    response_status: int | None = None,
    model_name: str | None = None,
    include_latency: bool = False,
) -> NormalizedExecutionResult:
    """Build a ``NormalizedExecutionResult`` for an HTTP target error or timeout."""
    environment_metadata: dict[str, JsonValue] = {}
    if request_headers is not None:
        environment_metadata["request_headers"] = dict(request_headers)
    if response_status is not None:
        environment_metadata["response_status"] = response_status
    return build_target_error_result(
        sample,
        attempt=attempt,
        status=status,
        started_at=started_at,
        error_type=error_type,
        message=message,
        target_fingerprint=target_fingerprint,
        environment_metadata=environment_metadata,
        model_name=model_name,
        include_latency=include_latency,
    )
