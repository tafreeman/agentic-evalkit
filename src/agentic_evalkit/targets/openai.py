"""OpenAiTarget: calls an OpenAI or OpenAI-compatible ``/v1/chat/completions`` endpoint.

Uses the package's base ``httpx`` and ``jinja2`` dependencies directly with no
third-party LLM SDK required (ADR-0009). Retry, timeout, and credential-header
redaction are shared with :class:`~agentic_evalkit.targets.http.HttpTarget`.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Final

from jinja2 import TemplateError

from agentic_evalkit.models import EvalSample, ExecutionStatus, NormalizedExecutionResult
from agentic_evalkit.models._http_security import (
    DEFAULT_OPENAI_BASE_URL as DEFAULT_OPENAI_BASE_URL,
)
from agentic_evalkit.targets._http_common import (
    DEFAULT_BASE_DELAY_SECONDS,
    DEFAULT_MAX_DELAY_SECONDS,
    DEFAULT_MAX_RETRIES,
    PROVIDER_RETRYABLE_STATUS_CODES,
    HeaderProvider,
    SleepFn,
    build_http_error_result,
    compile_prompt_template,
    default_sleep,
    normalize_endpoint_url,
    post_json_with_retries,
    render_prompt,
)

if TYPE_CHECKING:
    import httpx
    from pydantic import JsonValue

_MS_PER_SECOND: Final[float] = 1000.0


def _fingerprint(
    *,
    name: str,
    endpoint_url: str,
    model: str,
    system_prompt: str | None,
    prompt_field: str | None,
    prompt_template: str | None,
    output_key: str,
    temperature: float | None,
    max_tokens: int | None,
    top_p: float | None,
    seed: int | None,
) -> str:
    payload = {
        "name": name,
        "endpoint_url": endpoint_url,
        "model": model,
        "system_prompt": system_prompt,
        "prompt_field": prompt_field,
        "prompt_template": prompt_template,
        "output_key": output_key,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "top_p": top_p,
        "seed": seed,
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:16]
    return f"openai:{name}:{digest}"


def _int_or_none(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _extract_choice_text(payload: dict[str, object]) -> tuple[str, str | None]:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("response missing non-empty 'choices' list")
    first = choices[0]
    if not isinstance(first, dict):
        raise TypeError("response choices[0] must be a JSON object")
    message = first.get("message")
    if not isinstance(message, dict):
        raise TypeError("response choices[0].message must be a JSON object")

    content = message.get("content")
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        parts = [
            part["text"]
            for part in content
            if isinstance(part, dict)
            and part.get("type") == "text"
            and isinstance(part.get("text"), str)
        ]
        if not parts:
            raise ValueError("response choices[0].message.content contained no text parts")
        text = "".join(parts)
    else:
        raise TypeError(
            f"response choices[0].message.content must be a string or list, "
            f"got {type(content).__name__}"
        )

    raw_finish = first.get("finish_reason")
    finish_reason = raw_finish if isinstance(raw_finish, str) else None
    return text, finish_reason


class OpenAiTarget:
    """Invokes an OpenAI or OpenAI-compatible Chat Completions endpoint."""

    def __init__(
        self,
        *,
        client: httpx.AsyncClient,
        model: str,
        name: str | None = None,
        base_url: str = DEFAULT_OPENAI_BASE_URL,
        headers: HeaderProvider | None = None,
        system_prompt: str | None = None,
        prompt_field: str | None = None,
        prompt_template: str | None = None,
        output_key: str = "answer",
        temperature: float | None = None,
        max_tokens: int | None = None,
        top_p: float | None = None,
        seed: int | None = None,
        max_retries: int = DEFAULT_MAX_RETRIES,
        base_delay_seconds: float = DEFAULT_BASE_DELAY_SECONDS,
        max_delay_seconds: float = DEFAULT_MAX_DELAY_SECONDS,
        sleep: SleepFn = default_sleep,
        allow_private_targets: bool = False,
    ) -> None:
        if prompt_field is not None and prompt_template is not None:
            raise ValueError("choose either prompt_field or prompt_template, not both")

        self._client = client
        self._model = model
        self._name = name or model
        self._url = normalize_endpoint_url(
            base_url, version_prefix="/v1", path_suffix="/chat/completions"
        )
        self._headers = headers
        self._system_prompt = system_prompt
        self._prompt_field = prompt_field
        self._compiled_template = compile_prompt_template(prompt_template)
        self._output_key = output_key
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._top_p = top_p
        self._seed = seed
        self._max_retries = max_retries
        self._base_delay_seconds = base_delay_seconds
        self._max_delay_seconds = max_delay_seconds
        self._sleep = sleep
        self._allow_private_targets = allow_private_targets
        self._fingerprint = _fingerprint(
            name=self._name,
            endpoint_url=self._url,
            model=model,
            system_prompt=system_prompt,
            prompt_field=prompt_field,
            prompt_template=prompt_template,
            output_key=output_key,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            seed=seed,
        )

    async def execute(
        self,
        sample: EvalSample,
        *,
        attempt: int,
        timeout_seconds: float | None,
        trace_id: str | None = None,
    ) -> NormalizedExecutionResult:
        del trace_id  # OpenAI chat completions payloads do not accept arbitrary trace_id fields.
        started_at = datetime.now(UTC)

        try:
            prompt = render_prompt(
                sample,
                prompt_field=self._prompt_field,
                prompt_template=self._compiled_template,
            )
        except (TypeError, TemplateError) as exc:
            return build_http_error_result(
                sample,
                attempt=attempt,
                status=ExecutionStatus.ERROR,
                started_at=started_at,
                error_type=type(exc).__name__,
                message=str(exc),
                target_fingerprint=self._fingerprint,
                model_name=self._model,
                include_latency=True,
            )

        messages: list[dict[str, str]] = []
        if self._system_prompt is not None:
            messages.append({"role": "system", "content": self._system_prompt})
        messages.append({"role": "user", "content": prompt})

        request_body: dict[str, object] = {
            "model": self._model,
            "messages": messages,
        }
        if self._temperature is not None:
            request_body["temperature"] = self._temperature
        if self._max_tokens is not None:
            request_body["max_tokens"] = self._max_tokens
        if self._top_p is not None:
            request_body["top_p"] = self._top_p
        if self._seed is not None:
            request_body["seed"] = self._seed

        outcome = await post_json_with_retries(
            client=self._client,
            url=self._url,
            payload=request_body,
            headers=self._headers,
            timeout_seconds=timeout_seconds,
            timeout_label=f"openai target {self._name!r}",
            max_retries=self._max_retries,
            base_delay_seconds=self._base_delay_seconds,
            max_delay_seconds=self._max_delay_seconds,
            retryable_status_codes=PROVIDER_RETRYABLE_STATUS_CODES,
            sleep=self._sleep,
            allow_private_targets=self._allow_private_targets,
        )
        if outcome.response is None:
            return build_http_error_result(
                sample,
                attempt=attempt,
                status=outcome.status or ExecutionStatus.ERROR,
                started_at=started_at,
                error_type=outcome.error_type or "UnknownError",
                message=outcome.error_message or "OpenAI request failed",
                target_fingerprint=self._fingerprint,
                request_headers=outcome.request_headers,
                response_status=outcome.response_status,
                model_name=self._model,
                include_latency=True,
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
            return build_http_error_result(
                sample,
                attempt=attempt,
                status=ExecutionStatus.ERROR,
                started_at=started_at,
                error_type="JSONDecodeError",
                message=f"malformed JSON response: {exc}",
                target_fingerprint=self._fingerprint,
                request_headers=request_headers,
                response_status=response.status_code,
                model_name=self._model,
                include_latency=True,
            )

        if not isinstance(payload, dict):
            return build_http_error_result(
                sample,
                attempt=attempt,
                status=ExecutionStatus.ERROR,
                started_at=started_at,
                error_type="TypeError",
                message=f"response must be a JSON object, got {type(payload).__name__}",
                target_fingerprint=self._fingerprint,
                request_headers=request_headers,
                response_status=response.status_code,
                model_name=self._model,
                include_latency=True,
            )

        try:
            text, finish_reason = _extract_choice_text(payload)
        except (TypeError, ValueError) as exc:
            return build_http_error_result(
                sample,
                attempt=attempt,
                status=ExecutionStatus.ERROR,
                started_at=started_at,
                error_type=type(exc).__name__,
                message=str(exc),
                target_fingerprint=self._fingerprint,
                request_headers=request_headers,
                response_status=response.status_code,
                model_name=self._model,
                include_latency=True,
            )

        usage = payload.get("usage")
        input_tokens = _int_or_none(usage.get("prompt_tokens")) if isinstance(usage, dict) else None
        output_tokens = (
            _int_or_none(usage.get("completion_tokens")) if isinstance(usage, dict) else None
        )
        raw_model = payload.get("model")
        served_model = raw_model if isinstance(raw_model, str) and raw_model else self._model

        finished_at = datetime.now(UTC)
        latency_ms = (finished_at - started_at).total_seconds() * _MS_PER_SECOND
        metadata: dict[str, JsonValue] = {
            "endpoint": self._url,
            "request_headers": dict(request_headers),
            "response_status": response.status_code,
        }
        if finish_reason is not None:
            metadata["finish_reason"] = finish_reason

        return NormalizedExecutionResult(
            sample_id=sample.sample_id,
            attempt=attempt,
            output={self._output_key: text},
            latency_ms=latency_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            model_name=served_model,
            status=ExecutionStatus.COMPLETED,
            target_fingerprint=self._fingerprint,
            environment_metadata=metadata,
            started_at=started_at,
            finished_at=finished_at,
        )
