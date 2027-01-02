"""Built-in HTTP LLM judge client implementing :class:`JudgeClient` over ``httpx``.

Calls an OpenAI-compatible ``/chat/completions`` endpoint using the core
``httpx`` dependency (no vendor-specific SDKs), computes a deterministic
SHA-256 fingerprint from canonicalized endpoint, model, rubric, and sampling
settings, supports :class:`JudgeGrader` position-bias probes
(``request.metadata.get("reversed")``), retries transient HTTP 429 and 5xx
failures, and maps operational outcomes and refusals to
:class:`JudgeResponseStatus`.
"""

from __future__ import annotations

import asyncio
import json
import math
import random
from collections.abc import Awaitable, Callable, Iterable, Mapping
from typing import TYPE_CHECKING, Final
from urllib.parse import urlsplit, urlunsplit

import httpcore
import httpx

from agentic_evalkit._hashing import sha256_digest
from agentic_evalkit.errors import ManifestValidationError
from agentic_evalkit.graders.judge import (
    JudgeRequest,
    JudgeResponse,
    JudgeResponseStatus,
)
from agentic_evalkit.models._url_safety import (
    resolve_and_validate_host,
    validate_judge_base_url,
)

if TYPE_CHECKING:
    from agentic_evalkit.models.rubric import Rubric

__all__ = [
    "HttpLlmJudgeClient",
]

_DEFAULT_TIMEOUT_SECONDS: Final[float] = 30.0
_DEFAULT_MAX_RETRIES: Final[int] = 3
_DEFAULT_BASE_DELAY_SECONDS: Final[float] = 0.1
_DEFAULT_MAX_DELAY_SECONDS: Final[float] = 5.0

HeaderProvider = Callable[[], Mapping[str, str]]
SleepFn = Callable[[float], Awaitable[None]]


async def _default_sleep(seconds: float) -> None:
    await asyncio.sleep(seconds)


def _canonical_chat_completions_url(base_url: str) -> str:
    parsed = urlsplit(base_url.strip())
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    path = parsed.path.rstrip("/")
    if not path.endswith("/chat/completions"):
        path = f"{path}/chat/completions"
    return urlunsplit((scheme, netloc, path, "", ""))


def _compute_fingerprint(
    *,
    endpoint: str,
    model: str,
    rubric: Rubric,
    temperature: float,
    max_tokens: int | None,
    seed: int | None,
) -> str:
    payload = {
        "protocol": "llm-judge@1",
        "endpoint": endpoint,
        "model": model,
        "rubric": rubric.model_dump(mode="json"),
        "sampling": {
            "temperature": temperature,
            "max_tokens": max_tokens,
            "seed": seed,
        },
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256_digest(canonical)


def _strip_markdown_fences(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1]).strip()
    return text


def _is_retryable_status(status_code: int) -> bool:
    return status_code == 429 or 500 <= status_code < 600


class _SsrfGuardedNetworkBackend(httpcore.AsyncNetworkBackend):
    """Async network backend that validates DNS resolution and pins TCP connections."""

    def __init__(self, inner: httpcore.AsyncNetworkBackend) -> None:
        self._inner = inner

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,  # noqa: ASYNC109 -- matches httpcore.AsyncNetworkBackend
        local_address: str | None = None,
        socket_options: Iterable[httpcore.SOCKET_OPTION] | None = None,
    ) -> httpcore.AsyncNetworkStream:
        try:
            resolved_ips = await asyncio.to_thread(
                resolve_and_validate_host,
                host,
                port,
                allow_private=False,
            )
        except ValueError as exc:
            raise ManifestValidationError(
                message=str(exc),
                context={"errors": ({"path": "grader_config.base_url", "message": str(exc)},)},
            ) from exc
        except OSError as exc:
            raise httpcore.ConnectError(f"failed to resolve judge host {host!r}: {exc}") from exc

        last_error: Exception | None = None
        for pinned_ip in resolved_ips:
            try:
                return await self._inner.connect_tcp(
                    pinned_ip,
                    port,
                    timeout=timeout,
                    local_address=local_address,
                    socket_options=socket_options,
                )
            except Exception as exc:
                last_error = exc
        if last_error is not None:
            raise last_error
        raise httpcore.ConnectError(f"failed to connect to judge host {host!r}")

    async def connect_unix_socket(
        self,
        path: str,
        timeout: float | None = None,  # noqa: ASYNC109 -- matches httpcore.AsyncNetworkBackend
        socket_options: Iterable[httpcore.SOCKET_OPTION] | None = None,
    ) -> httpcore.AsyncNetworkStream:  # pragma: no cover
        raise ManifestValidationError(
            message="unix domain sockets are not permitted for llm-judge@1 endpoints",
            context={
                "errors": (
                    {
                        "path": "grader_config.base_url",
                        "message": "unix domain sockets are not permitted",
                    },
                )
            },
        )

    async def sleep(self, seconds: float) -> None:  # pragma: no cover
        await self._inner.sleep(seconds)


def _install_ssrf_guard(client: httpx.AsyncClient) -> None:
    """Wrap an owned ``httpx.AsyncHTTPTransport`` pool with DNS-pinned SSRF checks."""
    transport = getattr(client, "_transport", None)
    if not isinstance(transport, httpx.AsyncHTTPTransport):
        return
    pool = getattr(transport, "_pool", None)
    if not isinstance(pool, httpcore.AsyncConnectionPool):
        return
    inner_backend = getattr(pool, "_network_backend", None)
    if isinstance(inner_backend, httpcore.AsyncNetworkBackend) and not isinstance(
        inner_backend, _SsrfGuardedNetworkBackend
    ):
        pool._network_backend = _SsrfGuardedNetworkBackend(inner_backend)


class HttpLlmJudgeClient:
    """OpenAI-compatible HTTP implementation of :class:`JudgeClient`."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        rubric: Rubric,
        client: httpx.AsyncClient | None = None,
        headers: HeaderProvider | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        seed: int | None = None,
        timeout_seconds: float = _DEFAULT_TIMEOUT_SECONDS,
        max_retries: int = _DEFAULT_MAX_RETRIES,
        base_delay_seconds: float = _DEFAULT_BASE_DELAY_SECONDS,
        max_delay_seconds: float = _DEFAULT_MAX_DELAY_SECONDS,
        sleep: SleepFn = _default_sleep,
        allow_private_urls: bool = False,
    ) -> None:
        validated_base_url = validate_judge_base_url(
            base_url,
            allow_private=allow_private_urls,
            resolve_dns=False,
        )
        self._endpoint = _canonical_chat_completions_url(validated_base_url)
        self._model = model
        self._rubric = rubric
        self._allow_private_urls = allow_private_urls
        if client is not None:
            self._client = client
        else:
            self._client = httpx.AsyncClient(
                timeout=timeout_seconds,
                follow_redirects=False,
            )
            if not allow_private_urls:
                _install_ssrf_guard(self._client)
        self._headers = headers
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._seed = seed
        self._timeout_seconds = timeout_seconds
        self._max_retries = max_retries
        self._base_delay_seconds = base_delay_seconds
        self._max_delay_seconds = max_delay_seconds
        self._sleep = sleep
        self.fingerprint: str = _compute_fingerprint(
            endpoint=self._endpoint,
            model=self._model,
            rubric=self._rubric,
            temperature=self._temperature,
            max_tokens=self._max_tokens,
            seed=self._seed,
        )

    @property
    def endpoint(self) -> str:
        """Canonical ``/chat/completions`` URL invoked by this client."""
        return self._endpoint

    async def judge(self, request: JudgeRequest) -> JudgeResponse:
        """Send one evaluation request to the configured LLM endpoint."""
        reversed_order = bool(request.metadata.get("reversed"))
        payload = self._build_request_payload(request, reversed_order=reversed_order)
        raw_headers = dict(self._headers()) if self._headers is not None else {}

        for retry_index in range(self._max_retries + 1):
            try:
                response = await self._client.post(
                    self._endpoint,
                    json=payload,
                    headers=raw_headers,
                    timeout=self._timeout_seconds,
                    follow_redirects=False,
                )
            except (httpx.TimeoutException, TimeoutError) as exc:
                return JudgeResponse(
                    fingerprint=self.fingerprint,
                    verdict="timeout",
                    score=None,
                    parse_ok=True,
                    abstained=False,
                    status=JudgeResponseStatus.TIMEOUT,
                    rationale=f"judge HTTP request timed out: {type(exc).__name__}",
                )
            except httpx.TransportError as exc:
                if retry_index < self._max_retries:
                    await self._backoff(retry_index, retry_after=None)
                    continue
                return JudgeResponse(
                    fingerprint=self.fingerprint,
                    verdict="error",
                    score=None,
                    parse_ok=True,
                    abstained=False,
                    status=JudgeResponseStatus.ERROR,
                    rationale=f"judge HTTP transport error: {type(exc).__name__}",
                )

            if _is_retryable_status(response.status_code):
                if retry_index < self._max_retries:
                    await self._backoff(retry_index, retry_after=self._retry_after(response))
                    continue
                status = (
                    JudgeResponseStatus.RATE_LIMITED
                    if response.status_code == 429
                    else JudgeResponseStatus.ERROR
                )
                return JudgeResponse(
                    fingerprint=self.fingerprint,
                    verdict=status.value,
                    score=None,
                    parse_ok=True,
                    abstained=False,
                    status=status,
                    rationale=f"judge HTTP status {response.status_code} after retries",
                )

            if 300 <= response.status_code < 400:
                return JudgeResponse(
                    fingerprint=self.fingerprint,
                    verdict="error",
                    score=None,
                    parse_ok=True,
                    abstained=False,
                    status=JudgeResponseStatus.ERROR,
                    rationale=f"judge HTTP redirect ({response.status_code}) blocked",
                )

            if response.status_code >= 400:
                return JudgeResponse(
                    fingerprint=self.fingerprint,
                    verdict="error",
                    score=None,
                    parse_ok=True,
                    abstained=False,
                    status=JudgeResponseStatus.ERROR,
                    rationale=f"judge HTTP status {response.status_code}",
                )

            return self._parse_completion_response(response)

        # Unreachable because every loop iteration returns on the final attempt;
        # kept for mypy --strict exhaustiveness.
        return JudgeResponse(
            fingerprint=self.fingerprint,
            verdict="error",
            score=None,
            parse_ok=True,
            abstained=False,
            status=JudgeResponseStatus.ERROR,
            rationale="judge request exhausted retries without a response",
        )

    def _build_request_payload(
        self, request: JudgeRequest, *, reversed_order: bool
    ) -> dict[str, object]:
        criteria = (
            tuple(reversed(self._rubric.criteria)) if reversed_order else self._rubric.criteria
        )
        verdict_options = (
            "'fail', 'pass', or 'abstain'" if reversed_order else "'pass', 'fail', or 'abstain'"
        )
        criteria_lines: list[str] = []
        for criterion in criteria:
            scale_desc = (
                f"bounded [{criterion.scale_min}, {criterion.scale_max}]"
                if criterion.scale == "bounded"
                else "binary"
            )
            criteria_lines.append(
                f"- {criterion.criterion_id} (scale={scale_desc}, weight={criterion.weight}, "
                f"hard_gate={criterion.hard_gate}, "
                f"requires_evidence={criterion.requires_evidence}): "
                f"{criterion.description}"
            )
        system_prompt = (
            f"You are an impartial evaluation judge applying rubric {self._rubric.rubric_id!r}.\n"
            "Evaluate the candidate output against every rubric criterion:\n"
            + "\n".join(criteria_lines)
            + "\n\n"
            "Respond with a single JSON object containing:\n"
            f'- "verdict": one of {verdict_options}\n'
            '- "score": a number between 0.0 and 1.0 (or null when abstaining)\n'
            '- "abstained": boolean (true if you cannot render a verdict)\n'
            '- "rationale": concise evidence-backed explanation for your verdict'
        )

        sections: list[tuple[str, str]] = [("Task Prompt", request.prompt)]
        if request.reference is not None:
            if reversed_order:
                sections.append(("Reference Answer", request.reference))
                sections.append(("Candidate Output", request.candidate_output))
            else:
                sections.append(("Candidate Output", request.candidate_output))
                sections.append(("Reference Answer", request.reference))
        elif reversed_order:
            sections = [
                ("Candidate Output", request.candidate_output),
                ("Task Prompt", request.prompt),
            ]
        else:
            sections.append(("Candidate Output", request.candidate_output))

        user_prompt = "\n\n".join(f"### {heading}\n{body}" for heading, body in sections)

        payload: dict[str, object] = {
            "model": self._model,
            "temperature": self._temperature,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if self._max_tokens is not None:
            payload["max_tokens"] = self._max_tokens
        if self._seed is not None:
            payload["seed"] = self._seed
        return payload

    def _parse_completion_response(self, response: httpx.Response) -> JudgeResponse:
        try:
            body = response.json()
        except ValueError:
            return self._unparseable()
        if not isinstance(body, dict):
            return self._unparseable()
        choices = body.get("choices")
        if not isinstance(choices, list) or not choices:
            return self._unparseable()
        choice = choices[0]
        if not isinstance(choice, dict):
            return self._unparseable()
        message = choice.get("message")
        if not isinstance(message, dict):
            return self._unparseable()

        refusal = message.get("refusal")
        if isinstance(refusal, str) and refusal.strip():
            return JudgeResponse(
                fingerprint=self.fingerprint,
                verdict="refused",
                score=None,
                parse_ok=True,
                abstained=True,
                status=JudgeResponseStatus.REFUSED,
                rationale=refusal.strip(),
            )
        if choice.get("finish_reason") == "content_filter":
            return JudgeResponse(
                fingerprint=self.fingerprint,
                verdict="refused",
                score=None,
                parse_ok=True,
                abstained=True,
                status=JudgeResponseStatus.REFUSED,
                rationale="judge output was blocked by content_filter",
            )

        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            return self._unparseable()

        try:
            parsed = json.loads(_strip_markdown_fences(content))
        except ValueError:
            return self._unparseable()
        if not isinstance(parsed, dict):
            return self._unparseable()

        raw_rationale = parsed.get("rationale")
        rationale = (
            raw_rationale.strip()
            if isinstance(raw_rationale, str) and raw_rationale.strip()
            else None
        )

        raw_verdict = parsed.get("verdict")
        abstained = parsed.get("abstained") is True or (
            isinstance(raw_verdict, str) and raw_verdict.strip().lower() == "abstain"
        )
        if abstained:
            return JudgeResponse(
                fingerprint=self.fingerprint,
                verdict="abstain",
                score=None,
                parse_ok=True,
                abstained=True,
                status=JudgeResponseStatus.OK,
                rationale=rationale,
            )

        if not isinstance(raw_verdict, str) or not raw_verdict.strip():
            return self._unparseable()
        verdict = raw_verdict.strip().lower()

        raw_score = parsed.get("score")
        if isinstance(raw_score, bool) or not isinstance(raw_score, int | float):
            return self._unparseable()
        score = float(raw_score)
        if not math.isfinite(score) or not (0.0 <= score <= 1.0):
            return self._unparseable()

        return JudgeResponse(
            fingerprint=self.fingerprint,
            verdict=verdict,
            score=score,
            parse_ok=True,
            abstained=False,
            status=JudgeResponseStatus.OK,
            rationale=rationale,
        )

    def _unparseable(self) -> JudgeResponse:
        return JudgeResponse(
            fingerprint=self.fingerprint,
            verdict="unparseable",
            score=None,
            parse_ok=False,
            abstained=False,
            status=JudgeResponseStatus.OK,
            rationale=None,
        )

    @staticmethod
    def _retry_after(response: httpx.Response) -> float | None:
        header_value = response.headers.get("Retry-After")
        if header_value is None:
            return None
        try:
            return max(0.0, float(header_value))
        except ValueError:
            return None

    async def _backoff(self, retry_index: int, *, retry_after: float | None) -> None:
        if retry_after is not None:
            await self._sleep(retry_after)
            return
        exponential = self._base_delay_seconds * (2**retry_index)
        capped = min(exponential, self._max_delay_seconds)
        jittered = capped * (0.5 + random.random() / 2)  # noqa: S311 -- backoff jitter, not security-sensitive
        await self._sleep(jittered)
