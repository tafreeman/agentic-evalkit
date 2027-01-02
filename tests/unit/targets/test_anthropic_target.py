"""Unit tests for AnthropicTarget using httpx.MockTransport."""

from __future__ import annotations

import asyncio
import json
import math

import httpx
import pytest

from agentic_evalkit.cli._scoring import extract_answer
from agentic_evalkit.graders.exact import ExactMatchGrader
from agentic_evalkit.models import EvalSample, ExecutionStatus, GradeStatus
from agentic_evalkit.ports.targets import ExecutionTarget
from agentic_evalkit.targets import AnthropicTarget


def _sample(
    sample_id: str = "s1",
    input_data: dict[str, object] | None = None,
    reference: str | None = "4",
) -> EvalSample:
    return EvalSample(
        sample_id=sample_id,
        input=input_data if input_data is not None else {"question": "What is 2+2?"},
        reference=reference,
        source_digest="sha256:s1",
        adapter="gsm8k@1",
    )


async def _no_op_sleep(_seconds: float) -> None:
    return None


@pytest.mark.asyncio
async def test_anthropic_target_satisfies_protocol_and_posts_messages() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            json={
                "id": "msg_123",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-5-20250929",
                "content": [
                    {"type": "thinking", "thinking": "2+2 is 4"},
                    {"type": "text", "text": "4"},
                ],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 18, "output_tokens": 5},
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    target = AnthropicTarget(
        client=client,
        model="claude-sonnet-4-5",
        system_prompt="Reply with only the final number.",
        temperature=0.0,
        max_tokens=256,
        top_p=0.95,
    )
    assert isinstance(target, ExecutionTarget)

    result = await target.execute(_sample(), attempt=1, timeout_seconds=5.0)
    await client.aclose()

    assert result.status is ExecutionStatus.COMPLETED
    assert result.output == {"answer": "4"}
    assert result.input_tokens == 18
    assert result.output_tokens == 5
    assert result.latency_ms is not None and result.latency_ms >= 0.0
    assert result.model_name == "claude-sonnet-4-5-20250929"
    assert result.environment_metadata["stop_reason"] == "end_turn"

    assert len(seen) == 1
    assert str(seen[0].url) == "https://api.anthropic.com/v1/messages"
    assert seen[0].headers["anthropic-version"] == "2023-06-01"
    body = json.loads(seen[0].content)
    assert body == {
        "model": "claude-sonnet-4-5",
        "max_tokens": 256,
        "system": "Reply with only the final number.",
        "messages": [{"role": "user", "content": "What is 2+2?"}],
        "temperature": 0.0,
        "top_p": 0.95,
    }

    grader = ExactMatchGrader(name="normalized-exact@1", extractor=extract_answer)
    grade = await grader.grade(_sample(), result)
    assert grade.status is GradeStatus.PASS


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("base_url", "expected_url"),
    [
        ("https://api.anthropic.com", "https://api.anthropic.com/v1/messages"),
        ("https://api.anthropic.com/v1", "https://api.anthropic.com/v1/messages"),
        ("https://proxy.example.test/v1/messages", "https://proxy.example.test/v1/messages"),
    ],
)
async def test_anthropic_url_normalization_and_header_version_override(
    base_url: str, expected_url: str
) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": "hello "}, {"type": "text", "text": "world"}]
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    target = AnthropicTarget(
        client=client,
        model="claude-sonnet-4-5",
        base_url=base_url,
        headers=lambda: {"Anthropic-Version": "2024-01-01"},
        output_key="text",
    )
    result = await target.execute(_sample(), attempt=1, timeout_seconds=5.0)
    await client.aclose()

    assert result.status is ExecutionStatus.COMPLETED
    assert result.output == {"text": "hello world"}
    assert result.model_name == "claude-sonnet-4-5"
    assert str(seen[0].url) == expected_url
    assert seen[0].headers["anthropic-version"] == "2024-01-01"


@pytest.mark.asyncio
async def test_anthropic_prompt_errors_map_to_error_status() -> None:
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={}))
    )
    with pytest.raises(ValueError, match="prompt_field or prompt_template"):
        AnthropicTarget(
            client=client, model="claude-sonnet-4-5", prompt_field="q", prompt_template="{{ q }}"
        )

    missing_field = AnthropicTarget(
        client=client, model="claude-sonnet-4-5", prompt_field="missing"
    )
    res_missing = await missing_field.execute(_sample(), attempt=1, timeout_seconds=5.0)
    assert res_missing.status is ExecutionStatus.ERROR

    bad_template = AnthropicTarget(
        client=client, model="claude-sonnet-4-5", prompt_template="{{ missing }}"
    )
    res_tpl = await bad_template.execute(_sample(), attempt=1, timeout_seconds=5.0)
    assert res_tpl.status is ExecutionStatus.ERROR
    await client.aclose()


@pytest.mark.asyncio
async def test_anthropic_retries_429_and_529_and_never_retries_4xx() -> None:
    delays: list[float] = []

    async def record_sleep(seconds: float) -> None:
        delays.append(seconds)

    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, headers={"Retry-After": "2"})
        if calls == 2:
            return httpx.Response(529)
        return httpx.Response(200, json={"content": [{"type": "text", "text": "4"}]})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    target = AnthropicTarget(
        client=client,
        model="claude-sonnet-4-5",
        max_retries=3,
        sleep=record_sleep,
    )
    result = await target.execute(_sample(), attempt=1, timeout_seconds=5.0)
    await client.aclose()

    assert result.status is ExecutionStatus.COMPLETED
    assert calls == 3
    assert delays[0] == 2.0

    calls_400 = 0

    def handler_400(request: httpx.Request) -> httpx.Response:
        nonlocal calls_400
        calls_400 += 1
        return httpx.Response(400, json={"error": {"type": "invalid_request_error"}})

    client_400 = httpx.AsyncClient(transport=httpx.MockTransport(handler_400))
    target_400 = AnthropicTarget(
        client=client_400, model="claude-sonnet-4-5", max_retries=3, sleep=_no_op_sleep
    )
    res_400 = await target_400.execute(_sample(), attempt=1, timeout_seconds=5.0)
    await client_400.aclose()
    assert res_400.status is ExecutionStatus.ERROR
    assert calls_400 == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("header_value", "expected_exact"),
    [
        ("inf", None),
        ("nan", None),
        ("-5", 0.0),
        ("999999", 5.0),
    ],
)
async def test_anthropic_bounds_and_validates_retry_after(
    header_value: str, expected_exact: float | None
) -> None:
    delays: list[float] = []

    async def record_sleep(seconds: float) -> None:
        delays.append(seconds)

    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, headers={"Retry-After": header_value})
        return httpx.Response(200, json={"content": [{"type": "text", "text": "4"}]})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    target = AnthropicTarget(
        client=client,
        model="claude-sonnet-4-5",
        max_retries=1,
        base_delay_seconds=0.1,
        max_delay_seconds=5.0,
        sleep=record_sleep,
    )
    result = await target.execute(_sample(), attempt=1, timeout_seconds=None)
    await client.aclose()

    assert result.status is ExecutionStatus.COMPLETED
    assert calls == 2
    assert len(delays) == 1
    assert math.isfinite(delays[0])
    assert 0.0 <= delays[0] <= 5.0
    if expected_exact is not None:
        assert delays[0] == expected_exact
    else:
        assert 0.05 <= delays[0] <= 0.1


@pytest.mark.asyncio
async def test_anthropic_timeout_and_malformed_responses() -> None:
    async def slow_handler(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(5)
        return httpx.Response(200, json={})

    client_slow = httpx.AsyncClient(transport=httpx.MockTransport(slow_handler))
    target_slow = AnthropicTarget(client=client_slow, model="claude-sonnet-4-5")
    res_timeout = await target_slow.execute(_sample(), attempt=1, timeout_seconds=0.05)
    await client_slow.aclose()
    assert res_timeout.status is ExecutionStatus.TIMEOUT

    for response in (
        httpx.Response(200, content=b"not-json"),
        httpx.Response(200, json=["not", "a", "dict"]),
        httpx.Response(200, json={"content": "not-a-list"}),
        httpx.Response(200, json={"content": [{"type": "tool_use"}]}),
    ):
        client = httpx.AsyncClient(transport=httpx.MockTransport(lambda _r, r=response: r))
        target = AnthropicTarget(client=client, model="claude-sonnet-4-5")
        res = await target.execute(_sample(), attempt=1, timeout_seconds=5.0)
        await client.aclose()
        assert res.status is ExecutionStatus.ERROR
        assert res.error is not None


@pytest.mark.asyncio
async def test_anthropic_redacts_x_api_key_and_authorization_headers() -> None:
    secret_key = "sk-ant-api03-super-secret-value"
    secret_bearer = "bearer-secret-value-999999"

    def handler_ok(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"content": [{"type": "text", "text": "4"}]})

    def handler_err(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": "invalid api key"})

    for handler in (handler_ok, handler_err):
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        target = AnthropicTarget(
            client=client,
            model="claude-sonnet-4-5",
            headers=lambda: {
                "x-api-key": secret_key,
                "Authorization": f"Bearer {secret_bearer}",
                "X-Request-Id": "req-42",
            },
        )
        result = await target.execute(_sample(), attempt=1, timeout_seconds=5.0)
        await client.aclose()

        dumped = result.model_dump_json()
        assert secret_key not in dumped
        assert secret_bearer not in dumped
        recorded = result.environment_metadata["request_headers"]
        assert isinstance(recorded, dict)
        assert recorded["x-api-key"] == "***redacted***"
        assert recorded["Authorization"] == "***redacted***"
        assert recorded["X-Request-Id"] == "req-42"
