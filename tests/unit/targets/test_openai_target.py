"""Unit tests for OpenAiTarget using httpx.MockTransport."""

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
from agentic_evalkit.targets import OpenAiTarget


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
async def test_openai_target_satisfies_protocol_and_posts_chat_completions() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-123",
                "model": "gpt-4o-mini-2024-07-18",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "4"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15},
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    target = OpenAiTarget(
        client=client,
        model="gpt-4o-mini",
        system_prompt="Answer concisely.",
        temperature=0.0,
        max_tokens=32,
        top_p=0.9,
        seed=42,
    )
    assert isinstance(target, ExecutionTarget)

    result = await target.execute(_sample(), attempt=1, timeout_seconds=5.0)
    await client.aclose()

    assert result.status is ExecutionStatus.COMPLETED
    assert result.output == {"answer": "4"}
    assert result.input_tokens == 12
    assert result.output_tokens == 3
    assert result.latency_ms is not None and result.latency_ms >= 0.0
    assert result.model_name == "gpt-4o-mini-2024-07-18"
    assert result.environment_metadata["finish_reason"] == "stop"

    assert len(seen) == 1
    assert str(seen[0].url) == "https://api.openai.com/v1/chat/completions"
    body = json.loads(seen[0].content)
    assert body == {
        "model": "gpt-4o-mini",
        "messages": [
            {"role": "system", "content": "Answer concisely."},
            {"role": "user", "content": "What is 2+2?"},
        ],
        "temperature": 0.0,
        "max_tokens": 32,
        "top_p": 0.9,
        "seed": 42,
    }

    grader = ExactMatchGrader(name="normalized-exact@1", extractor=extract_answer)
    grade = await grader.grade(_sample(), result)
    assert grade.status is GradeStatus.PASS


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("base_url", "expected_url"),
    [
        ("https://api.openai.com", "https://api.openai.com/v1/chat/completions"),
        ("https://api.openai.com/v1", "https://api.openai.com/v1/chat/completions"),
        ("http://localhost:11434/v1/", "http://localhost:11434/v1/chat/completions"),
        (
            "https://proxy.example.test/v1/chat/completions",
            "https://proxy.example.test/v1/chat/completions",
        ),
    ],
)
async def test_openai_url_normalization(base_url: str, expected_url: str) -> None:
    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "ok"}}]},
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    target = OpenAiTarget(
        client=client,
        model="llama3",
        base_url=base_url,
        allow_private_targets=base_url.startswith("http://localhost"),
    )
    result = await target.execute(_sample(), attempt=1, timeout_seconds=5.0)
    await client.aclose()

    assert result.status is ExecutionStatus.COMPLETED
    assert seen_urls == [expected_url]
    assert result.model_name == "llama3"


@pytest.mark.asyncio
async def test_openai_prompt_template_field_and_custom_output_key() -> None:
    prompts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        prompts.append(body["messages"][-1]["content"])
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": [
                                {"type": "text", "text": "part1 "},
                                {"type": "text", "text": "part2"},
                            ]
                        }
                    }
                ]
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    sample = _sample(input_data={"topic": "math", "question": "2+2"})
    templated = OpenAiTarget(
        client=client,
        model="gpt-4o-mini",
        prompt_template="[{{ topic }}] {{ input.question }}",
        output_key="prediction",
    )
    res_template = await templated.execute(sample, attempt=1, timeout_seconds=5.0)
    assert res_template.status is ExecutionStatus.COMPLETED
    assert res_template.output == {"prediction": "part1 part2"}

    field_target = OpenAiTarget(client=client, model="gpt-4o-mini", prompt_field="topic")
    res_field = await field_target.execute(sample, attempt=1, timeout_seconds=5.0)
    assert res_field.status is ExecutionStatus.COMPLETED

    sole_target = OpenAiTarget(client=client, model="gpt-4o-mini")
    res_sole = await sole_target.execute(
        _sample(input_data={"custom": "solo value"}), attempt=1, timeout_seconds=5.0
    )
    assert res_sole.status is ExecutionStatus.COMPLETED

    json_target = OpenAiTarget(client=client, model="gpt-4o-mini")
    res_json = await json_target.execute(
        _sample(input_data={"a": 1, "b": 2}), attempt=1, timeout_seconds=5.0
    )
    assert res_json.status is ExecutionStatus.COMPLETED
    await client.aclose()

    assert prompts == ["[math] 2+2", "math", "solo value", '{"a": 1, "b": 2}']


@pytest.mark.asyncio
async def test_openai_prompt_errors_map_to_error_status() -> None:
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={}))
    )
    with pytest.raises(ValueError, match="prompt_field or prompt_template"):
        OpenAiTarget(
            client=client, model="gpt-4o-mini", prompt_field="q", prompt_template="{{ q }}"
        )

    missing_field = OpenAiTarget(client=client, model="gpt-4o-mini", prompt_field="missing")
    res_missing = await missing_field.execute(_sample(), attempt=1, timeout_seconds=5.0)
    assert res_missing.status is ExecutionStatus.ERROR
    assert res_missing.error is not None and res_missing.error["type"] == "TypeError"

    bad_template = OpenAiTarget(client=client, model="gpt-4o-mini", prompt_template="{{ nope }}")
    res_tpl = await bad_template.execute(_sample(), attempt=1, timeout_seconds=5.0)
    assert res_tpl.status is ExecutionStatus.ERROR
    assert res_tpl.error is not None and res_tpl.error["type"] == "UndefinedError"
    await client.aclose()


@pytest.mark.asyncio
async def test_openai_retries_429_with_retry_after_and_5xx() -> None:
    delays: list[float] = []

    async def record_sleep(seconds: float) -> None:
        delays.append(seconds)

    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, headers={"Retry-After": "1.5"})
        if calls == 2:
            return httpx.Response(503, headers={"Retry-After": "not-a-number"})
        return httpx.Response(200, json={"choices": [{"message": {"content": "4"}}]})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    target = OpenAiTarget(
        client=client,
        model="gpt-4o-mini",
        max_retries=3,
        base_delay_seconds=0.1,
        max_delay_seconds=1.0,
        sleep=record_sleep,
    )
    result = await target.execute(_sample(), attempt=1, timeout_seconds=5.0)
    await client.aclose()

    assert result.status is ExecutionStatus.COMPLETED
    assert calls == 3
    assert delays[0] == 1.0
    assert 0.0 < delays[1] <= 1.0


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
async def test_openai_bounds_and_validates_retry_after(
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
        return httpx.Response(200, json={"choices": [{"message": {"content": "4"}}]})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    target = OpenAiTarget(
        client=client,
        model="gpt-4o-mini",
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
async def test_openai_exhausts_retries_and_never_retries_4xx() -> None:
    calls_429 = 0

    def handler_429(request: httpx.Request) -> httpx.Response:
        nonlocal calls_429
        calls_429 += 1
        return httpx.Response(429, headers={"Retry-After": "0"})

    client_429 = httpx.AsyncClient(transport=httpx.MockTransport(handler_429))
    target_429 = OpenAiTarget(
        client=client_429, model="gpt-4o-mini", max_retries=2, sleep=_no_op_sleep
    )
    res_429 = await target_429.execute(_sample(), attempt=1, timeout_seconds=5.0)
    await client_429.aclose()
    assert res_429.status is ExecutionStatus.ERROR
    assert calls_429 == 3

    calls_400 = 0

    def handler_400(request: httpx.Request) -> httpx.Response:
        nonlocal calls_400
        calls_400 += 1
        return httpx.Response(400, json={"error": {"message": "bad request"}})

    client_400 = httpx.AsyncClient(transport=httpx.MockTransport(handler_400))
    target_400 = OpenAiTarget(
        client=client_400, model="gpt-4o-mini", max_retries=3, sleep=_no_op_sleep
    )
    res_400 = await target_400.execute(_sample(), attempt=1, timeout_seconds=5.0)
    await client_400.aclose()
    assert res_400.status is ExecutionStatus.ERROR
    assert res_400.environment_metadata["response_status"] == 400
    assert calls_400 == 1


@pytest.mark.asyncio
async def test_openai_transport_error_and_timeout() -> None:
    def fail_connect(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    client_err = httpx.AsyncClient(transport=httpx.MockTransport(fail_connect))
    target_err = OpenAiTarget(
        client=client_err, model="gpt-4o-mini", max_retries=1, sleep=_no_op_sleep
    )
    res_err = await target_err.execute(_sample(), attempt=1, timeout_seconds=5.0)
    await client_err.aclose()
    assert res_err.status is ExecutionStatus.ERROR
    assert res_err.error is not None and res_err.error["type"] == "ConnectError"

    async def slow_handler(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(5)
        return httpx.Response(200, json={})

    client_slow = httpx.AsyncClient(transport=httpx.MockTransport(slow_handler))
    target_slow = OpenAiTarget(client=client_slow, model="gpt-4o-mini")
    res_timeout = await target_slow.execute(_sample(), attempt=1, timeout_seconds=0.05)
    await client_slow.aclose()
    assert res_timeout.status is ExecutionStatus.TIMEOUT
    assert res_timeout.error is not None and res_timeout.error["code"] == "target_timeout"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, content=b"not-json"),
        httpx.Response(200, json=["not", "a", "dict"]),
        httpx.Response(200, json={"choices": []}),
        httpx.Response(200, json={"choices": ["bad"]}),
        httpx.Response(200, json={"choices": [{"message": "bad"}]}),
        httpx.Response(200, json={"choices": [{"message": {"content": None}}]}),
        httpx.Response(200, json={"choices": [{"message": {"content": [{"type": "image"}]}}]}),
    ],
)
async def test_openai_malformed_responses_map_to_error(response: httpx.Response) -> None:
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda _r: response))
    target = OpenAiTarget(client=client, model="gpt-4o-mini")
    result = await target.execute(_sample(), attempt=1, timeout_seconds=5.0)
    await client.aclose()
    assert result.status is ExecutionStatus.ERROR
    assert result.error is not None


@pytest.mark.asyncio
async def test_openai_redacts_authorization_and_x_api_key_headers() -> None:
    secret_bearer = "sk-openai-secret-value-123456"
    secret_key = "sk-ant-secret-value-654321"

    def handler_ok(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": "4"}}]})

    def handler_err(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": "unauthorized"})

    for handler in (handler_ok, handler_err):
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        target = OpenAiTarget(
            client=client,
            model="gpt-4o-mini",
            headers=lambda: {
                "Authorization": f"Bearer {secret_bearer}",
                "X-API-Key": secret_key,
                "X-Trace": "trace-1",
            },
        )
        result = await target.execute(_sample(), attempt=1, timeout_seconds=5.0)
        await client.aclose()

        dumped = result.model_dump_json()
        assert secret_bearer not in dumped
        assert secret_key not in dumped
        recorded = result.environment_metadata["request_headers"]
        assert isinstance(recorded, dict)
        assert recorded["Authorization"] == "***redacted***"
        assert recorded["X-API-Key"] == "***redacted***"
        assert recorded["X-Trace"] == "trace-1"


@pytest.mark.asyncio
async def test_openai_target_never_records_a_key_that_httpx_refuses_to_send() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        value = request.headers["authorization"]
        raise httpx.LocalProtocolError(f"Illegal header value {value!r}")

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    target = OpenAiTarget(
        client=client,
        model="gpt-4o-mini",
        headers=lambda: {"Authorization": "Bearer my-private-value "},
        sleep=_no_op_sleep,
    )
    result = await target.execute(_sample(), attempt=1, timeout_seconds=5.0)
    await client.aclose()

    assert result.status is ExecutionStatus.ERROR
    assert "my-private-value" not in result.model_dump_json()
    assert "check the credential" in result.model_dump_json()
