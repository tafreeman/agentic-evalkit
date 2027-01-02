"""Unit tests for HttpLlmJudgeClient and its integration with JudgeGrader."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from agentic_evalkit.graders.calibration import CalibrationArtifact
from agentic_evalkit.graders.http_judge import HttpLlmJudgeClient
from agentic_evalkit.graders.judge import (
    JudgeClient,
    JudgeGrader,
    JudgeRequest,
    JudgeResponseStatus,
)
from agentic_evalkit.graders.rubric import Rubric, RubricCriterion
from agentic_evalkit.models import (
    EvalSample,
    ExecutionStatus,
    GradeStatus,
    NormalizedExecutionResult,
)


def _sample_rubric() -> Rubric:
    return Rubric(
        rubric_id="accuracy-v1",
        criteria=(
            RubricCriterion(
                criterion_id="factual_match",
                description="Candidate answer matches the reference value.",
                scale="binary",
                weight=1.0,
                hard_gate=True,
            ),
            RubricCriterion(
                criterion_id="clarity",
                description="Candidate answer states the final answer clearly.",
                scale="bounded",
                scale_min=0.0,
                scale_max=1.0,
                weight=0.5,
                hard_gate=False,
            ),
        ),
    )


def _sample_request(*, reference: str | None = "4", reversed_order: bool = False) -> JudgeRequest:
    metadata = {"reversed": True} if reversed_order else {}
    return JudgeRequest(
        sample_id="s-1",
        prompt="What is 2 + 2?",
        candidate_output="answer=4",
        reference=reference,
        metadata=metadata,
    )


def _eval_sample_and_execution(
    output_answer: str = "4",
) -> tuple[EvalSample, NormalizedExecutionResult]:
    now = datetime.now(UTC)
    sample = EvalSample(
        sample_id="s-1",
        input={"question": "What is 2 + 2?"},
        reference="4",
        source_digest="sha256:sample",
        adapter="gsm8k@1",
    )
    execution = NormalizedExecutionResult(
        sample_id="s-1",
        attempt=1,
        output={"answer": output_answer},
        status=ExecutionStatus.COMPLETED,
        started_at=now,
        finished_at=now,
    )
    return sample, execution


def _gating_calibration(fingerprint: str) -> CalibrationArtifact:
    now = datetime.now(UTC)
    return CalibrationArtifact(
        calibration_id="cal-valid",
        judge_fingerprint=fingerprint,
        calibrated_at=now - timedelta(days=1),
        expires_at=now + timedelta(days=30),
        true_positive=80,
        true_negative=80,
        false_positive=0,
        false_negative=0,
        threshold=0.85,
        total_labeled=160,
        abstained_count=0,
        error_count=0,
    )


def _chat_completion_json(
    content: str | None,
    *,
    refusal: str | None = None,
    finish_reason: str = "stop",
) -> dict[str, object]:
    message: dict[str, object] = {"role": "assistant", "content": content}
    if refusal is not None:
        message["refusal"] = refusal
    return {
        "id": "chatcmpl-test",
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
    }


def test_http_llm_judge_client_implements_protocol_and_canonical_fingerprint() -> None:
    rubric = _sample_rubric()
    client_a = HttpLlmJudgeClient(
        base_url="https://api.example.com/v1",
        model="gpt-4o-mini",
        rubric=rubric,
        headers=lambda: {"Authorization": "Bearer first-token"},
    )
    client_b = HttpLlmJudgeClient(
        base_url="HTTPS://API.EXAMPLE.COM/v1/",
        model="gpt-4o-mini",
        rubric=rubric,
        headers=lambda: {"Authorization": "Bearer second-token"},
        timeout_seconds=60.0,
    )
    client_c = HttpLlmJudgeClient(
        base_url="https://api.example.com/v1/chat/completions",
        model="gpt-4o-mini",
        rubric=rubric,
    )
    client_different_model = HttpLlmJudgeClient(
        base_url="https://api.example.com/v1",
        model="gpt-4o",
        rubric=rubric,
    )
    client_different_temp = HttpLlmJudgeClient(
        base_url="https://api.example.com/v1",
        model="gpt-4o-mini",
        rubric=rubric,
        temperature=0.2,
    )

    assert isinstance(client_a, JudgeClient)
    assert client_a.endpoint == "https://api.example.com/v1/chat/completions"
    assert client_a.fingerprint.startswith("sha256:")
    assert len(client_a.fingerprint) == len("sha256:") + 64
    assert client_a.fingerprint == client_b.fingerprint == client_c.fingerprint
    assert client_a.fingerprint != client_different_model.fingerprint
    assert client_a.fingerprint != client_different_temp.fingerprint


async def test_http_judge_success_headers_and_markdown_fences() -> None:
    seen_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(request)
        fenced = '```json\n{"verdict": "PASS", "score": 0.9, "rationale": "Exact match."}\n```'
        return httpx.Response(200, json=_chat_completion_json(fenced))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        judge = HttpLlmJudgeClient(
            base_url="https://api.example.com/v1",
            model="gpt-4o-mini",
            rubric=_sample_rubric(),
            client=http_client,
            headers=lambda: {"Authorization": "Bearer secret-token"},
            max_tokens=128,
            seed=7,
        )
        response = await judge.judge(_sample_request())

    assert response.status is JudgeResponseStatus.OK
    assert response.parse_ok is True
    assert response.abstained is False
    assert response.verdict == "pass"
    assert response.score == 0.9
    assert response.rationale == "Exact match."
    assert response.fingerprint == judge.fingerprint

    assert len(seen_requests) == 1
    assert seen_requests[0].headers["authorization"] == "Bearer secret-token"
    body = json.loads(seen_requests[0].content)
    assert body["model"] == "gpt-4o-mini"
    assert body["max_tokens"] == 128
    assert body["seed"] == 7
    assert body["response_format"] == {"type": "json_object"}


async def test_http_judge_retries_on_429_and_5xx_then_succeeds() -> None:
    attempts = 0
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "1.5"})
        if attempts == 2:
            return httpx.Response(503, headers={"Retry-After": "not-a-number"})
        if attempts == 3:
            return httpx.Response(500)
        return httpx.Response(
            200,
            json=_chat_completion_json('{"verdict": "pass", "score": 1.0, "rationale": "ok"}'),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        judge = HttpLlmJudgeClient(
            base_url="https://api.example.com/v1",
            model="gpt-4o-mini",
            rubric=_sample_rubric(),
            client=http_client,
            max_retries=3,
            sleep=fake_sleep,
        )
        response = await judge.judge(_sample_request())

    assert attempts == 4
    assert sleeps[0] == 1.5
    assert len(sleeps) == 3
    assert response.status is JudgeResponseStatus.OK
    assert response.verdict == "pass"
    assert response.score == 1.0


async def test_http_judge_429_exhausted_maps_to_rate_limited_and_grade_error() -> None:
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        judge = HttpLlmJudgeClient(
            base_url="https://api.example.com/v1",
            model="gpt-4o-mini",
            rubric=_sample_rubric(),
            client=http_client,
            max_retries=2,
            sleep=fake_sleep,
        )
        response = await judge.judge(_sample_request())
        assert response.status is JudgeResponseStatus.RATE_LIMITED
        assert response.parse_ok is True
        assert len(sleeps) == 2

        grader = JudgeGrader(judge, calibration=None, gate=True, name="llm-judge@1:test")
        sample, execution = _eval_sample_and_execution()
        grade = await grader.grade(sample, execution)
        assert grade.status is GradeStatus.ERROR
        assert grade.hard_gate is False
        assert "rate_limited" in str(grade.evidence.get("reason", ""))


async def test_http_judge_5xx_exhausted_and_4xx_non_retryable_map_to_error() -> None:
    calls_5xx = 0

    async def fake_sleep(_seconds: float) -> None:
        return None

    def handler_5xx(request: httpx.Request) -> httpx.Response:
        nonlocal calls_5xx
        calls_5xx += 1
        return httpx.Response(502)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler_5xx)) as http_client:
        judge = HttpLlmJudgeClient(
            base_url="https://api.example.com/v1",
            model="gpt-4o-mini",
            rubric=_sample_rubric(),
            client=http_client,
            max_retries=1,
            sleep=fake_sleep,
        )
        resp_5xx = await judge.judge(_sample_request())
    assert calls_5xx == 2
    assert resp_5xx.status is JudgeResponseStatus.ERROR

    calls_4xx = 0

    def handler_4xx(request: httpx.Request) -> httpx.Response:
        nonlocal calls_4xx
        calls_4xx += 1
        return httpx.Response(400)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler_4xx)) as http_client:
        judge = HttpLlmJudgeClient(
            base_url="https://api.example.com/v1",
            model="gpt-4o-mini",
            rubric=_sample_rubric(),
            client=http_client,
            max_retries=3,
            sleep=fake_sleep,
        )
        resp_4xx = await judge.judge(_sample_request())
    assert calls_4xx == 1
    assert resp_4xx.status is JudgeResponseStatus.ERROR


async def test_http_judge_timeout_and_transport_error_map_to_error() -> None:
    async def fake_sleep(_seconds: float) -> None:
        return None

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out reading response")

    async with httpx.AsyncClient(transport=httpx.MockTransport(timeout_handler)) as http_client:
        judge = HttpLlmJudgeClient(
            base_url="https://api.example.com/v1",
            model="gpt-4o-mini",
            rubric=_sample_rubric(),
            client=http_client,
            sleep=fake_sleep,
        )
        response = await judge.judge(_sample_request())
        assert response.status is JudgeResponseStatus.TIMEOUT
        assert response.parse_ok is True

        grader = JudgeGrader(judge, calibration=None, gate=True, name="llm-judge@1:test")
        sample, execution = _eval_sample_and_execution()
        grade = await grader.grade(sample, execution)
        assert grade.status is GradeStatus.ERROR
        assert grade.hard_gate is False
        assert "timeout" in str(grade.evidence.get("reason", ""))

    connect_calls = 0

    def connect_handler(request: httpx.Request) -> httpx.Response:
        nonlocal connect_calls
        connect_calls += 1
        raise httpx.ConnectError("connection refused")

    async with httpx.AsyncClient(transport=httpx.MockTransport(connect_handler)) as http_client:
        judge = HttpLlmJudgeClient(
            base_url="https://api.example.com/v1",
            model="gpt-4o-mini",
            rubric=_sample_rubric(),
            client=http_client,
            max_retries=1,
            sleep=fake_sleep,
        )
        response = await judge.judge(_sample_request())
    assert connect_calls == 2
    assert response.status is JudgeResponseStatus.ERROR


@pytest.mark.parametrize(
    "payload",
    [
        _chat_completion_json(None, refusal="I cannot evaluate this content."),
        _chat_completion_json("", finish_reason="content_filter"),
    ],
)
async def test_http_judge_refusal_maps_to_abstain_in_judge_grader(
    payload: dict[str, object],
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        judge = HttpLlmJudgeClient(
            base_url="https://api.example.com/v1",
            model="gpt-4o-mini",
            rubric=_sample_rubric(),
            client=http_client,
        )
        response = await judge.judge(_sample_request())
        assert response.status is JudgeResponseStatus.REFUSED
        assert response.abstained is True

        grader = JudgeGrader(judge, calibration=None, gate=True, name="llm-judge@1:test")
        sample, execution = _eval_sample_and_execution()
        grade = await grader.grade(sample, execution)
        assert grade.status is GradeStatus.ABSTAIN
        assert grade.hard_gate is False


async def test_http_judge_explicit_abstain_maps_to_abstain() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=_chat_completion_json(
                '{"verdict": "abstain", "score": null, "abstained": true, '
                '"rationale": "Insufficient context."}'
            ),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        judge = HttpLlmJudgeClient(
            base_url="https://api.example.com/v1",
            model="gpt-4o-mini",
            rubric=_sample_rubric(),
            client=http_client,
        )
        grader = JudgeGrader(judge, calibration=None, gate=True, name="llm-judge@1:test")
        sample, execution = _eval_sample_and_execution()
        grade = await grader.grade(sample, execution)

    assert grade.status is GradeStatus.ABSTAIN
    assert grade.hard_gate is False
    assert grade.evidence.get("judge_rationale") == "Insufficient context."


@pytest.mark.parametrize(
    "response_factory",
    [
        lambda: httpx.Response(200, text="not-json"),
        lambda: httpx.Response(200, json=["not-a-dict"]),
        lambda: httpx.Response(200, json={"choices": []}),
        lambda: httpx.Response(200, json={"choices": ["bad-choice"]}),
        lambda: httpx.Response(200, json={"choices": [{"message": "bad-msg"}]}),
        lambda: httpx.Response(200, json=_chat_completion_json("")),
        lambda: httpx.Response(200, json=_chat_completion_json("not json")),
        lambda: httpx.Response(200, json=_chat_completion_json("[1, 2]")),
        lambda: httpx.Response(200, json=_chat_completion_json('{"score": 0.5}')),
        lambda: httpx.Response(
            200, json=_chat_completion_json('{"verdict": "pass", "score": true}')
        ),
        lambda: httpx.Response(
            200, json=_chat_completion_json('{"verdict": "pass", "score": 1.5}')
        ),
    ],
)
async def test_http_judge_parse_failures_return_parse_ok_false(
    response_factory: object,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert callable(response_factory)
        result = response_factory()
        assert isinstance(result, httpx.Response)
        return result

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        judge = HttpLlmJudgeClient(
            base_url="https://api.example.com/v1",
            model="gpt-4o-mini",
            rubric=_sample_rubric(),
            client=http_client,
        )
        response = await judge.judge(_sample_request())

    assert response.status is JudgeResponseStatus.OK
    assert response.parse_ok is False


async def test_http_judge_rationale_secrets_are_redacted_by_judge_grader() -> None:
    leaked_secret = "sk-proj-" + "1234567890abcdef1234567890abcdef"

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.dumps(
            {
                "verdict": "pass",
                "score": 0.95,
                "rationale": f"Candidate echoed {leaked_secret} while answering 4.",
            }
        )
        return httpx.Response(200, json=_chat_completion_json(body))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        judge = HttpLlmJudgeClient(
            base_url="https://api.example.com/v1",
            model="gpt-4o-mini",
            rubric=_sample_rubric(),
            client=http_client,
        )
        grader = JudgeGrader(judge, calibration=None, gate=True, name="llm-judge@1:test")
        sample, execution = _eval_sample_and_execution()
        grade = await grader.grade(sample, execution)

    assert grade.status is GradeStatus.PASS
    assert grade.hard_gate is False
    rationale = str(grade.evidence.get("judge_rationale", ""))
    assert leaked_secret not in rationale
    assert "[REDACTED]" in rationale


async def test_http_judge_position_bias_reversal_prompt_and_gating() -> None:
    captured_payloads: list[dict[str, object]] = []

    def handler_consistent(request: httpx.Request) -> httpx.Response:
        captured_payloads.append(json.loads(request.content))
        return httpx.Response(
            200,
            json=_chat_completion_json('{"verdict": "pass", "score": 0.95, "rationale": "ok"}'),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler_consistent)) as http_client:
        judge = HttpLlmJudgeClient(
            base_url="https://api.example.com/v1",
            model="gpt-4o-mini",
            rubric=_sample_rubric(),
            client=http_client,
        )
        calibration = _gating_calibration(judge.fingerprint)
        grader = JudgeGrader(judge, calibration=calibration, gate=True, name="llm-judge@1:test")
        sample, execution = _eval_sample_and_execution()
        grade = await grader.grade(sample, execution)

        # Also exercise reversed without reference
        await judge.judge(_sample_request(reference=None, reversed_order=False))
        await judge.judge(_sample_request(reference=None, reversed_order=True))

    assert grade.status is GradeStatus.PASS
    assert grade.hard_gate is True
    assert grade.judge_calibration_ref == "cal-valid"
    assert len(captured_payloads) == 4

    primary_messages = captured_payloads[0]["messages"]
    reversed_messages = captured_payloads[1]["messages"]
    assert isinstance(primary_messages, list) and isinstance(reversed_messages, list)
    # Normal order: Candidate Output before Reference Answer; reversed swaps them
    primary_user = str(primary_messages[1]["content"])
    reversed_user = str(reversed_messages[1]["content"])
    assert primary_user.index("### Candidate Output") < primary_user.index("### Reference Answer")
    assert reversed_user.index("### Reference Answer") < reversed_user.index("### Candidate Output")
    # Reversed system prompt reverses rubric criteria order
    primary_sys = str(primary_messages[0]["content"])
    reversed_sys = str(reversed_messages[0]["content"])
    assert primary_sys.index("factual_match") < primary_sys.index("clarity")
    assert reversed_sys.index("clarity") < reversed_sys.index("factual_match")

    # Now verify position-bias flip blocks hard_gate
    call_count = 0

    def handler_biased(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        verdict = "pass" if call_count == 1 else "fail"
        score = 0.9 if call_count == 1 else 0.1
        return httpx.Response(
            200,
            json=_chat_completion_json(json.dumps({"verdict": verdict, "score": score})),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler_biased)) as http_client:
        judge = HttpLlmJudgeClient(
            base_url="https://api.example.com/v1",
            model="gpt-4o-mini",
            rubric=_sample_rubric(),
            client=http_client,
        )
        grader = JudgeGrader(
            judge,
            calibration=_gating_calibration(judge.fingerprint),
            gate=True,
            name="llm-judge@1:test",
        )
        sample, execution = _eval_sample_and_execution()
        biased_grade = await grader.grade(sample, execution)

    assert biased_grade.status is GradeStatus.PASS
    assert biased_grade.hard_gate is False
    assert "position-bias" in str(biased_grade.evidence.get("reason", ""))


@pytest.mark.parametrize(
    "blocked_url",
    [
        "http://127.0.0.1:8080/v1",
        "http://[::1]:8080/v1",
        "http://169.254.169.254/v1",
        "http://[::ffff:127.0.0.1]:8080/v1",
        "http://[::ffff:169.254.169.254]/v1",
        "http://10.0.0.1/v1",
        "https://user:pass@api.example.com/v1",
    ],
)
def test_http_judge_rejects_unsafe_base_urls_by_default(blocked_url: str) -> None:
    with pytest.raises(ValueError):
        HttpLlmJudgeClient(
            base_url=blocked_url,
            model="gpt-4o-mini",
            rubric=_sample_rubric(),
        )


def test_http_judge_allows_private_url_when_opted_in() -> None:
    client = HttpLlmJudgeClient(
        base_url="http://127.0.0.1:8080/v1",
        model="gpt-4o-mini",
        rubric=_sample_rubric(),
        allow_private_urls=True,
    )
    assert client.endpoint == "http://127.0.0.1:8080/v1/chat/completions"


async def test_http_judge_blocks_redirects_without_following() -> None:
    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        return httpx.Response(
            302,
            headers={"Location": "http://169.254.169.254/latest/meta-data/"},
        )

    # Even if a caller passes a client with follow_redirects=True, judge() enforces False.
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        follow_redirects=True,
    ) as http_client:
        judge = HttpLlmJudgeClient(
            base_url="https://api.example.com/v1",
            model="gpt-4o-mini",
            rubric=_sample_rubric(),
            client=http_client,
        )
        response = await judge.judge(_sample_request())

    assert response.status is JudgeResponseStatus.ERROR
    assert response.rationale is not None
    assert "redirect" in response.rationale.lower()
    assert len(seen_urls) == 1


async def test_http_judge_dns_pinning_blocks_rebound_private_ips_and_pins_public_ip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import socket

    import httpcore

    from agentic_evalkit.errors import ManifestValidationError
    from agentic_evalkit.graders.http_judge import _SsrfGuardedNetworkBackend

    # 1. Hostname resolving to loopback / metadata / IPv6-mapped IPv4 is blocked before connect.
    class _RecordingBackend(httpcore.AsyncNetworkBackend):
        def __init__(self) -> None:
            self.connected: list[tuple[str, int]] = []

        async def connect_tcp(
            self,
            host: str,
            port: int,
            timeout: float | None = None,  # noqa: ASYNC109
            local_address: str | None = None,
            socket_options: object = None,
        ) -> httpcore.AsyncNetworkStream:
            self.connected.append((host, port))
            raise httpcore.ConnectError("stub connect")

        async def sleep(self, seconds: float) -> None:
            return None

    inner = _RecordingBackend()
    guarded = _SsrfGuardedNetworkBackend(inner)

    for resolved_ip in ("127.0.0.1", "169.254.169.254", "::ffff:127.0.0.1", "::1"):
        monkeypatch.setattr(
            socket,
            "getaddrinfo",
            lambda _h, _p, *_a, _ip=resolved_ip, **_kw: [
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", (_ip, 443))
            ],
        )
        with pytest.raises(ManifestValidationError, match="blocked"):
            await guarded.connect_tcp("rebind.example.com", 443)
    assert inner.connected == []

    # 2. Public IP resolution pins TCP connection directly to the validated IP (not hostname).
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda _h, _p, *_a, **_kw: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))
        ],
    )
    with pytest.raises(httpcore.ConnectError, match="stub connect"):
        await guarded.connect_tcp("api.example.com", 443)
    assert inner.connected == [("93.184.216.34", 443)]

    # 3. DNS lookup failure raises httpcore.ConnectError (normal transport error).
    def _fail_dns(_h: str, _p: int, type: int = 0) -> list[object]:  # noqa: A002
        raise socket.gaierror(-2, "Name or service not known")

    monkeypatch.setattr(socket, "getaddrinfo", _fail_dns)
    with pytest.raises(httpcore.ConnectError, match="failed to resolve"):
        await guarded.connect_tcp("nonexistent.example.invalid", 443)
