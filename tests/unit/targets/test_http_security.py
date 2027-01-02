"""Security tests for shared outbound URL and credential-hook validation across HTTP targets."""

from __future__ import annotations

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING

import httpx
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from agentic_evalkit.cli import app
from agentic_evalkit.cli.runs import _build_target, _resolve_provider_token
from agentic_evalkit.errors import ManifestValidationError
from agentic_evalkit.manifest import (
    AnthropicTargetConfig,
    HttpTargetConfig,
    OpenAiTargetConfig,
    load_manifest,
)
from agentic_evalkit.models import EvalSample, ExecutionStatus
from agentic_evalkit.targets import AnthropicTarget, HttpTarget, OpenAiTarget
from agentic_evalkit.targets._http_common import (
    post_json_with_retries,
    validate_credential_hook,
    validate_outbound_url,
)

if TYPE_CHECKING:
    from pathlib import Path

runner = CliRunner()


def _sample() -> EvalSample:
    return EvalSample(
        sample_id="s1",
        input={"question": "What is 2+2?"},
        reference="4",
        source_digest="sha256:s1",
        adapter="identity@1",
    )


async def _no_op_sleep(_seconds: float) -> None:
    return None


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "   ",
        "https://example.com/path with space",
        "https://example.com/\nfoo",
        "https://example.com/${SECRET}",
        "file:///etc/passwd",
        "ftp://example.com/resource",
        "gopher://127.0.0.1:70/",
        "javascript:alert(1)",
        "https://",
        "https://example.com:99999/v1",
        "https://user:pass@example.com/v1",
        "https://user@example.com/v1",
        "https://:pass@example.com/v1",
    ],
)
def test_validate_outbound_url_rejects_malformed_schemes_and_userinfo(bad_url: str) -> None:
    with pytest.raises(ValueError):
        validate_outbound_url(bad_url)
    with pytest.raises(ValueError):
        validate_outbound_url(bad_url, allow_private=True)


@pytest.mark.parametrize(
    "blocked_url",
    [
        "http://127.0.0.1:8000/v1",
        "http://127.255.255.254/v1",
        "http://localhost:11434/v1",
        "http://sub.localhost:8080/v1",
        "http://[::1]:8000/v1",
        "http://10.0.0.1/v1",
        "http://172.16.0.5/v1",
        "http://192.168.1.10/v1",
        "http://[fc00::1]/v1",
        "http://[fd12::1]/v1",
        "http://169.254.169.254/latest/meta-data/",
        "http://169.254.0.1/v1",
        "http://[fe80::1]/v1",
        "http://[fe80::1%25eth0]/v1",
        "http://224.0.0.1/v1",
        "http://[ff02::1]/v1",
        "http://0.0.0.0/v1",
        "http://[::]/v1",
        "http://100.64.0.1/v1",
        "http://240.0.0.1/v1",
        "http://[::ffff:127.0.0.1]/v1",
        "http://[::ffff:169.254.169.254]/v1",
        "http://[::ffff:8.8.8.8]/v1",
        "http://[::ffff:7f00:1]/v1",
    ],
)
def test_validate_outbound_url_blocks_private_loopback_metadata_and_mapped_ips(
    blocked_url: str,
) -> None:
    with pytest.raises(ValueError, match="allow-private-targets"):
        validate_outbound_url(blocked_url)
    assert validate_outbound_url(blocked_url, allow_private=True) == blocked_url


@pytest.mark.parametrize(
    "resolved_ip",
    [
        "127.0.0.1",
        "10.1.2.3",
        "172.20.0.1",
        "192.168.0.1",
        "169.254.169.254",
        "::1",
        "fe80::1",
        "::ffff:127.0.0.1",
    ],
)
def test_validate_outbound_url_blocks_dns_resolved_private_ips(resolved_ip: str) -> None:
    def fake_resolver(_host: str, port: int) -> list[tuple[object, ...]]:
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (resolved_ip, port))]

    with pytest.raises(ValueError, match="resolved to blocked IP"):
        validate_outbound_url("https://rebind.example.test/v1", resolver=fake_resolver)


def test_validate_outbound_url_allows_public_ips_and_handles_gaierror() -> None:
    assert validate_outbound_url("https://8.8.8.8/v1") == "https://8.8.8.8/v1"

    def public_resolver(_host: str, port: int) -> list[tuple[object, ...]]:
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]

    assert (
        validate_outbound_url("https://api.example.test/v1", resolver=public_resolver)
        == "https://api.example.test/v1"
    )

    def failing_resolver(_host: str, _port: int) -> list[tuple[object, ...]]:
        raise socket.gaierror("offline")

    assert (
        validate_outbound_url("https://offline.example.test/v1", resolver=failing_resolver)
        == "https://offline.example.test/v1"
    )


@pytest.mark.parametrize(
    "valid_hook",
    [
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "AGENTIC_EVALKIT_TOKEN",
        "AGENTIC_EVALKIT_PROVIDER_KEY_1",
    ],
)
def test_validate_credential_hook_allows_allowlisted_names(valid_hook: str) -> None:
    assert validate_credential_hook(valid_hook) == valid_hook


@pytest.mark.parametrize(
    "bad_hook",
    [
        "",
        "AGENTIC_EVALKIT_",
        "AWS_SECRET_ACCESS_KEY",
        "GITHUB_TOKEN",
        "EVALKIT_INERT_CANARY_ENV",
        "CUSTOM_SECRET",
        "${OPENAI_API_KEY}",
        "sk-live-secret",
        "OPENAI API KEY",
        "123_INVALID",
    ],
)
def test_validate_credential_hook_rejects_non_allowlisted_and_invalid_names(bad_hook: str) -> None:
    with pytest.raises(ValueError):
        validate_credential_hook(bad_hook)


def test_target_configs_enforce_url_credential_hook_and_custom_base_url_policy() -> None:
    with pytest.raises(ValidationError):
        HttpTargetConfig(url="http://127.0.0.1:8080/eval")
    with pytest.raises(ValidationError):
        HttpTargetConfig(url="https://example.test/eval", credential_hook="AWS_SECRET_ACCESS_KEY")
    with pytest.raises(ValidationError):
        OpenAiTargetConfig(model="gpt-4o-mini", base_url="http://169.254.169.254/latest")
    with pytest.raises(ValidationError):
        OpenAiTargetConfig(model="gpt-4o-mini", credential_hook="GITHUB_TOKEN")
    with pytest.raises(ValidationError):
        AnthropicTargetConfig(model="claude-sonnet-4-5", base_url="http://[::1]:8080")
    with pytest.raises(ValidationError):
        AnthropicTargetConfig(model="claude-sonnet-4-5", credential_hook="EVALKIT_INERT_CANARY_ENV")

    # Pairing a custom base_url with an allowlisted credential_hook requires opt-in.
    with pytest.raises(ValidationError, match="allow-private-targets"):
        OpenAiTargetConfig(
            model="gpt-4o-mini",
            base_url="https://custom.proxy.test/v1",
            credential_hook="OPENAI_API_KEY",
        )
    with pytest.raises(ValidationError, match="allow-private-targets"):
        AnthropicTargetConfig(
            model="claude-sonnet-4-5",
            base_url="https://custom.proxy.test/v1",
            credential_hook="ANTHROPIC_API_KEY",
        )

    # Official provider origins may pair with allowlisted hooks by default.
    assert (
        OpenAiTargetConfig(
            model="gpt-4o-mini",
            base_url="https://api.openai.com/v1",
            credential_hook="OPENAI_API_KEY",
        ).credential_hook
        == "OPENAI_API_KEY"
    )
    assert (
        AnthropicTargetConfig(
            model="claude-sonnet-4-5",
            base_url="https://api.anthropic.com/v1",
            credential_hook="ANTHROPIC_API_KEY",
        ).credential_hook
        == "ANTHROPIC_API_KEY"
    )

    # Opt-in context allows custom base_url + allowlisted hook, but never non-allowlisted hooks.
    opted_in = OpenAiTargetConfig.model_validate(
        {
            "model": "llama3",
            "base_url": "http://127.0.0.1:11434/v1",
            "credential_hook": "AGENTIC_EVALKIT_LOCAL_TOKEN",
        },
        context={"allow_private_targets": True},
    )
    assert opted_in.base_url == "http://127.0.0.1:11434/v1"
    with pytest.raises(ValidationError):
        OpenAiTargetConfig.model_validate(
            {
                "model": "llama3",
                "base_url": "http://127.0.0.1:11434/v1",
                "credential_hook": "AWS_SECRET_ACCESS_KEY",
            },
            context={"allow_private_targets": True},
        )


def test_cli_target_builders_enforce_validation_defense_in_depth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "super-secret-aws-value")
    with pytest.raises(ManifestValidationError) as exc_info:
        _resolve_provider_token(
            provider="openai",
            credential_hook="AWS_SECRET_ACCESS_KEY",
            default_env_var="OPENAI_API_KEY",
            base_url=None,
            default_base_url="https://api.openai.com",
        )
    assert "super-secret-aws-value" not in str(exc_info.value)

    private_http = HttpTargetConfig.model_validate(
        {"url": "http://127.0.0.1:9000/eval"},
        context={"allow_private_targets": True},
    )
    with pytest.raises(ManifestValidationError, match="allow-private-targets"):
        _build_target(private_http, allow_private_targets=False)

    custom_openai = OpenAiTargetConfig.model_validate(
        {
            "model": "gpt-4o-mini",
            "base_url": "https://proxy.example.test/v1",
            "credential_hook": "OPENAI_API_KEY",
        },
        context={"allow_private_targets": True},
    )
    monkeypatch.setenv("OPENAI_API_KEY", "sk-never-leak-me")
    with pytest.raises(ManifestValidationError, match="allow-private-targets") as custom_exc:
        _build_target(custom_openai, allow_private_targets=False)
    assert "sk-never-leak-me" not in str(custom_exc.value)


@pytest.mark.asyncio
async def test_targets_block_private_urls_at_request_time_with_zero_requests() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"sample_id": "s1", "output": {"answer": "ok"}})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    http_target = HttpTarget(client=client, url="http://127.0.0.1:8000/eval", name="local")
    openai_target = OpenAiTarget(
        client=client, model="llama3", base_url="http://169.254.169.254/v1"
    )
    anthropic_target = AnthropicTarget(
        client=client, model="claude-sonnet-4-5", base_url="http://[::1]:8000/v1"
    )

    for target in (http_target, openai_target, anthropic_target):
        result = await target.execute(_sample(), attempt=1, timeout_seconds=5.0)
        assert result.status is ExecutionStatus.ERROR
        assert result.error is not None
        assert result.error["type"] == "InvalidTargetUrl"

    await client.aclose()
    assert seen == []


@pytest.mark.asyncio
async def test_post_json_blocks_redirects_even_when_client_enables_follow_redirects() -> None:
    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        return httpx.Response(
            302,
            headers={"Location": "http://169.254.169.254/latest/meta-data/"},
        )

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        follow_redirects=True,
    )
    outcome = await post_json_with_retries(
        client=client,
        url="https://example.test/eval",
        payload={"hello": "world"},
        headers=lambda: {"Authorization": "Bearer secret-token-value"},
        timeout_seconds=5.0,
        timeout_label="redirect test",
        max_retries=1,
        sleep=_no_op_sleep,
    )
    await client.aclose()

    assert seen_urls == ["https://example.test/eval"]
    assert outcome.response is None
    assert outcome.status is ExecutionStatus.ERROR
    assert outcome.error_type == "RedirectBlockedError"
    assert outcome.response_status == 302
    assert "169.254.169.254" not in (outcome.error_message or "")
    assert "secret-token-value" not in (outcome.error_message or "")


@pytest.mark.asyncio
async def test_post_json_revalidates_dns_on_retry_to_mitigate_dns_rebinding() -> None:
    calls = 0
    seen_requests = 0

    def rebinding_resolver(_host: str, port: int) -> list[tuple[object, ...]]:
        nonlocal calls
        calls += 1
        ip = "93.184.216.34" if calls == 1 else "127.0.0.1"
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port))]

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal seen_requests
        seen_requests += 1
        return httpx.Response(503, headers={"Retry-After": "0"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    outcome = await post_json_with_retries(
        client=client,
        url="https://rebind.example.test/eval",
        payload={"ping": True},
        headers=None,
        timeout_seconds=5.0,
        timeout_label="rebind test",
        max_retries=2,
        sleep=_no_op_sleep,
        resolver=rebinding_resolver,
    )
    await client.aclose()

    assert calls == 2
    assert seen_requests == 1
    assert outcome.status is ExecutionStatus.ERROR
    assert outcome.error_type == "InvalidTargetUrl"


def _write_local_manifest(
    tmp_path: Path,
    *,
    kind: str,
    url: str,
    credential_hook: str | None,
) -> Path:
    dataset_path = tmp_path / "questions.jsonl"
    if not dataset_path.exists():
        dataset_path.write_text(
            '{"id": "q1", "question": "What is 2+2?", "answer": "4"}\n',
            encoding="utf-8",
        )
    if kind == "http":
        target_lines = [
            "  kind: http",
            f"  url: {url}",
        ]
    else:
        target_lines = [
            f"  kind: {kind}",
            "  model: test-model",
            f"  base_url: {url}",
        ]
    if credential_hook is not None:
        target_lines.append(f"  credential_hook: {credential_hook}")
    manifest_path = tmp_path / f"manifest_{kind}.yaml"
    manifest_path.write_text(
        "\n".join(
            [
                'schema_version: "1"',
                f"run_name: security-{kind}",
                "dataset:",
                "  provider: local",
                f"  dataset_id: {dataset_path.name}",
                "adapter: field-map@1",
                "field_map:",
                "  sample_id: [id]",
                "  input:",
                "    question: [question]",
                "  reference: [answer]",
                "grader: normalized-exact@1",
                "target:",
                *target_lines,
                "attempts: 1",
                "concurrency: 1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return manifest_path


def test_cli_blocks_loopback_and_canary_hook_across_all_http_targets_with_zero_requests(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[tuple[str, dict[str, str], bytes]] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            captured.append((self.path, dict(self.headers.items()), body))
            payload = json.dumps({"sample_id": "q1", "output": {"answer": "4"}}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return None

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    canary_secret = "inert-canary-" + "marker-7a3c9e1b"
    monkeypatch.setenv("EVALKIT_INERT_CANARY_ENV", canary_secret)
    monkeypatch.setenv("AGENTIC_EVALKIT_LOCAL_CANARY", "local-optin-secret-999")
    monkeypatch.chdir(tmp_path)

    try:
        for kind in ("http", "openai", "anthropic"):
            manifest_path = _write_local_manifest(
                tmp_path,
                kind=kind,
                url=f"http://127.0.0.1:{port}",
                credential_hook="EVALKIT_INERT_CANARY_ENV",
            )
            out_dir = tmp_path / f"out_{kind}"
            result = runner.invoke(
                app,
                ["run", str(manifest_path), "--yes", "--output-dir", str(out_dir)],
            )
            assert result.exit_code != 0, f"{kind} unexpectedly succeeded: {result.stdout}"
            assert canary_secret not in result.stdout

            metadata_manifest = _write_local_manifest(
                tmp_path,
                kind=kind,
                url="http://169.254.169.254/latest/meta-data",
                credential_hook=None,
            )
            meta_res = runner.invoke(
                app,
                ["run", str(metadata_manifest), "--yes", "--output-dir", str(out_dir)],
            )
            assert meta_res.exit_code != 0

        assert captured == []

        # Explicit opt-in with allowlisted credential hook succeeds against trusted loopback server.
        local_http = _write_local_manifest(
            tmp_path,
            kind="http",
            url=f"http://127.0.0.1:{port}/eval",
            credential_hook="AGENTIC_EVALKIT_LOCAL_CANARY",
        )
        validate_blocked = runner.invoke(app, ["validate", str(local_http)])
        assert validate_blocked.exit_code != 0
        validate_ok = runner.invoke(app, ["validate", str(local_http), "--allow-private-targets"])
        assert validate_ok.exit_code == 0, validate_ok.stdout

        optin_out = tmp_path / "out_optin"
        optin_res = runner.invoke(
            app,
            [
                "run",
                str(local_http),
                "--yes",
                "--allow-private-targets",
                "--output-dir",
                str(optin_out),
            ],
        )
        assert optin_res.exit_code == 0, optin_res.stdout
        assert len(captured) == 1
        assert captured[0][0] == "/eval"
        assert "local-optin-secret-999" not in optin_res.stdout
        reports = list(optin_out.glob("*.json"))
        assert len(reports) == 1
        assert "local-optin-secret-999" not in reports[0].read_text(encoding="utf-8")

        # load_manifest also respects allow_private_targets directly.
        assert load_manifest(local_http, allow_private_targets=True).target.kind == "http"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)
