"""Tests for CLI wiring, manifest round-tripping, and provenance of OpenAI/Anthropic targets."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING

import httpx
import pytest

from agentic_evalkit.cli.runs import _build_target, _with_provenance_fingerprints
from agentic_evalkit.errors import IncompatibleRuns, ManifestValidationError
from agentic_evalkit.manifest import (
    AnthropicTargetConfig,
    ManifestDocument,
    OpenAiTargetConfig,
    dump_manifest,
    load_manifest,
)
from agentic_evalkit.models import (
    DatasetRef,
    EvalRunManifest,
    EvalRunResult,
    EvalSample,
    ExecutionStatus,
    ResolvedDataset,
    RunSummary,
)
from agentic_evalkit.stats.compare import compare_runs
from agentic_evalkit.targets import AnthropicTarget, HttpTarget, OpenAiTarget

if TYPE_CHECKING:
    from pathlib import Path


def _base_manifest(run_name: str = "provider-test") -> EvalRunManifest:
    return EvalRunManifest(
        run_name=run_name,
        dataset_ref=DatasetRef(provider="huggingface", dataset_id="openai/gsm8k"),
        adapter="gsm8k@1",
        grader="normalized-exact@1",
        target_name="cli-target",
    )


def _dummy_run_result(manifest: EvalRunManifest) -> EvalRunResult:
    now = datetime.now(UTC)
    return EvalRunResult(
        run_id=f"run-{manifest.run_name}",
        manifest=manifest,
        resolved_dataset=ResolvedDataset(
            dataset_id="openai/gsm8k",
            config="main",
            split="test",
            revision="abc123",
            row_count=0,
        ),
        samples=(),
        summary=RunSummary(total=0),
        started_at=now,
        finished_at=now,
    )


def test_openai_and_anthropic_manifests_load_validate_and_round_trip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AGENTIC_EVALKIT_OPENAI_KEY", "sk-secret-openai-never-saved")
    monkeypatch.setenv("AGENTIC_EVALKIT_ANTHROPIC_KEY", "sk-ant-secret-never-saved")

    openai_yaml = tmp_path / "openai.yaml"
    openai_yaml.write_text(
        """
schema_version: "1"
run_name: openai-gsm8k
dataset:
  provider: huggingface
  dataset_id: openai/gsm8k
adapter: gsm8k@1
grader: normalized-exact@1
target:
  kind: openai
  model: gpt-4o-mini
  base_url: http://localhost:11434/v1
  credential_hook: AGENTIC_EVALKIT_OPENAI_KEY
  system_prompt: Solve the problem.
  prompt_template: "Question: {{ question }}"
  output_key: answer
  temperature: 0.0
  max_tokens: 128
  top_p: 0.9
  seed: 7
""".strip()
        + "\n",
        encoding="utf-8",
    )

    loaded_openai = load_manifest(openai_yaml, allow_private_targets=True)
    assert isinstance(loaded_openai.target, OpenAiTargetConfig)
    assert loaded_openai.target.model == "gpt-4o-mini"
    assert loaded_openai.target.seed == 7
    dumped_openai = dump_manifest(loaded_openai)
    assert "sk-secret-openai-never-saved" not in dumped_openai
    round_trip_openai = tmp_path / "openai-rt.yaml"
    round_trip_openai.write_text(dumped_openai, encoding="utf-8")
    assert (
        load_manifest(round_trip_openai, allow_private_targets=True).target == loaded_openai.target
    )

    anthropic_yaml = tmp_path / "anthropic.yaml"
    anthropic_yaml.write_text(
        """
schema_version: "1"
run_name: anthropic-gsm8k
dataset:
  provider: huggingface
  dataset_id: openai/gsm8k
adapter: gsm8k@1
grader: normalized-exact@1
target:
  kind: anthropic
  model: claude-sonnet-4-5
  credential_hook: AGENTIC_EVALKIT_ANTHROPIC_KEY
  system_prompt: Solve carefully.
  prompt_field: question
  max_tokens: 512
  temperature: 0.2
  top_p: 0.95
""".strip()
        + "\n",
        encoding="utf-8",
    )

    loaded_anthropic = load_manifest(anthropic_yaml)
    assert isinstance(loaded_anthropic.target, AnthropicTargetConfig)
    assert loaded_anthropic.target.max_tokens == 512
    assert loaded_anthropic.target.output_key == "answer"
    dumped_anthropic = dump_manifest(loaded_anthropic)
    assert "sk-ant-secret-never-saved" not in dumped_anthropic
    round_trip_anthropic = tmp_path / "anthropic-rt.yaml"
    round_trip_anthropic.write_text(dumped_anthropic, encoding="utf-8")
    assert load_manifest(round_trip_anthropic).target == loaded_anthropic.target


def test_manifest_rejects_invalid_provider_configs(tmp_path: Path) -> None:
    both_prompts = tmp_path / "both.yaml"
    both_prompts.write_text(
        """
run_name: bad
dataset:
  provider: huggingface
  dataset_id: openai/gsm8k
adapter: gsm8k@1
grader: normalized-exact@1
target:
  kind: openai
  model: gpt-4o-mini
  prompt_field: question
  prompt_template: "{{ question }}"
""".strip()
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ManifestValidationError):
        load_manifest(both_prompts)

    with pytest.raises(ValueError, match="finite"):
        OpenAiTargetConfig(model="gpt-4o-mini", temperature=float("inf"))

    with pytest.raises(ValueError, match="finite"):
        OpenAiTargetConfig(model="gpt-4o-mini", temperature=float("nan"))

    with pytest.raises(ValueError, match="finite"):
        AnthropicTargetConfig(model="claude-sonnet-4-5", top_p=float("inf"))


def test_build_target_fails_fast_on_missing_credentials_and_allows_local_base_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("AGENTIC_EVALKIT_CUSTOM_KEY", raising=False)

    with pytest.raises(ManifestValidationError, match="OPENAI_API_KEY"):
        _build_target(OpenAiTargetConfig(model="gpt-4o-mini"))

    with pytest.raises(ManifestValidationError, match="AGENTIC_EVALKIT_CUSTOM_KEY"):
        _build_target(
            OpenAiTargetConfig(model="gpt-4o-mini", credential_hook="AGENTIC_EVALKIT_CUSTOM_KEY")
        )

    with pytest.raises(ManifestValidationError, match="ANTHROPIC_API_KEY"):
        _build_target(AnthropicTargetConfig(model="claude-sonnet-4-5"))

    # Local OpenAI-compatible server with base_url and no credential_hook works when opted in.
    local_cfg = OpenAiTargetConfig.model_validate(
        {"model": "llama3", "base_url": "http://localhost:11434/v1"},
        context={"allow_private_targets": True},
    )
    local_openai = _build_target(local_cfg, allow_private_targets=True)
    assert isinstance(local_openai, OpenAiTarget)

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-openai-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-key")
    built_openai = _build_target(OpenAiTargetConfig(model="gpt-4o-mini"))
    built_anthropic = _build_target(AnthropicTargetConfig(model="claude-sonnet-4-5"))
    assert isinstance(built_openai, OpenAiTarget)
    assert isinstance(built_anthropic, AnthropicTarget)

    # Invalid Jinja2 template syntax fails fast with ManifestValidationError.
    with pytest.raises(ManifestValidationError, match="invalid openai target"):
        _build_target(OpenAiTargetConfig(model="gpt-4o-mini", prompt_template="{{ unclosed"))

    with pytest.raises(ManifestValidationError, match="invalid anthropic target"):
        _build_target(
            AnthropicTargetConfig(model="claude-sonnet-4-5", prompt_template="{{ unclosed")
        )


def test_target_fingerprint_changes_on_request_shaping_settings_and_blocks_compare_runs() -> None:
    base_cfg = OpenAiTargetConfig(
        model="gpt-4o-mini",
        base_url="https://api.openai.com",
        system_prompt="Be concise.",
        prompt_template="{{ question }}",
        temperature=0.0,
        max_tokens=128,
        top_p=1.0,
        seed=1,
    )
    base_manifest = _with_provenance_fingerprints(_base_manifest("base"), base_cfg)
    assert base_manifest.target_fingerprint is not None

    variants = [
        base_cfg.model_copy(update={"model": "gpt-4o"}),
        base_cfg.model_copy(update={"base_url": "http://localhost:11434/v1"}),
        base_cfg.model_copy(update={"system_prompt": "Be verbose."}),
        base_cfg.model_copy(update={"prompt_template": "Q: {{ question }}"}),
        base_cfg.model_copy(update={"temperature": 0.7}),
        base_cfg.model_copy(update={"max_tokens": 256}),
        base_cfg.model_copy(update={"top_p": 0.5}),
        base_cfg.model_copy(update={"seed": 2}),
    ]
    for variant in variants:
        variant_manifest = _with_provenance_fingerprints(_base_manifest("variant"), variant)
        assert variant_manifest.target_fingerprint != base_manifest.target_fingerprint

    with pytest.raises(IncompatibleRuns, match="target fingerprint differs"):
        compare_runs(
            _dummy_run_result(base_manifest),
            _dummy_run_result(_with_provenance_fingerprints(_base_manifest("v2"), variants[0])),
            seed=0,
        )

    # Confirm ManifestDocument round-trips with AnthropicTargetConfig as well.
    doc = ManifestDocument(
        manifest=_base_manifest("anth"),
        target=AnthropicTargetConfig(model="claude-sonnet-4-5", max_tokens=256),
    )
    assert "claude-sonnet-4-5" in dump_manifest(doc)


@pytest.mark.asyncio
async def test_http_target_also_redacts_x_api_key_header() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"sample_id": "s1", "output": {"answer": "ok"}})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    target = HttpTarget(
        client=client,
        url="https://example.test/execute",
        name="remote",
        headers=lambda: {"x-api-key": "super-secret-api-key"},
    )
    sample = EvalSample(
        sample_id="s1",
        input={"question": "hi"},
        source_digest="sha256:s1",
        adapter="identity@1",
    )
    result = await target.execute(sample, attempt=1, timeout_seconds=5.0)
    await client.aclose()

    assert result.status is ExecutionStatus.COMPLETED
    assert "super-secret-api-key" not in result.model_dump_json()
    recorded = result.environment_metadata["request_headers"]
    assert isinstance(recorded, dict)
    assert recorded["x-api-key"] == "***redacted***"
