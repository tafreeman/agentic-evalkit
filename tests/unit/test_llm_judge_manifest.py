"""Unit tests for declarative ``grader: llm-judge@1`` manifest validation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from typer.testing import CliRunner

from agentic_evalkit.cli import app
from agentic_evalkit.errors import ManifestValidationError
from agentic_evalkit.manifest import dump_manifest, load_manifest
from agentic_evalkit.models.llm_judge import LlmJudgeGraderConfig

if TYPE_CHECKING:
    from pathlib import Path

_RUNNER = CliRunner()


def _write(tmp_path: Path, body: str, name: str = "eval.yaml") -> Path:
    path = tmp_path / name
    path.write_text(body, encoding="utf-8")
    return path


_VALID_LLM_JUDGE_YAML = (
    """
run_name: llm-judge-demo
dataset:
  provider: local
  dataset_id: cases.jsonl
adapter: gsm8k@1
grader: llm-judge@1
grader_config:
  base_url: https://api.example.com/v1
  model: gpt-4o-mini
  credential_hook: EVALKIT_JUDGE_API_KEY
  pass_score_threshold: 0.75
  gate: true
  timeout_seconds: 15.0
  temperature: 0.0
  max_tokens: 256
  seed: 42
  rubric:
    rubric_id: answer-accuracy-v1
    criteria:
      - criterion_id: factual_match
        description: Candidate answer states the same final value as the reference.
        scale: binary
        requires_evidence: true
        weight: 1.0
        hard_gate: true
target:
  kind: callable
  import_string: agentic_evalkit.examples.zero_target:zero_target
""".strip()
    + "\n"
)


def test_llm_judge_manifest_loads_and_round_trips_identically(tmp_path: Path) -> None:
    manifest_path = _write(tmp_path, _VALID_LLM_JUDGE_YAML)
    document = load_manifest(manifest_path)

    assert document.manifest.grader == "llm-judge@1"
    assert isinstance(document.grader_config, LlmJudgeGraderConfig)
    assert document.grader_config.base_url == "https://api.example.com/v1"
    assert document.grader_config.model == "gpt-4o-mini"
    assert document.grader_config.credential_hook == "EVALKIT_JUDGE_API_KEY"
    assert document.grader_config.pass_score_threshold == 0.75
    assert document.grader_config.timeout_seconds == 15.0
    assert document.grader_config.rubric.rubric_id == "answer-accuracy-v1"
    assert len(document.grader_config.rubric.criteria) == 1

    dumped = dump_manifest(document)
    reloaded = load_manifest(_write(tmp_path, dumped, name="roundtrip.yaml"))
    assert reloaded.grader_config == document.grader_config
    assert dump_manifest(reloaded) == dumped


def test_llm_judge_requires_grader_config(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        """
run_name: missing-config
dataset:
  provider: local
  dataset_id: cases.jsonl
adapter: gsm8k@1
grader: llm-judge@1
target:
  kind: callable
  import_string: agentic_evalkit.examples.zero_target:zero_target
""".strip()
        + "\n",
    )
    with pytest.raises(
        ManifestValidationError, match="llm-judge@1 requires a grader_config"
    ) as exc:
        load_manifest(path)
    errors = exc.value.context["errors"]
    assert isinstance(errors, tuple)
    assert any(entry["path"] == "grader_config" for entry in errors)  # type: ignore[index]


@pytest.mark.parametrize(
    "bad_hook",
    [
        "${OPENAI_API_KEY}",
        "sk-live-secret-value",
        "Bearer my-token",
        "123_INVALID",
        "",
    ],
)
def test_llm_judge_rejects_invalid_credential_hook(tmp_path: Path, bad_hook: str) -> None:
    yaml_text = _VALID_LLM_JUDGE_YAML.replace(
        "credential_hook: EVALKIT_JUDGE_API_KEY",
        f'credential_hook: "{bad_hook}"',
    )
    path = _write(tmp_path, yaml_text)
    with pytest.raises(ManifestValidationError) as exc:
        load_manifest(path)
    errors = exc.value.context["errors"]
    assert isinstance(errors, tuple)
    assert any(
        entry["path"] == "grader_config.credential_hook"
        for entry in errors  # type: ignore[index]
    )


@pytest.mark.parametrize(
    "bad_url",
    [
        "ftp://api.example.com/v1",
        "not-a-url",
        "https://api.example.com/v1 with space",
        "https://",
    ],
)
def test_llm_judge_rejects_invalid_base_url(tmp_path: Path, bad_url: str) -> None:
    yaml_text = _VALID_LLM_JUDGE_YAML.replace(
        "base_url: https://api.example.com/v1",
        f'base_url: "{bad_url}"',
    )
    path = _write(tmp_path, yaml_text)
    with pytest.raises(ManifestValidationError) as exc:
        load_manifest(path)
    errors = exc.value.context["errors"]
    assert isinstance(errors, tuple)
    assert any(
        entry["path"] == "grader_config.base_url"
        for entry in errors  # type: ignore[index]
    )


def test_llm_judge_rejects_empty_rubric_criteria(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        """
run_name: empty-rubric
dataset:
  provider: local
  dataset_id: cases.jsonl
adapter: gsm8k@1
grader: llm-judge@1
grader_config:
  base_url: https://api.example.com/v1
  model: gpt-4o-mini
  rubric:
    rubric_id: empty-v1
    criteria: []
target:
  kind: callable
  import_string: agentic_evalkit.examples.zero_target:zero_target
""".strip()
        + "\n",
    )
    with pytest.raises(ManifestValidationError) as exc:
        load_manifest(path)
    errors = exc.value.context["errors"]
    assert isinstance(errors, tuple)
    assert any("grader_config" in entry["path"] for entry in errors)  # type: ignore[index]


def test_llm_judge_rejects_holistic_rubric_without_evidence(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        """
run_name: holistic-rubric
dataset:
  provider: local
  dataset_id: cases.jsonl
adapter: gsm8k@1
grader: llm-judge@1
grader_config:
  base_url: https://api.example.com/v1
  model: gpt-4o-mini
  rubric:
    rubric_id: bad-v1
    criteria:
      - criterion_id: overall_vibe
        description: Is this a good response overall?
        requires_evidence: false
target:
  kind: callable
  import_string: agentic_evalkit.examples.zero_target:zero_target
""".strip()
        + "\n",
    )
    with pytest.raises(ManifestValidationError) as exc:
        load_manifest(path)
    errors = exc.value.context["errors"]
    assert isinstance(errors, tuple)
    assert any("grader_config.rubric" in entry["path"] for entry in errors)  # type: ignore[index]


def test_llm_judge_rejects_non_finite_floats(tmp_path: Path) -> None:
    yaml_text = _VALID_LLM_JUDGE_YAML.replace("timeout_seconds: 15.0", "timeout_seconds: .inf")
    path = _write(tmp_path, yaml_text)
    with pytest.raises(ManifestValidationError) as exc:
        load_manifest(path)
    errors = exc.value.context["errors"]
    assert isinstance(errors, tuple)
    assert any(
        entry["path"] == "grader_config.timeout_seconds"
        for entry in errors  # type: ignore[index]
    )


def test_llm_judge_rejects_combination_with_components(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        _VALID_LLM_JUDGE_YAML + "components:\n  path: factory.py\n",
    )
    with pytest.raises(ManifestValidationError, match="choose either grader_config or components"):
        load_manifest(path)


def test_validate_cli_accepts_valid_and_rejects_invalid_llm_judge_manifest(tmp_path: Path) -> None:
    valid_path = _write(tmp_path, _VALID_LLM_JUDGE_YAML, name="valid.yaml")
    ok = _RUNNER.invoke(app, ["validate", str(valid_path)])
    assert ok.exit_code == 0
    assert "valid" in ok.output

    invalid_path = _write(
        tmp_path,
        _VALID_LLM_JUDGE_YAML.replace(
            "credential_hook: EVALKIT_JUDGE_API_KEY",
            'credential_hook: "${OPENAI_API_KEY}"',
        ),
        name="invalid.yaml",
    )
    bad = _RUNNER.invoke(app, ["validate", str(invalid_path)])
    assert bad.exit_code == 2
    assert "manifest_validation_error" in bad.output


@pytest.mark.parametrize(
    "blocked_url",
    [
        "http://127.0.0.1:8080/v1",
        "http://127.1/v1",
        "http://2130706433/v1",
        "http://0x7f000001/v1",
        "http://[::1]:8080/v1",
        "http://localhost:8080/v1",
        "http://sub.localhost:8080/v1",
        "http://10.0.0.1/v1",
        "http://172.16.0.1/v1",
        "http://192.168.1.1/v1",
        "http://[fd00::1]/v1",
        "http://169.254.169.254/latest/meta-data/",
        "http://[fe80::1]/v1",
        "http://metadata.google.internal/computeMetadata/v1/",
        "http://[::ffff:127.0.0.1]:8080/v1",
        "http://[::ffff:169.254.169.254]/v1",
        "http://[::ffff:10.0.0.1]/v1",
        "http://0.0.0.0:8080/v1",
        "http://[::]/v1",
        "http://224.0.0.1/v1",
        "http://240.0.0.1/v1",
        "http://100.64.0.1/v1",
        "https://user:pass@api.example.com/v1",
        "https://secret-token@api.example.com/v1",
        "https://api.example.com:99999/v1",
    ],
)
def test_llm_judge_rejects_ssrf_and_userinfo_base_urls_by_default(
    tmp_path: Path, blocked_url: str
) -> None:
    yaml_text = _VALID_LLM_JUDGE_YAML.replace(
        "base_url: https://api.example.com/v1",
        f'base_url: "{blocked_url}"',
    )
    path = _write(tmp_path, yaml_text)
    with pytest.raises(ManifestValidationError) as exc:
        load_manifest(path)
    errors = exc.value.context["errors"]
    assert isinstance(errors, tuple)
    assert any(
        entry["path"] == "grader_config.base_url"
        for entry in errors  # type: ignore[index]
    )


def test_llm_judge_allow_private_judge_url_permits_loopback_but_still_rejects_userinfo(
    tmp_path: Path,
) -> None:
    loopback_path = _write(
        tmp_path,
        _VALID_LLM_JUDGE_YAML.replace(
            "base_url: https://api.example.com/v1",
            "base_url: http://127.0.0.1:8080/v1",
        ),
        name="loopback.yaml",
    )
    with pytest.raises(ManifestValidationError):
        load_manifest(loopback_path)

    loaded = load_manifest(loopback_path, allow_private_judge_url=True)
    assert isinstance(loaded.grader_config, LlmJudgeGraderConfig)
    assert loaded.grader_config.base_url == "http://127.0.0.1:8080/v1"

    userinfo_path = _write(
        tmp_path,
        _VALID_LLM_JUDGE_YAML.replace(
            "base_url: https://api.example.com/v1",
            "base_url: http://user:pass@127.0.0.1:8080/v1",
        ),
        name="userinfo.yaml",
    )
    with pytest.raises(ManifestValidationError):
        load_manifest(userinfo_path, allow_private_judge_url=True)
