"""CLI tests for declarative ``llm-judge@1`` across run, score, and calibrate."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import httpx
import pytest
from typer.testing import CliRunner

from agentic_evalkit.cli import app
from agentic_evalkit.cli._scoring import build_llm_judge_client, llm_judge_grader
from agentic_evalkit.cli.reports import load_run_result
from agentic_evalkit.errors import ManifestValidationError
from agentic_evalkit.graders.calibration import CalibrationArtifact
from agentic_evalkit.manifest import load_manifest
from agentic_evalkit.models.llm_judge import LlmJudgeGraderConfig

if TYPE_CHECKING:
    from pathlib import Path

_RUNNER = CliRunner()


def _write_dataset(path: Path) -> None:
    rows = [
        {"question": "What is 1 + 1?", "answer": "#### 0"},
        {"question": "What is 2 - 2?", "answer": "#### 0"},
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def _write_labeled_set(path: Path, *, good_count: int = 30, bad_count: int = 30) -> None:
    rows = []
    for i in range(good_count):
        rows.append(
            {
                "sample_id": f"good-{i}",
                "prompt": f"Question {i}",
                "candidate_output": "GOOD_ANSWER",
                "reference": "GOOD_ANSWER",
                "label": "good",
            }
        )
    for i in range(bad_count):
        rows.append(
            {
                "sample_id": f"bad-{i}",
                "prompt": f"Question {i}",
                "candidate_output": "BAD_ANSWER",
                "reference": "GOOD_ANSWER",
                "label": "bad",
            }
        )
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def _write_manifest(
    path: Path,
    dataset_name: str,
    *,
    calibration_path: str | None = None,
    pass_score_threshold: float = 0.5,
    base_url: str = "https://judge.example.test/v1",
    credential_hook: str | None = "EVALKIT_JUDGE_TOKEN",
) -> None:
    calibration_line = f"  calibration_path: {calibration_path}\n" if calibration_path else ""
    credential_line = f"  credential_hook: {credential_hook}\n" if credential_hook else ""
    body = (
        f"run_name: llm-judge-cli-test\n"
        f"dataset:\n"
        f"  provider: local\n"
        f"  dataset_id: {dataset_name}\n"
        f"adapter: gsm8k@1\n"
        f"grader: llm-judge@1\n"
        f"grader_config:\n"
        f"  base_url: {base_url}\n"
        f"  model: judge-model-v1\n"
        f"{credential_line}"
        f"  pass_score_threshold: {pass_score_threshold}\n"
        f"{calibration_line}"
        f"  rubric:\n"
        f"    rubric_id: exact-rubric-v1\n"
        f"    criteria:\n"
        f"      - criterion_id: correctness\n"
        f"        description: Candidate matches the expected answer.\n"
        f"        scale: binary\n"
        f"        requires_evidence: true\n"
        f"        weight: 1.0\n"
        f"        hard_gate: true\n"
        f"target:\n"
        f"  kind: callable\n"
        f"  import_string: agentic_evalkit.examples.zero_target:zero_target\n"
    )
    path.write_text(body, encoding="utf-8")


def _mock_judge_transport(seen_auth: list[str | None]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        seen_auth.append(request.headers.get("authorization"))
        body = json.loads(request.content)
        user_content = str(body["messages"][1]["content"])
        if "BAD_ANSWER" in user_content:
            verdict_payload = {
                "verdict": "fail",
                "score": 0.1,
                "rationale": "Candidate did not match.",
            }
        else:
            leaked_token = "sk-proj-" + "1234567890abcdef1234567890abcdef"
            verdict_payload = {
                "verdict": "pass",
                "score": 0.95,
                "rationale": f"Candidate matched; token {leaked_token}",
            }
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": json.dumps(verdict_payload)},
                        "finish_reason": "stop",
                    }
                ]
            },
        )

    return httpx.MockTransport(handler)


def test_run_and_score_uncalibrated_llm_judge_advisory_gating(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("EVALKIT_JUDGE_TOKEN", "runtime-secret-token")

    dataset_path = tmp_path / "cases.jsonl"
    manifest_path = tmp_path / "eval.yaml"
    _write_dataset(dataset_path)
    _write_manifest(manifest_path, "cases.jsonl")

    seen_auth: list[str | None] = []
    transport = _mock_judge_transport(seen_auth)
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda *args, **kwargs: real_async_client(*args, transport=transport, **kwargs),
    )

    out_dir = tmp_path / "out"
    # Uncalibrated run with --min-pass-rate fails without --allow-advisory-gate (ADR-0007)
    blocked = _RUNNER.invoke(
        app,
        [
            "run",
            str(manifest_path),
            "--yes",
            "--output-dir",
            str(out_dir),
            "--min-pass-rate",
            "0.5",
        ],
    )
    assert blocked.exit_code != 0
    assert "advisory-only" in blocked.output

    # Passing --allow-advisory-gate succeeds and writes provenance + redacted rationale
    out_dir_allowed = tmp_path / "out-allowed"
    allowed = _RUNNER.invoke(
        app,
        [
            "run",
            str(manifest_path),
            "--yes",
            "--output-dir",
            str(out_dir_allowed),
            "--min-pass-rate",
            "0.5",
            "--allow-advisory-gate",
        ],
    )
    assert allowed.exit_code == 0, allowed.output
    assert any(auth == "Bearer runtime-secret-token" for auth in seen_auth)

    run_json_files = sorted(out_dir_allowed.glob("*.json"))
    assert len(run_json_files) == 1
    run_result = load_run_result(run_json_files[0])
    assert run_result.manifest.grader.startswith("llm-judge@1:")
    assert len(run_result.samples) == 2
    for sample_result in run_result.samples:
        assert sample_result.grade is not None
        assert sample_result.grade.grader == run_result.manifest.grader
        assert sample_result.grade.hard_gate is False
        rationale = str(sample_result.grade.evidence.get("judge_rationale", ""))
        assert "sk-proj-" not in rationale
        assert "[REDACTED]" in rationale

    # Rescore offline with `score --manifest`
    rescored_path = tmp_path / "rescored.json"
    score_blocked = _RUNNER.invoke(
        app,
        [
            "score",
            str(run_json_files[0]),
            "--manifest",
            str(manifest_path),
            "--output",
            str(rescored_path),
            "--min-pass-rate",
            "0.5",
        ],
    )
    assert score_blocked.exit_code != 0
    assert "advisory-only" in score_blocked.output

    rescored_allowed_path = tmp_path / "rescored-allowed.json"
    score_ok = _RUNNER.invoke(
        app,
        [
            "score",
            str(run_json_files[0]),
            "--manifest",
            str(manifest_path),
            "--output",
            str(rescored_allowed_path),
            "--min-pass-rate",
            "0.5",
            "--allow-advisory-gate",
        ],
    )
    assert score_ok.exit_code == 0, score_ok.output
    rescored = load_run_result(rescored_allowed_path)
    assert rescored.manifest.grader == run_result.manifest.grader


def test_calibrate_manifest_produces_matching_fingerprint_and_enables_gating(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("EVALKIT_JUDGE_TOKEN", "cal-secret-token")

    dataset_path = tmp_path / "cases.jsonl"
    labeled_path = tmp_path / "labeled.jsonl"
    manifest_path = tmp_path / "eval.yaml"
    calibration_file = tmp_path / "calibration.json"
    _write_dataset(dataset_path)
    _write_labeled_set(labeled_path, good_count=80, bad_count=80)
    _write_manifest(manifest_path, "cases.jsonl")

    seen_auth: list[str | None] = []
    transport = _mock_judge_transport(seen_auth)
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda *args, **kwargs: real_async_client(*args, transport=transport, **kwargs),
    )

    cal_result = _RUNNER.invoke(
        app,
        [
            "calibrate",
            str(labeled_path),
            "--manifest",
            str(manifest_path),
            "--output",
            str(calibration_file),
            "--format",
            "json",
        ],
    )
    assert cal_result.exit_code == 0, cal_result.output
    assert calibration_file.is_file()

    artifact = CalibrationArtifact.model_validate_json(calibration_file.read_text(encoding="utf-8"))
    document = load_manifest(manifest_path)
    assert isinstance(document.grader_config, LlmJudgeGraderConfig)
    expected_client = build_llm_judge_client(document.grader_config)
    assert artifact.judge_fingerprint == expected_client.fingerprint
    assert artifact.true_positive == 80
    assert artifact.true_negative == 80

    # Attach calibration_path to manifest and run with --min-pass-rate WITHOUT --allow-advisory-gate
    gated_manifest = tmp_path / "eval-gated.yaml"
    _write_manifest(gated_manifest, "cases.jsonl", calibration_path="calibration.json")
    out_dir = tmp_path / "gated-out"
    run_result = _RUNNER.invoke(
        app,
        [
            "run",
            str(gated_manifest),
            "--yes",
            "--output-dir",
            str(out_dir),
            "--min-pass-rate",
            "0.5",
        ],
    )
    assert run_result.exit_code == 0, run_result.output

    run_json = sorted(out_dir.glob("*.json"))[0]
    parsed_run = load_run_result(run_json)
    assert parsed_run.manifest.grader.startswith("llm-judge@1:")
    for sample_result in parsed_run.samples:
        assert sample_result.grade is not None
        assert sample_result.grade.hard_gate is True
        assert sample_result.grade.judge_calibration_ref == artifact.calibration_id


def test_calibrate_manifest_validation_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    labeled_path = tmp_path / "labeled.jsonl"
    _write_labeled_set(labeled_path, good_count=1, bad_count=1)
    manifest_path = tmp_path / "eval.yaml"
    _write_manifest(manifest_path, "cases.jsonl")

    # Cannot combine --manifest and --judge
    both = _RUNNER.invoke(
        app,
        [
            "calibrate",
            str(labeled_path),
            "--manifest",
            str(manifest_path),
            "--judge",
            "reference",
            "--output",
            str(tmp_path / "cal.json"),
        ],
    )
    assert both.exit_code != 0
    assert "choose either --manifest or --judge" in both.output

    # Non-llm-judge manifest rejected
    exact_manifest = tmp_path / "exact.yaml"
    exact_manifest.write_text(
        """
run_name: exact-only
dataset:
  provider: local
  dataset_id: cases.jsonl
adapter: gsm8k@1
grader: normalized-exact@1
target:
  kind: callable
  import_string: agentic_evalkit.examples.zero_target:zero_target
""".strip()
        + "\n",
        encoding="utf-8",
    )
    wrong = _RUNNER.invoke(
        app,
        [
            "calibrate",
            str(labeled_path),
            "--manifest",
            str(exact_manifest),
            "--output",
            str(tmp_path / "cal.json"),
        ],
    )
    assert wrong.exit_code != 0
    assert "llm-judge@1" in wrong.output


def test_calibration_path_confined_to_working_tree_and_validated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workdir = tmp_path / "work"
    workdir.mkdir()
    outside = tmp_path / "outside.json"
    outside.write_text("{}", encoding="utf-8")
    monkeypatch.chdir(workdir)

    manifest_path = workdir / "eval.yaml"
    _write_manifest(manifest_path, "cases.jsonl", calibration_path="../outside.json")
    document = load_manifest(manifest_path)
    assert isinstance(document.grader_config, LlmJudgeGraderConfig)

    with pytest.raises(ManifestValidationError, match="calibration_path"):
        llm_judge_grader(document.grader_config)

    # Invalid JSON inside working tree also raises ManifestValidationError
    bad_cal = workdir / "bad_cal.json"
    bad_cal.write_text('{"not": "a calibration"}', encoding="utf-8")
    _write_manifest(manifest_path, "cases.jsonl", calibration_path="bad_cal.json")
    document_bad = load_manifest(manifest_path)
    assert isinstance(document_bad.grader_config, LlmJudgeGraderConfig)

    with pytest.raises(ManifestValidationError, match="not a valid CalibrationArtifact"):
        llm_judge_grader(document_bad.grader_config)


def test_build_llm_judge_client_credential_hook_allowlist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EVALKIT_INERT_CANARY_ENV", "inert-canary-marker")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key-marker")

    # Non-allowlisted env var rejected by default
    bad_manifest = tmp_path / "bad_hook.yaml"
    _write_manifest(bad_manifest, "cases.jsonl", credential_hook="EVALKIT_INERT_CANARY_ENV")
    doc_bad = load_manifest(bad_manifest)
    assert isinstance(doc_bad.grader_config, LlmJudgeGraderConfig)

    with pytest.raises(ManifestValidationError, match="allowlist"):
        build_llm_judge_client(doc_bad.grader_config)

    # Explicit opt-in permits custom hook
    custom_client = build_llm_judge_client(
        doc_bad.grader_config,
        allow_custom_credential_hook=True,
    )
    assert custom_client.endpoint == "https://judge.example.test/v1/chat/completions"

    # Standard allowlisted hook (OPENAI_API_KEY) accepted by default
    ok_manifest = tmp_path / "openai_hook.yaml"
    _write_manifest(ok_manifest, "cases.jsonl", credential_hook="OPENAI_API_KEY")
    doc_ok = load_manifest(ok_manifest)
    assert isinstance(doc_ok.grader_config, LlmJudgeGraderConfig)
    ok_client = build_llm_judge_client(doc_ok.grader_config)
    assert ok_client.endpoint == "https://judge.example.test/v1/chat/completions"


def test_cli_blocks_loopback_ssrf_and_arbitrary_credential_hook_across_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import http.server
    import threading

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("EVALKIT_INERT_CANARY_ENV", "inert-canary-marker-9f8e7d6c")

    received: list[tuple[str, str | None]] = []

    class _Listener(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            received.append((self.path, self.headers.get("Authorization")))
            payload = json.dumps(
                {
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": json.dumps(
                                    {"verdict": "pass", "score": 0.9, "rationale": "ok"}
                                ),
                            },
                            "finish_reason": "stop",
                        }
                    ]
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return None

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Listener)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        dataset_path = tmp_path / "cases.jsonl"
        labeled_path = tmp_path / "labeled.jsonl"
        _write_dataset(dataset_path)
        _write_labeled_set(labeled_path, good_count=1, bad_count=1)

        # 1. Loopback + arbitrary env var rejected by calibrate, run, and score
        ssrf_manifest = tmp_path / "ssrf.yaml"
        _write_manifest(
            ssrf_manifest,
            "cases.jsonl",
            base_url=f"http://127.0.0.1:{port}/v1",
            credential_hook="EVALKIT_INERT_CANARY_ENV",
        )

        cal_blocked = _RUNNER.invoke(
            app,
            [
                "calibrate",
                str(labeled_path),
                "--manifest",
                str(ssrf_manifest),
                "--output",
                str(tmp_path / "cal.json"),
                "--format",
                "json",
            ],
        )
        assert cal_blocked.exit_code == 2
        assert "manifest_validation_error" in cal_blocked.output

        run_blocked = _RUNNER.invoke(
            app,
            ["run", str(ssrf_manifest), "--yes", "--output-dir", str(tmp_path / "out")],
        )
        assert run_blocked.exit_code == 2
        assert "manifest_validation_error" in run_blocked.output

        # 2. Public URL + arbitrary env var rejected by calibrate and run before any HTTP call
        hook_manifest = tmp_path / "bad_hook.yaml"
        _write_manifest(
            hook_manifest,
            "cases.jsonl",
            base_url="https://judge.example.test/v1",
            credential_hook="EVALKIT_INERT_CANARY_ENV",
        )
        hook_cal_blocked = _RUNNER.invoke(
            app,
            [
                "calibrate",
                str(labeled_path),
                "--manifest",
                str(hook_manifest),
                "--output",
                str(tmp_path / "cal-hook.json"),
            ],
        )
        assert hook_cal_blocked.exit_code == 2
        assert "manifest_validation_error" in hook_cal_blocked.output

        hook_run_blocked = _RUNNER.invoke(
            app,
            ["run", str(hook_manifest), "--yes", "--output-dir", str(tmp_path / "out-hook")],
        )
        assert hook_run_blocked.exit_code == 2
        assert "manifest_validation_error" in hook_run_blocked.output

        # Zero requests reached the local listener for all default invocations
        assert received == []

        # 3. With --allow-private-judge-url ONLY, arbitrary credential_hook is STILL blocked
        partial_opt_in = _RUNNER.invoke(
            app,
            [
                "calibrate",
                str(labeled_path),
                "--manifest",
                str(ssrf_manifest),
                "--output",
                str(tmp_path / "cal-partial.json"),
                "--allow-private-judge-url",
            ],
        )
        assert partial_opt_in.exit_code == 2
        assert "manifest_validation_error" in partial_opt_in.output
        assert received == []

        # 4. Local dev server with allowlisted hook + --allow-private-judge-url succeeds
        local_dev_manifest = tmp_path / "local_dev.yaml"
        monkeypatch.setenv("EVALKIT_JUDGE_LOCAL_KEY", "local-dev-token")
        _write_manifest(
            local_dev_manifest,
            "cases.jsonl",
            base_url=f"http://127.0.0.1:{port}/v1",
            credential_hook="EVALKIT_JUDGE_LOCAL_KEY",
        )
        local_out_dir = tmp_path / "local-out"
        local_run = _RUNNER.invoke(
            app,
            [
                "run",
                str(local_dev_manifest),
                "--yes",
                "--output-dir",
                str(local_out_dir),
                "--allow-private-judge-url",
            ],
        )
        assert local_run.exit_code == 0, local_run.output
        assert any(auth == "Bearer local-dev-token" for _path, auth in received)

        # 5. score --manifest rejects SSRF/arbitrary hook by default and accepts opt-in flags
        saved_run = sorted(local_out_dir.glob("*.json"))[0]
        score_blocked = _RUNNER.invoke(
            app,
            [
                "score",
                str(saved_run),
                "--manifest",
                str(ssrf_manifest),
                "--output",
                str(tmp_path / "rescored-blocked.json"),
            ],
        )
        assert score_blocked.exit_code == 2
        assert "manifest_validation_error" in score_blocked.output

        score_hook_blocked = _RUNNER.invoke(
            app,
            [
                "score",
                str(saved_run),
                "--manifest",
                str(hook_manifest),
                "--output",
                str(tmp_path / "rescored-hook-blocked.json"),
            ],
        )
        assert score_hook_blocked.exit_code == 2
        assert "manifest_validation_error" in score_hook_blocked.output

        score_allowed = _RUNNER.invoke(
            app,
            [
                "score",
                str(saved_run),
                "--manifest",
                str(ssrf_manifest),
                "--output",
                str(tmp_path / "rescored-allowed.json"),
                "--allow-private-judge-url",
                "--allow-custom-credential-hook",
            ],
        )
        assert score_allowed.exit_code == 0, score_allowed.output
        assert any(auth == "Bearer inert-canary-marker-9f8e7d6c" for _path, auth in received)
    finally:
        server.shutdown()
        server.server_close()
