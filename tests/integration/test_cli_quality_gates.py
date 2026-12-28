"""Integration tests for opt-in CLI quality gates and JUnit XML reporting."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import pytest
from typer.testing import CliRunner

from agentic_evalkit.cli import app
from agentic_evalkit.cli import runs as cli_runs
from agentic_evalkit.cli.app import ExitCode
from agentic_evalkit.datasets.catalog import DatasetCatalog
from agentic_evalkit.datasets.local import LocalDatasetProvider
from agentic_evalkit.manifest import CallableTargetConfig, ManifestDocument, dump_manifest
from agentic_evalkit.models import (
    DatasetRef,
    DatasetSelection,
    EvalRunManifest,
    EvalRunResult,
    EvalSample,
    ExecutionStatus,
    GradeResult,
    GradeStatus,
    NormalizedExecutionResult,
    ResolvedDataset,
    RunSummary,
    SampleResult,
    SamplingPolicy,
)
from agentic_evalkit.reporters.json import JsonReporter

if TYPE_CHECKING:
    from pathlib import Path

runner = CliRunner()

_STARTED_AT = datetime(2026, 7, 3, 12, 0, 0, tzinfo=UTC)
_FINISHED_AT = datetime(2026, 7, 3, 12, 5, 0, tzinfo=UTC)


def _target_all_pass(payload: dict[str, object]) -> dict[str, object]:
    question = str(payload.get("question", ""))
    if "2+2" in question:
        return {"answer": "4"}
    return {"answer": "6"}


def _target_half_pass(payload: dict[str, object]) -> dict[str, object]:
    question = str(payload.get("question", ""))
    if "2+2" in question:
        return {"answer": "4"}
    return {"answer": "999"}


def _target_with_secret_fail(payload: dict[str, object]) -> dict[str, object]:
    del payload
    return {"answer": "sk-proj-abcdefghijklmnopqrstuvwxyz123456"}


def _target_raises_error(payload: dict[str, object]) -> dict[str, object]:
    del payload
    raise RuntimeError("simulated target failure")


def _local_catalog(tmp_path: Path) -> DatasetCatalog:
    provider = LocalDatasetProvider(allowed_roots=(tmp_path,))
    return DatasetCatalog(providers={"local": provider}, builtin_provider_names=())


def _write_manifest(
    tmp_path: Path,
    *,
    target_import: str,
    grader: str = "normalized-exact@1",
    rows: str | None = None,
) -> Path:
    dataset_path = tmp_path / "gsm8k_local.jsonl"
    dataset_path.write_text(
        rows
        if rows is not None
        else (
            '{"question":"2+2?","answer":"work\\n#### 4"}\n'
            '{"question":"3+3?","answer":"work\\n#### 6"}\n'
        ),
        encoding="utf-8",
    )
    manifest = EvalRunManifest(
        run_name="quality-gate-test",
        dataset_ref=DatasetRef(provider="local", dataset_id=str(dataset_path)),
        adapter="gsm8k@1",
        grader=grader,
        target_name="cli-target",
        selection=DatasetSelection(offset=0, limit=2),
        sampling=SamplingPolicy(attempts=1),
        attempts=1,
        timeout_seconds=30.0,
        concurrency=1,
    )
    document = ManifestDocument(
        manifest=manifest,
        target=CallableTargetConfig(import_string=target_import),
    )
    manifest_path = tmp_path / "eval.yaml"
    manifest_path.write_text(dump_manifest(document), encoding="utf-8")
    return manifest_path


def _sample_result(
    sample_id: str,
    *,
    passed: bool,
    secret_evidence: str | None = None,
) -> SampleResult:
    evidence: dict[str, object] = {"expected": "42", "actual": "42" if passed else "0"}
    if secret_evidence is not None:
        evidence["api_key"] = secret_evidence
        evidence["reason"] = f"failed with {secret_evidence}"
    return SampleResult(
        sample=EvalSample(
            sample_id=sample_id,
            input={"question": f"q-{sample_id}"},
            reference="42",
            source_digest=f"sha256:{sample_id}",
            adapter="gsm8k@1",
        ),
        execution=NormalizedExecutionResult(
            sample_id=sample_id,
            attempt=1,
            output={"answer": "42" if passed else "0"},
            status=ExecutionStatus.COMPLETED,
            started_at=_STARTED_AT,
            finished_at=_FINISHED_AT,
        ),
        grade=GradeResult(
            sample_id=sample_id,
            grader="normalized-exact@1",
            grader_type="exact_match",
            status=GradeStatus.PASS if passed else GradeStatus.FAIL,
            score=1.0 if passed else 0.0,
            evidence=evidence,
            created_at=_FINISHED_AT,
        ),
    )


def _run_result(
    *,
    run_id: str,
    passed_flags: tuple[bool, ...],
    dataset_revision: str = "rev-abc",
    secret_evidence: str | None = None,
) -> EvalRunResult:
    samples = tuple(
        _sample_result(
            f"gsm8k:{idx}",
            passed=flag,
            secret_evidence=secret_evidence if not flag else None,
        )
        for idx, flag in enumerate(passed_flags)
    )
    passed = sum(passed_flags)
    return EvalRunResult(
        run_id=run_id,
        manifest=EvalRunManifest(
            run_name=f"{run_id}-fixture",
            dataset_ref=DatasetRef(
                provider="huggingface", dataset_id="openai/gsm8k", config="main", split="test"
            ),
            adapter="gsm8k@1",
            grader="normalized-exact@1",
            target_name="cli-target",
            sampling=SamplingPolicy(seed=7, temperature=0.0, attempts=1),
            attempts=1,
        ),
        resolved_dataset=ResolvedDataset(
            dataset_id="openai/gsm8k",
            revision=dataset_revision,
            config="main",
            split="test",
        ),
        samples=samples,
        summary=RunSummary(total=len(samples), passed=passed, failed=len(samples) - passed),
        started_at=_STARTED_AT,
        finished_at=_FINISHED_AT,
    )


def _write_run_json(tmp_path: Path, name: str, run: EvalRunResult) -> Path:
    path = tmp_path / f"{name}.json"
    JsonReporter().write(run, path, generated_at="2026-07-03T12:05:00+00:00")
    return path


# --- run quality gates ------------------------------------------------------


def test_run_min_pass_rate_passes_and_fails_with_exit_6(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli_runs, "build_catalog", lambda *, offline: _local_catalog(tmp_path))
    manifest_path = _write_manifest(tmp_path, target_import=f"{__name__}:_target_half_pass")
    output_dir = tmp_path / "out"

    # 1/2 = 0.50 >= 0.50 -> exit 0
    ok = runner.invoke(
        app,
        [
            "run",
            str(manifest_path),
            "--output-dir",
            str(output_dir),
            "--yes",
            "--min-pass-rate",
            "0.5",
        ],
    )
    assert ok.exit_code == ExitCode.SUCCESS, ok.stdout
    assert "gate: PASS" in ok.stdout
    assert "0.5000" in ok.stdout

    # 1/2 = 0.50 < 0.85 -> exit 6
    breach = runner.invoke(
        app,
        [
            "run",
            str(manifest_path),
            "--output-dir",
            str(output_dir),
            "--yes",
            "--min-pass-rate",
            "0.85",
        ],
    )
    assert breach.exit_code == ExitCode.QUALITY_GATE_FAILED, breach.stdout
    assert "gate: FAIL" in breach.stdout
    assert "0.8500" in breach.stdout


def test_run_max_failures_passes_and_fails_with_exit_6(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli_runs, "build_catalog", lambda *, offline: _local_catalog(tmp_path))
    manifest_path = _write_manifest(tmp_path, target_import=f"{__name__}:_target_half_pass")
    output_dir = tmp_path / "out"

    ok = runner.invoke(
        app,
        [
            "run",
            str(manifest_path),
            "--output-dir",
            str(output_dir),
            "--yes",
            "--max-failures",
            "1",
        ],
    )
    assert ok.exit_code == ExitCode.SUCCESS, ok.stdout
    assert "gate: PASS" in ok.stdout

    breach = runner.invoke(
        app,
        [
            "run",
            str(manifest_path),
            "--output-dir",
            str(output_dir),
            "--yes",
            "--max-failures",
            "0",
        ],
    )
    assert breach.exit_code == ExitCode.QUALITY_GATE_FAILED, breach.stdout
    assert "gate: FAIL" in breach.stdout


def test_run_without_gate_flags_preserves_exit_0_on_task_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli_runs, "build_catalog", lambda *, offline: _local_catalog(tmp_path))
    manifest_path = _write_manifest(tmp_path, target_import=f"{__name__}:_target_half_pass")
    result = runner.invoke(
        app,
        ["run", str(manifest_path), "--output-dir", str(tmp_path / "out"), "--yes"],
    )
    assert result.exit_code == ExitCode.SUCCESS, result.stdout
    assert "gate:" not in result.stdout


def test_run_operational_errors_exit_5_ahead_of_quality_gate_exit_6(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli_runs, "build_catalog", lambda *, offline: _local_catalog(tmp_path))
    manifest_path = _write_manifest(tmp_path, target_import=f"{__name__}:_target_raises_error")
    result = runner.invoke(
        app,
        [
            "run",
            str(manifest_path),
            "--output-dir",
            str(tmp_path / "out"),
            "--yes",
            "--min-pass-rate",
            "0.9",
        ],
    )
    assert result.exit_code == ExitCode.INFRASTRUCTURE_ERROR, result.stdout


@pytest.mark.parametrize(
    "flag_args",
    [
        ["--min-pass-rate", "1.5"],
        ["--min-pass-rate", "-0.1"],
        ["--min-pass-rate", "nan"],
        ["--max-failures", "-1"],
    ],
)
def test_run_invalid_gate_flags_exit_2_before_executing_samples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flag_args: list[str]
) -> None:
    executed = False

    def _fail_if_called(*, offline: bool) -> DatasetCatalog:
        nonlocal executed
        executed = True
        raise AssertionError("catalog should not be built on invalid gate input")

    monkeypatch.setattr(cli_runs, "build_catalog", _fail_if_called)
    manifest_path = _write_manifest(tmp_path, target_import=f"{__name__}:_target_all_pass")
    result = runner.invoke(app, ["run", str(manifest_path), "--yes", *flag_args])
    assert result.exit_code == ExitCode.INVALID_INPUT, result.stdout
    assert not executed


def test_run_refuses_hard_gating_on_advisory_only_judge_unless_opted_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli_runs, "build_catalog", lambda *, offline: _local_catalog(tmp_path))
    manifest_path = _write_manifest(
        tmp_path,
        target_import=f"{__name__}:_target_all_pass",
        grader="judge-reference@1",
    )
    output_dir = tmp_path / "out"

    refused = runner.invoke(
        app,
        [
            "run",
            str(manifest_path),
            "--output-dir",
            str(output_dir),
            "--yes",
            "--min-pass-rate",
            "0.5",
        ],
    )
    assert refused.exit_code == ExitCode.INVALID_INPUT, refused.stdout
    assert "advisory" in refused.stdout.lower()

    allowed = runner.invoke(
        app,
        [
            "run",
            str(manifest_path),
            "--output-dir",
            str(output_dir),
            "--yes",
            "--min-pass-rate",
            "0.5",
            "--allow-advisory-gate",
        ],
    )
    assert allowed.exit_code in (ExitCode.SUCCESS, ExitCode.QUALITY_GATE_FAILED), allowed.stdout
    assert "gate:" in allowed.stdout


def test_evaluate_run_gates_uses_definitive_outcomes_only() -> None:
    samples = (
        _sample_result("s0", passed=True),
        SampleResult(
            sample=EvalSample(
                sample_id="s1",
                input={"question": "q"},
                reference=None,
                source_digest="sha256:s1",
                adapter="gsm8k@1",
            ),
            execution=NormalizedExecutionResult(
                sample_id="s1",
                attempt=1,
                output={"answer": "x"},
                status=ExecutionStatus.COMPLETED,
                started_at=_STARTED_AT,
                finished_at=_FINISHED_AT,
            ),
            grade=GradeResult(
                sample_id="s1",
                grader="normalized-exact@1",
                grader_type="exact_match",
                status=GradeStatus.ABSTAIN,
                score=None,
                created_at=_FINISHED_AT,
            ),
        ),
        SampleResult(
            sample=EvalSample(
                sample_id="s2",
                input={"question": "q"},
                reference="42",
                source_digest="sha256:s2",
                adapter="gsm8k@1",
            ),
            execution=NormalizedExecutionResult(
                sample_id="s2",
                attempt=1,
                output=None,
                status=ExecutionStatus.CANCELLED,
                started_at=_STARTED_AT,
                finished_at=_FINISHED_AT,
            ),
            grade=None,
        ),
    )
    run = EvalRunResult(
        run_id="run-definitive",
        manifest=EvalRunManifest(
            run_name="definitive",
            dataset_ref=DatasetRef(provider="local", dataset_id="x"),
            adapter="gsm8k@1",
            grader="normalized-exact@1",
            target_name="t",
        ),
        resolved_dataset=ResolvedDataset(dataset_id="x", revision="r1"),
        samples=samples,
        summary=RunSummary(total=3, passed=1, abstained=1, cancelled=1),
        started_at=_STARTED_AT,
        finished_at=_FINISHED_AT,
    )
    # 1 passed out of 1 definitive outcome = 1.0 (not 1/3)
    passed, verdicts = cli_runs._evaluate_run_gates(run, min_pass_rate=1.0, max_failures=0)
    assert passed is True
    assert any("1.0000 (1/1 definitive)" in v for v in verdicts)


def test_run_junit_output_writes_redacted_xml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli_runs, "build_catalog", lambda *, offline: _local_catalog(tmp_path))
    manifest_path = _write_manifest(tmp_path, target_import=f"{__name__}:_target_with_secret_fail")
    junit_path = tmp_path / "junit" / "results.xml"
    result = runner.invoke(
        app,
        [
            "run",
            str(manifest_path),
            "--output-dir",
            str(tmp_path / "out"),
            "--junit-output",
            str(junit_path),
            "--yes",
            "--min-pass-rate",
            "0.5",
        ],
    )
    assert result.exit_code == ExitCode.QUALITY_GATE_FAILED, result.stdout
    assert junit_path.exists()
    content = junit_path.read_text(encoding="utf-8")
    assert "sk-proj-abcdefghijklmnopqrstuvwxyz123456" not in content
    root = ET.fromstring(content)  # noqa: S314 - parsing test XML
    assert root.attrib["tests"] == "2"
    assert root.attrib["failures"] == "2"


# --- compare regression gates -----------------------------------------------


def test_compare_max_regression_ci_and_point_modes(tmp_path: Path) -> None:
    # Baseline: 10/10 pass; Candidate: 0/10 pass -> estimate = -1.0, upper = -1.0
    baseline = _write_run_json(
        tmp_path, "baseline", _run_result(run_id="base", passed_flags=(True,) * 10)
    )
    regressed = _write_run_json(
        tmp_path, "regressed", _run_result(run_id="cand", passed_flags=(False,) * 10)
    )
    same = _write_run_json(tmp_path, "same", _run_result(run_id="same", passed_flags=(True,) * 10))

    # Without gate flag -> exit 0 even on 100% regression
    no_gate = runner.invoke(app, ["compare", str(baseline), str(regressed), "--seed", "0"])
    assert no_gate.exit_code == ExitCode.SUCCESS, no_gate.stdout
    assert "gate:" not in no_gate.stdout

    # Default ci mode: fails with exit 6
    ci_fail = runner.invoke(
        app,
        ["compare", str(baseline), str(regressed), "--seed", "0", "--max-regression", "0.05"],
    )
    assert ci_fail.exit_code == ExitCode.QUALITY_GATE_FAILED, ci_fail.stdout
    assert "gate: FAIL" in ci_fail.stdout
    assert "mode=ci" in ci_fail.stdout

    # Point mode: fails with exit 6
    point_fail = runner.invoke(
        app,
        [
            "compare",
            str(baseline),
            str(regressed),
            "--seed",
            "0",
            "--max-regression",
            "0.05",
            "--gate-mode",
            "point",
        ],
    )
    assert point_fail.exit_code == ExitCode.QUALITY_GATE_FAILED, point_fail.stdout
    assert "gate: FAIL" in point_fail.stdout
    assert "mode=point" in point_fail.stdout

    # Passing comparison: exit 0
    ci_pass = runner.invoke(
        app,
        ["compare", str(baseline), str(same), "--seed", "0", "--max-regression", "0.05"],
    )
    assert ci_pass.exit_code == ExitCode.SUCCESS, ci_pass.stdout
    assert "gate: PASS" in ci_pass.stdout

    # JSON format stays valid JSON and exits 6 on failure
    json_fail = runner.invoke(
        app,
        [
            "compare",
            str(baseline),
            str(regressed),
            "--seed",
            "0",
            "--max-regression",
            "0.05",
            "--format",
            "json",
        ],
    )
    assert json_fail.exit_code == ExitCode.QUALITY_GATE_FAILED, json_fail.stdout
    payload = json.loads(json_fail.stdout)
    assert payload["gate"]["passed"] is False
    assert payload["gate"]["mode"] == "ci"


def test_compare_invalid_gate_options_and_incompatible_runs_exit_2(tmp_path: Path) -> None:
    left = _write_run_json(
        tmp_path, "left", _run_result(run_id="l", passed_flags=(True, True), dataset_revision="r1")
    )
    right_incompat = _write_run_json(
        tmp_path,
        "right_incompat",
        _run_result(run_id="r", passed_flags=(False, False), dataset_revision="r2"),
    )

    incompat = runner.invoke(
        app, ["compare", str(left), str(right_incompat), "--max-regression", "0.05"]
    )
    assert incompat.exit_code == ExitCode.INVALID_INPUT, incompat.stdout

    neg = runner.invoke(app, ["compare", str(left), str(left), "--max-regression", "-0.1"])
    assert neg.exit_code == ExitCode.INVALID_INPUT, neg.stdout

    bad_mode = runner.invoke(
        app, ["compare", str(left), str(left), "--max-regression", "0.05", "--gate-mode", "bogus"]
    )
    assert bad_mode.exit_code == ExitCode.INVALID_INPUT, bad_mode.stdout


# --- report --format junit --------------------------------------------------


def test_report_command_junit_format_default_suffix_and_redaction(tmp_path: Path) -> None:
    secret = "sk-proj-9999999999secretvalue123456"
    run_path = _write_run_json(
        tmp_path,
        "saved_run",
        _run_result(run_id="saved", passed_flags=(True, False), secret_evidence=secret),
    )

    result = runner.invoke(app, ["report", str(run_path), "--format", "junit"])
    assert result.exit_code == ExitCode.SUCCESS, result.stdout

    default_xml = run_path.with_suffix(".xml")
    assert default_xml.exists()
    content = default_xml.read_text(encoding="utf-8")
    assert secret not in content
    root = ET.fromstring(content)  # noqa: S314 - parsing test XML
    assert root.attrib["tests"] == "2"
    assert root.attrib["failures"] == "1"
