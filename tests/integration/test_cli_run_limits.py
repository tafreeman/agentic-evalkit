"""Integration tests for CLI run-level limits, manifest overrides, and checkpoint resume."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import pytest
from typer.testing import CliRunner

from agentic_evalkit.cli import app
from agentic_evalkit.cli import runs as cli_runs
from agentic_evalkit.cli.app import ExitCode
from agentic_evalkit.cli.reports import load_run_result
from agentic_evalkit.datasets.catalog import DatasetCatalog
from agentic_evalkit.datasets.local import LocalDatasetProvider
from agentic_evalkit.manifest import CallableTargetConfig, ManifestDocument, dump_manifest
from agentic_evalkit.models import (
    DatasetRef,
    DatasetSelection,
    EvalRunManifest,
    EvalSample,
    ExecutionStatus,
    NormalizedExecutionResult,
    RunLimitKind,
    RunLimits,
    SamplingPolicy,
)

if TYPE_CHECKING:
    from pathlib import Path

runner = CliRunner()


def _target_pass(payload: dict[str, object]) -> dict[str, object]:
    question = str(payload.get("question", ""))
    if "1+1" in question:
        return {"answer": "2"}
    if "2+2" in question:
        return {"answer": "4"}
    if "3+3" in question:
        return {"answer": "6"}
    return {"answer": "8"}


def _target_error(payload: dict[str, object]) -> dict[str, object]:
    del payload
    raise RuntimeError("simulated endpoint failure")


class _MeteredTarget:
    """ExecutionTarget that emits deterministic cost_usd and token counts."""

    def __init__(self, *, cost_usd: float = 2.5, tokens: int = 50) -> None:
        self._cost_usd = cost_usd
        self._tokens = tokens
        self.calls: list[str] = []

    async def execute(
        self, sample: EvalSample, *, attempt: int, timeout_seconds: float | None
    ) -> NormalizedExecutionResult:
        del timeout_seconds
        self.calls.append(sample.sample_id)
        now = datetime.now(UTC)
        return NormalizedExecutionResult(
            sample_id=sample.sample_id,
            attempt=attempt,
            output={"answer": sample.reference},
            cost_usd=self._cost_usd,
            input_tokens=self._tokens,
            output_tokens=self._tokens,
            status=ExecutionStatus.COMPLETED,
            started_at=now,
            finished_at=now,
        )


def _local_catalog(tmp_path: Path) -> DatasetCatalog:
    provider = LocalDatasetProvider(allowed_roots=(tmp_path,))
    return DatasetCatalog(providers={"local": provider}, builtin_provider_names=())


def _write_manifest(
    tmp_path: Path,
    *,
    target_import: str,
    limits: RunLimits | None = None,
) -> Path:
    dataset_path = tmp_path / "gsm8k_local.jsonl"
    dataset_path.write_text(
        '{"question":"1+1?","answer":"work\\n#### 2"}\n'
        '{"question":"2+2?","answer":"work\\n#### 4"}\n'
        '{"question":"3+3?","answer":"work\\n#### 6"}\n'
        '{"question":"4+4?","answer":"work\\n#### 8"}\n',
        encoding="utf-8",
    )
    manifest = EvalRunManifest(
        run_name="cli-limits-test",
        dataset_ref=DatasetRef(provider="local", dataset_id=str(dataset_path)),
        adapter="gsm8k@1",
        grader="normalized-exact@1",
        target_name="cli-target",
        selection=DatasetSelection(offset=0, limit=4),
        sampling=SamplingPolicy(attempts=1),
        attempts=1,
        timeout_seconds=30.0,
        concurrency=1,
    )
    doc = ManifestDocument(
        manifest=manifest,
        target=CallableTargetConfig(import_string=target_import),
        limits=limits,
    )
    manifest_path = tmp_path / "manifest.yaml"
    manifest_path.write_text(dump_manifest(doc), encoding="utf-8")
    return manifest_path


@pytest.mark.parametrize(
    "flag_args",
    [
        ["--cost-limit", "0"],
        ["--cost-limit", "-2.5"],
        ["--token-limit", "0"],
        ["--token-limit", "-10"],
        ["--time-limit", "0"],
        ["--time-limit", "-1.0"],
        ["--fail-on-error", "0"],
        ["--fail-on-error", "-3"],
        ["--fail-on-error", "0.0"],
        ["--fail-on-error", "1.5"],
        ["--fail-on-error", "not-a-number"],
    ],
)
def test_invalid_cli_limit_flags_exit_invalid_input(tmp_path: Path, flag_args: list[str]) -> None:
    manifest_path = _write_manifest(tmp_path, target_import=f"{__name__}:_target_pass")
    result = runner.invoke(
        app,
        ["run", str(manifest_path), "--yes", *flag_args],
    )
    assert result.exit_code == int(ExitCode.INVALID_INPUT)


def test_cli_fail_on_error_halts_writes_report_and_skips_quality_gates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest_path = _write_manifest(tmp_path, target_import=f"{__name__}:_target_error")
    output_dir = tmp_path / "out"
    monkeypatch.setattr(
        cli_runs, "build_catalog", lambda *, offline=False: _local_catalog(tmp_path)
    )

    result = runner.invoke(
        app,
        [
            "run",
            str(manifest_path),
            "--yes",
            "--output-dir",
            str(output_dir),
            "--fail-on-error",
            "2",
            "--min-pass-rate",
            "0.9",
        ],
    )
    assert result.exit_code == int(ExitCode.INFRASTRUCTURE_ERROR)
    assert "halted: limit=error_count threshold=2 observed=2 skipped_attempts=2" in result.output
    # Quality gates must not run on a halted partial run.
    assert "gate:" not in result.output

    reports = list(output_dir.glob("*.json"))
    assert len(reports) == 1
    payload = json.loads(reports[0].read_text(encoding="utf-8"))
    assert payload["halt_reason"]["limit_kind"] == "error_count"
    assert payload["halt_reason"]["threshold"] == 2
    assert payload["halt_reason"]["observed"] == 2
    assert payload["halt_reason"]["skipped_attempts"] == 2
    assert payload["summary"]["total"] == 2
    assert payload["summary"]["errors"] == 2

    loaded = load_run_result(reports[0])
    assert loaded.halt_reason is not None
    assert loaded.halt_reason.limit_kind is RunLimitKind.ERROR_COUNT
    assert loaded.halt_reason.skipped_attempts == 2


def test_cli_cost_limit_overrides_manifest_and_resumes_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest_path = _write_manifest(
        tmp_path,
        target_import=f"{__name__}:_target_pass",
        limits=RunLimits(cost_limit_usd=100.0),
    )
    output_dir = tmp_path / "out"
    ckpt_dir = tmp_path / "ckpt"
    monkeypatch.setattr(
        cli_runs, "build_catalog", lambda *, offline=False: _local_catalog(tmp_path)
    )

    metered_first = _MeteredTarget(cost_usd=2.5)
    monkeypatch.setattr(cli_runs, "_build_target", lambda _cfg, **_kwargs: metered_first)

    # CLI --cost-limit 5.0 overrides manifest cost_limit_usd=100.0.
    first = runner.invoke(
        app,
        [
            "run",
            str(manifest_path),
            "--yes",
            "--output-dir",
            str(output_dir),
            "--checkpoint-dir",
            str(ckpt_dir),
            "--cost-limit",
            "5.0",
        ],
    )
    assert first.exit_code == int(ExitCode.INFRASTRUCTURE_ERROR)
    assert "halted: limit=cost threshold=5.0 observed=5.0 skipped_attempts=2" in first.output
    assert "--retry-errors" not in first.output
    assert len(metered_first.calls) == 2

    # Resume with higher --cost-limit 15.0 without --retry-interrupted.
    metered_second = _MeteredTarget(cost_usd=2.5)
    monkeypatch.setattr(cli_runs, "_build_target", lambda _cfg, **_kwargs: metered_second)
    resumed = runner.invoke(
        app,
        [
            "run",
            str(manifest_path),
            "--yes",
            "--output-dir",
            str(output_dir),
            "--checkpoint-dir",
            str(ckpt_dir),
            "--resume",
            "--cost-limit",
            "15.0",
        ],
    )
    assert resumed.exit_code == int(ExitCode.SUCCESS)
    assert "halted:" not in resumed.output
    assert len(metered_second.calls) == 2


class _FlakyMixedTarget:
    """Returns pass, fail, error, timeout on first run, then passes retried samples."""

    def __init__(self, *, fail_transient: bool) -> None:
        self._fail_transient = fail_transient
        self.calls: list[str] = []

    async def execute(
        self, sample: EvalSample, *, attempt: int, timeout_seconds: float | None
    ) -> NormalizedExecutionResult:
        del timeout_seconds
        self.calls.append(sample.sample_id)
        now = datetime.now(UTC)
        question = str(sample.input.get("question", ""))
        if "2+2" in question:
            return NormalizedExecutionResult(
                sample_id=sample.sample_id,
                attempt=attempt,
                output={"answer": "wrong"},
                status=ExecutionStatus.COMPLETED,
                started_at=now,
                finished_at=now,
            )
        if self._fail_transient and "3+3" in question:
            return NormalizedExecutionResult(
                sample_id=sample.sample_id,
                attempt=attempt,
                status=ExecutionStatus.ERROR,
                error={"message": "transient 503"},
                started_at=now,
                finished_at=now,
            )
        if self._fail_transient and "4+4" in question:
            return NormalizedExecutionResult(
                sample_id=sample.sample_id,
                attempt=attempt,
                status=ExecutionStatus.TIMEOUT,
                error={"message": "timed out"},
                started_at=now,
                finished_at=now,
            )
        return NormalizedExecutionResult(
            sample_id=sample.sample_id,
            attempt=attempt,
            output={"answer": sample.reference},
            status=ExecutionStatus.COMPLETED,
            started_at=now,
            finished_at=now,
        )


def test_cli_retry_errors_hint_recovery_and_quality_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest_path = _write_manifest(tmp_path, target_import=f"{__name__}:_target_pass")
    output_dir = tmp_path / "out"
    ckpt_dir = tmp_path / "ckpt"
    monkeypatch.setattr(
        cli_runs, "build_catalog", lambda *, offline=False: _local_catalog(tmp_path)
    )

    first_target = _FlakyMixedTarget(fail_transient=True)
    monkeypatch.setattr(cli_runs, "_build_target", lambda _cfg, **_kwargs: first_target)
    first = runner.invoke(
        app,
        [
            "run",
            str(manifest_path),
            "--yes",
            "--output-dir",
            str(output_dir),
            "--checkpoint-dir",
            str(ckpt_dir),
        ],
    )
    assert first.exit_code == int(ExitCode.INFRASTRUCTURE_ERROR)
    assert "--resume --retry-errors" in first.output
    assert len(first_target.calls) == 4

    # Resume with --retry-errors re-runs only the 2 errored/timed-out samples and exits 0.
    second_target = _FlakyMixedTarget(fail_transient=False)
    monkeypatch.setattr(cli_runs, "_build_target", lambda _cfg, **_kwargs: second_target)
    resumed = runner.invoke(
        app,
        [
            "run",
            str(manifest_path),
            "--yes",
            "--output-dir",
            str(output_dir),
            "--checkpoint-dir",
            str(ckpt_dir),
            "--resume",
            "--retry-errors",
        ],
    )
    assert resumed.exit_code == int(ExitCode.SUCCESS), resumed.output
    assert len(second_target.calls) == 2

    # With a quality gate that fails due to the preserved failing sample, exits with code 6.
    third_target = _FlakyMixedTarget(fail_transient=False)
    monkeypatch.setattr(cli_runs, "_build_target", lambda _cfg, **_kwargs: third_target)
    gated = runner.invoke(
        app,
        [
            "run",
            str(manifest_path),
            "--yes",
            "--output-dir",
            str(output_dir),
            "--checkpoint-dir",
            str(ckpt_dir),
            "--resume",
            "--retry-errors",
            "--min-pass-rate",
            "1.0",
        ],
    )
    assert gated.exit_code == int(ExitCode.QUALITY_GATE_FAILED), gated.output
    assert third_target.calls == []
