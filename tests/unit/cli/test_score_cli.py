"""CLI tests for `agentic-evalkit score` offline rescoring."""

from __future__ import annotations

import ast
import json
import textwrap
from datetime import UTC, datetime
from pathlib import Path

from typer.testing import CliRunner

from agentic_evalkit.artifacts import ArtifactStore
from agentic_evalkit.cli import app
from agentic_evalkit.cli.app import ExitCode
from agentic_evalkit.cli.reports import load_run_result
from agentic_evalkit.models import (
    OUTPUT_REF_KEY,
    OUTPUT_SPILL_ERROR_KEY,
    DatasetRef,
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
)
from agentic_evalkit.models.execution import OUTPUT_SPILL_FAILED_CODE
from agentic_evalkit.reporters import JsonReporter
from agentic_evalkit.stats import build_report_aggregates

_RUNNER = CliRunner()


def _write_saved_run(
    destination: Path,
    samples: tuple[SampleResult, ...],
    *,
    run_id: str = "parent-run-001",
    grader: str = "judge-reference@1",
) -> Path:
    now = datetime.now(UTC)
    run = EvalRunResult(
        run_id=run_id,
        manifest=EvalRunManifest(
            run_name="saved-run",
            dataset_ref=DatasetRef(provider="local", dataset_id="qa.jsonl"),
            adapter="gsm8k@1",
            grader=grader,
            target_name="cli-target",
            target_fingerprint="sha256:target",
            environment_fingerprint="sha256:env",
            code_fingerprint="sha256:code",
        ),
        resolved_dataset=ResolvedDataset(dataset_id="qa.jsonl", revision="sha256:rev1"),
        samples=samples,
        summary=RunSummary(total=len(samples)),
        started_at=now,
        finished_at=now,
    )
    JsonReporter().write(run, destination, aggregates=build_report_aggregates(run))
    return destination


def _sample_result(
    sample_id: str,
    *,
    reference: str = "42",
    answer: str | None = "42",
    status: ExecutionStatus = ExecutionStatus.COMPLETED,
    artifacts: dict[str, object] | None = None,
) -> SampleResult:
    now = datetime.now(UTC)
    output = {"answer": answer} if answer is not None else None
    return SampleResult(
        sample=EvalSample(
            sample_id=sample_id,
            input={"question": f"Q {sample_id}"},
            reference=reference,
            source_digest=f"sha256:{sample_id}",
            adapter="gsm8k@1",
        ),
        execution=NormalizedExecutionResult(
            sample_id=sample_id,
            attempt=1,
            status=status,
            output=output,  # type: ignore[arg-type]
            artifacts=artifacts or {},  # type: ignore[arg-type]
            started_at=now,
            finished_at=now,
        ),
        grade=GradeResult(
            sample_id=sample_id,
            grader="judge-reference@1",
            status=GradeStatus.FAIL,
            score=0.0,
            hard_gate=False,
            created_at=now,
        )
        if status is ExecutionStatus.COMPLETED
        else None,
    )


def test_score_cli_builtin_grader_roundtrips_with_report_and_compare(tmp_path: Path) -> None:
    source = _write_saved_run(
        tmp_path / "source.json",
        (
            _sample_result("q1", reference="42", answer="42"),
            _sample_result("q2", reference="Paris", answer="London"),
            _sample_result("q3", reference="Mars", answer=None, status=ExecutionStatus.TIMEOUT),
        ),
    )
    out_a = tmp_path / "rescored_a.json"
    out_b = tmp_path / "rescored_b.json"

    res_a = _RUNNER.invoke(
        app,
        ["score", str(source), "--grader", "normalized-exact@1", "--output", str(out_a)],
    )
    assert res_a.exit_code == 0, res_a.stdout
    assert "outcomes: total=3 passed=1 failed=1" in res_a.stdout
    assert "timeouts=1" in res_a.stdout
    assert out_a.is_file()

    # Inspect canonical JSON provenance and round-trip through load_run_result.
    raw = json.loads(out_a.read_text(encoding="utf-8"))
    assert raw["parent_run_id"] == "parent-run-001"
    assert raw["provenance"]["parent_run_id"] == "parent-run-001"
    assert raw["provenance"]["grader"] == "normalized-exact@1"
    assert raw["run_id"] != "parent-run-001"

    loaded = load_run_result(out_a)
    assert loaded.parent_run_id == "parent-run-001"
    assert loaded.manifest.grader == "normalized-exact@1"
    assert loaded.summary.passed == 1
    assert loaded.summary.failed == 1
    assert loaded.summary.timeouts == 1
    by_id = {item.sample.sample_id: item for item in loaded.samples}
    assert by_id["q3"].execution.status is ExecutionStatus.TIMEOUT
    assert by_id["q3"].grade is None

    # Rescored file works with `report` and `compare` without schema errors.
    md_out = tmp_path / "report.md"
    rep_res = _RUNNER.invoke(
        app, ["report", str(out_a), "--format", "markdown", "--output", str(md_out)]
    )
    assert rep_res.exit_code == 0, rep_res.stdout
    assert md_out.is_file()

    res_b = _RUNNER.invoke(
        app,
        ["score", str(source), "--grader", "normalized-exact@1", "--output", str(out_b)],
    )
    assert res_b.exit_code == 0, res_b.stdout
    cmp_res = _RUNNER.invoke(app, ["compare", str(out_a), str(out_b)])
    assert cmp_res.exit_code == 0, cmp_res.stdout
    assert "estimate=0.0000" in cmp_res.stdout


def test_score_cli_refuses_in_place_overwrite(tmp_path: Path) -> None:
    source = _write_saved_run(tmp_path / "source.json", (_sample_result("q1"),))
    original_text = source.read_text(encoding="utf-8")

    res = _RUNNER.invoke(
        app,
        ["score", str(source), "--grader", "normalized-exact@1", "--output", str(source)],
    )
    assert res.exit_code == int(ExitCode.INVALID_INPUT)
    assert source.read_text(encoding="utf-8") == original_text


def test_score_cli_uses_the_assertions_in_a_manifest(tmp_path: Path) -> None:
    saved = _write_saved_run(
        tmp_path / "run.json",
        (_sample_result("s1", answer="approved"), _sample_result("s2", answer="maybe")),
    )
    manifest = tmp_path / "eval.yaml"
    manifest.write_text(
        textwrap.dedent(
            """
            run_name: rescore
            dataset:
              provider: local
              dataset_id: qa.jsonl
            adapter: gsm8k@1
            grader: assertions@1
            grader_config:
              assertions:
                - type: contains_any
                  values: [approved, rejected]
                  hard_gate: true
            target:
              kind: callable
              import_string: nonexistent_module:should_never_be_imported
            """
        ),
        encoding="utf-8",
    )
    output = tmp_path / "rescored.json"

    result = _RUNNER.invoke(
        app, ["score", str(saved), "--manifest", str(manifest), "--output", str(output)]
    )

    assert result.exit_code == 0, result.output
    rescored = load_run_result(output)
    assert rescored.manifest.grader.startswith("assertions@1:")
    assert (rescored.summary.passed, rescored.summary.failed) == (1, 1)


def test_score_cli_component_bundle_grader_and_redaction(tmp_path: Path) -> None:
    source = _write_saved_run(tmp_path / "source.json", (_sample_result("q1", answer="42"),))
    bundle_file = tmp_path / "custom_components.py"
    bundle_file.write_text(
        textwrap.dedent(
            """\
            from datetime import UTC, datetime
            from agentic_evalkit.benchmarks.gsm8k import Gsm8kAdapter
            from agentic_evalkit.components import ComponentBundle
            from agentic_evalkit.models import (
                EvalSample, GradeResult, GradeStatus, NormalizedExecutionResult
            )

            class _Grader:
                async def grade(
                    self, sample: EvalSample, execution: NormalizedExecutionResult
                ) -> GradeResult:
                    return GradeResult(
                        sample_id=sample.sample_id,
                        grader="custom-bundle@1",
                        grader_type="exact_match",
                        status=GradeStatus.PASS,
                        score=1.0,
                        hard_gate=True,
                        evidence={"secret": "sk-abcdefghijklmnopqrstuv"},
                        created_at=datetime.now(UTC),
                    )

            def build_components(config: dict[str, object]) -> ComponentBundle:
                return ComponentBundle(adapter=Gsm8kAdapter(), grader=_Grader())
            """
        ),
        encoding="utf-8",
    )
    manifest_file = tmp_path / "eval.yaml"
    manifest_file.write_text(
        textwrap.dedent(
            f"""\
            run_name: custom-score
            dataset:
              provider: local
              dataset_id: qa.jsonl
            adapter: gsm8k@1
            grader: normalized-exact@1
            target:
              kind: callable
              import_string: nonexistent_module:should_never_be_imported
            components:
              path: {bundle_file}
              function: build_components
              config:
                strict: true
            """
        ),
        encoding="utf-8",
    )
    out = tmp_path / "bundle_scored.json"
    res = _RUNNER.invoke(
        app,
        ["score", str(source), "--manifest", str(manifest_file), "--output", str(out)],
    )
    assert res.exit_code == 0, res.stdout
    raw_text = out.read_text(encoding="utf-8")
    # Secret emitted in grader evidence must be redacted before writing.
    assert "abcdefghijklmnopqrstuv" not in raw_text
    assert "[REDACTED]" in raw_text
    loaded = load_run_result(out)
    assert loaded.manifest.grader.startswith("component-grader@1:sha256:")
    assert "component_factory" in loaded.manifest.baseline_compatibility_rules
    assert loaded.summary.passed == 1


def test_score_cli_spilled_outputs_and_missing_artifacts(tmp_path: Path) -> None:
    artifact_dir = tmp_path / "artifacts"
    store = ArtifactStore(artifact_dir)
    ref = store.put_bytes(
        json.dumps({"answer": "42"}).encode("utf-8"),
        media_type="application/json",
    )
    source = _write_saved_run(
        tmp_path / "spilled.json",
        (
            _sample_result(
                "s-spilled", reference="42", answer=None, artifacts={OUTPUT_REF_KEY: ref.digest}
            ),
            _sample_result(
                "s-lost",
                reference="42",
                answer=None,
                artifacts={
                    OUTPUT_SPILL_ERROR_KEY: {
                        "type": "ArtifactStoreLimitExceeded",
                        "code": OUTPUT_SPILL_FAILED_CODE,
                        "message": "too large",
                    }
                },
            ),
        ),
    )

    out_with_dir = tmp_path / "with_artifacts.json"
    res_ok = _RUNNER.invoke(
        app,
        [
            "score",
            str(source),
            "--grader",
            "normalized-exact@1",
            "--artifact-dir",
            str(artifact_dir),
            "--output",
            str(out_with_dir),
        ],
    )
    assert res_ok.exit_code == 0, res_ok.stdout
    loaded_ok = load_run_result(out_with_dir)
    assert loaded_ok.summary.passed == 1
    assert loaded_ok.summary.errors == 1

    # Without --artifact-dir, the spilled output is marked as ERROR
    # (missing_artifact) rather than silently grading None.
    out_no_dir = tmp_path / "without_artifacts.json"
    res_missing = _RUNNER.invoke(
        app,
        ["score", str(source), "--grader", "normalized-exact@1", "--output", str(out_no_dir)],
    )
    assert res_missing.exit_code == 0, res_missing.stdout
    loaded_missing = load_run_result(out_no_dir)
    assert loaded_missing.summary.passed == 0
    assert loaded_missing.summary.errors == 2


def test_score_cli_quality_gates_and_calibration_gating(tmp_path: Path) -> None:
    source = _write_saved_run(
        tmp_path / "source.json",
        (
            _sample_result("q1", reference="42", answer="42"),
            _sample_result("q2", reference="Paris", answer="London"),
        ),
    )

    # Objective grader passes gate at 0.5 pass rate and <= 1 failure.
    res_pass = _RUNNER.invoke(
        app,
        [
            "score",
            str(source),
            "--grader",
            "normalized-exact@1",
            "--min-pass-rate",
            "0.5",
            "--max-failures",
            "1",
            "--output",
            str(tmp_path / "gate_pass.json"),
        ],
    )
    assert res_pass.exit_code == 0, res_pass.stdout
    assert "gate: PASS" in res_pass.stdout

    # Objective grader fails gate at 0.9 pass rate -> exit code 6.
    res_fail = _RUNNER.invoke(
        app,
        [
            "score",
            str(source),
            "--grader",
            "normalized-exact@1",
            "--min-pass-rate",
            "0.9",
            "--output",
            str(tmp_path / "gate_fail.json"),
        ],
    )
    assert res_fail.exit_code == int(ExitCode.QUALITY_GATE_FAILED)
    assert "gate: FAIL" in res_fail.stdout

    # Advisory-only grader (uncalibrated judge-reference@1) refuses gating
    # unless --allow-advisory-gate is explicitly passed.
    res_refused = _RUNNER.invoke(
        app,
        [
            "score",
            str(source),
            "--grader",
            "judge-reference@1",
            "--min-pass-rate",
            "0.0",
            "--output",
            str(tmp_path / "advisory_refused.json"),
        ],
    )
    assert res_refused.exit_code == int(ExitCode.INVALID_INPUT)

    res_allowed = _RUNNER.invoke(
        app,
        [
            "score",
            str(source),
            "--grader",
            "judge-reference@1",
            "--min-pass-rate",
            "0.0",
            "--allow-advisory-gate",
            "--output",
            str(tmp_path / "advisory_allowed.json"),
        ],
    )
    assert res_allowed.exit_code == 0, res_allowed.stdout


def test_score_command_modules_never_import_execution_target() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    for rel_path in (
        "src/agentic_evalkit/cli/reports.py",
        "src/agentic_evalkit/cli/_scoring.py",
    ):
        tree = ast.parse((repo_root / rel_path).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "targets" not in alias.name
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                assert "agentic_evalkit.targets" not in module
                assert "ports.targets" not in module
                assert "cli.runs" not in module
                for alias in node.names:
                    assert alias.name != "ExecutionTarget"
