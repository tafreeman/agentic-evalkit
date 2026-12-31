"""End-to-end CLI tests for declarative assertions@1 and built-in deterministic graders."""

from __future__ import annotations

import json
import uuid
from typing import TYPE_CHECKING

import pytest
from typer.testing import CliRunner

from agentic_evalkit.cli import app
from agentic_evalkit.cli import runs as cli_runs
from agentic_evalkit.datasets.catalog import DatasetCatalog
from agentic_evalkit.datasets.local import LocalDatasetProvider

if TYPE_CHECKING:
    from pathlib import Path

runner = CliRunner()


def _local_catalog(tmp_path: Path) -> DatasetCatalog:
    provider = LocalDatasetProvider(allowed_roots=(tmp_path,))
    return DatasetCatalog(providers={"local": provider}, builtin_provider_names=())


def _write_target(tmp_path: Path, body: str) -> str:
    module_name = f"echo_target_{uuid.uuid4().hex[:8]}"
    target_file = tmp_path / f"{module_name}.py"
    target_file.write_text(body, encoding="utf-8")
    return f"{module_name}:run_target"


@pytest.mark.parametrize(
    ("grader", "reference", "answer", "expected_status"),
    [
        ("normalized-exact-ci@1", "Paris", "paris", "pass"),
        ("contains@1", "Paris", "The capital is Paris.", "pass"),
        ("contains@1", "Paris", "The capital is paris.", "fail"),
        ("icontains@1", "Paris", "The capital is paris.", "pass"),
        ("regex@1", r"code=\d{3}", "result: code=200 ok", "pass"),
        ("is-json@1", "ignored", '{"status": "ok"}', "pass"),
        ("is-json@1", "ignored", "{not-json", "fail"),
    ],
)
def test_zero_config_deterministic_grader_presets_run_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    grader: str,
    reference: str,
    answer: str,
    expected_status: str,
) -> None:
    monkeypatch.setattr(cli_runs, "build_catalog", lambda *, offline: _local_catalog(tmp_path))
    dataset_path = tmp_path / "rows.jsonl"
    dataset_path.write_text(
        json.dumps({"id": "r1", "question": "q", "expected": reference}) + "\n",
        encoding="utf-8",
    )
    import_string = _write_target(
        tmp_path,
        f"def run_target(sample_input):\n    return {{'answer': {answer!r}}}\n",
    )
    manifest_path = tmp_path / "eval.yaml"
    manifest_path.write_text(
        f"""
run_name: preset-test
dataset:
  provider: local
  dataset_id: {dataset_path}
adapter: field-map@1
grader: {grader}
field_map:
  sample_id: [id]
  input:
    question: [question]
  reference: [expected]
target:
  kind: callable
  import_string: {import_string}
""".strip()
        + "\n",
        encoding="utf-8",
    )

    val_result = runner.invoke(app, ["validate", str(manifest_path)])
    assert val_result.exit_code == 0, val_result.stdout

    out_dir = tmp_path / "out"
    run_result = runner.invoke(
        app,
        [
            "run",
            str(manifest_path),
            "--output-dir",
            str(out_dir),
            "--yes",
            "--min-pass-rate",
            "0.0",
        ],
    )
    assert run_result.exit_code == 0, run_result.stdout
    reports = list(out_dir.glob("*.json"))
    assert len(reports) == 1
    payload = json.loads(reports[0].read_text(encoding="utf-8"))
    assert payload["manifest"]["grader"] == grader
    assert payload["samples"][0]["grade"]["status"] == expected_status


def test_assertions_suite_validate_run_and_compare_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cli_runs, "build_catalog", lambda *, offline: _local_catalog(tmp_path))
    dataset_path = tmp_path / "rows.jsonl"
    dataset_path.write_text(
        json.dumps({"id": "r1", "question": "q", "expected": "ok"}) + "\n",
        encoding="utf-8",
    )
    import_string = _write_target(
        tmp_path,
        "def run_target(sample_input):\n"
        "    return {'result': {'payload': '{\"status\": \"ok\", \"items\": [1, 2]}'}}\n",
    )
    manifest_a = tmp_path / "eval_a.yaml"
    manifest_a.write_text(
        f"""
run_name: suite-a
dataset:
  provider: local
  dataset_id: {dataset_path}
adapter: field-map@1
grader: assertions@1
field_map:
  sample_id: [id]
  input:
    question: [question]
  reference: [expected]
grader_config:
  output_path: [result, payload]
  assertions:
    - name: valid-json
      type: is_json
      hard_gate: true
      weight: 1.0
    - name: schema-check
      type: json_schema
      hard_gate: true
      weight: 1.0
      schema:
        type: object
        required: [status, items]
        properties:
          status:
            type: string
          items:
            type: array
    - name: keyword-check
      type: icontains
      value: OK
      weight: 0.5
target:
  kind: callable
  import_string: {import_string}
""".strip()
        + "\n",
        encoding="utf-8",
    )

    val_ok = runner.invoke(app, ["validate", str(manifest_a)])
    assert val_ok.exit_code == 0, val_ok.stdout

    out_a = tmp_path / "out_a"
    run_a = runner.invoke(app, ["run", str(manifest_a), "--output-dir", str(out_a), "--yes"])
    assert run_a.exit_code == 0, run_a.stdout
    report_a = next(out_a.glob("*.json"))
    data_a = json.loads(report_a.read_text(encoding="utf-8"))
    assert data_a["manifest"]["grader"].startswith("assertions@1:")
    grade_a = data_a["samples"][0]["grade"]
    assert grade_a["status"] == "pass"
    children = grade_a["evidence"]["children"]
    assert len(children) == 3
    assert [child["grader"] for child in children] == [
        "valid-json",
        "schema-check",
        "keyword-check",
    ]
    assert all(child["status"] == "pass" for child in children)

    # Second manifest with modified grader_config produces a different grader fingerprint.
    manifest_b = tmp_path / "eval_b.yaml"
    manifest_b.write_text(
        manifest_a.read_text(encoding="utf-8").replace("value: OK", "value: status"),
        encoding="utf-8",
    )
    out_b = tmp_path / "out_b"
    run_b = runner.invoke(app, ["run", str(manifest_b), "--output-dir", str(out_b), "--yes"])
    assert run_b.exit_code == 0, run_b.stdout
    report_b = next(out_b.glob("*.json"))
    data_b = json.loads(report_b.read_text(encoding="utf-8"))
    assert data_b["manifest"]["grader"] != data_a["manifest"]["grader"]

    # Comparing two runs with different grader_config must be rejected.
    cmp_mismatch = runner.invoke(app, ["compare", str(report_a), str(report_b)])
    assert cmp_mismatch.exit_code != 0
    assert "grader" in (cmp_mismatch.stdout + cmp_mismatch.stderr).lower()

    # Comparing two runs with identical grader_config succeeds.
    out_a2 = tmp_path / "out_a2"
    run_a2 = runner.invoke(app, ["run", str(manifest_a), "--output-dir", str(out_a2), "--yes"])
    assert run_a2.exit_code == 0, run_a2.stdout
    report_a2 = next(out_a2.glob("*.json"))
    cmp_ok = runner.invoke(app, ["compare", str(report_a), str(report_a2)])
    assert cmp_ok.exit_code == 0, cmp_ok.stdout


def test_validate_cli_reports_structured_error_for_malformed_regex(tmp_path: Path) -> None:
    manifest_path = tmp_path / "bad.yaml"
    manifest_path.write_text(
        """
run_name: bad-regex
dataset:
  provider: local
  dataset_id: cases.jsonl
adapter: gsm8k@1
grader: assertions@1
grader_config:
  assertions:
    - type: regex
      pattern: "(unclosed"
target:
  kind: callable
  import_string: agentic_evalkit.examples.zero_target:zero_target
""".strip()
        + "\n",
        encoding="utf-8",
    )
    result = runner.invoke(app, ["validate", str(manifest_path)])
    assert result.exit_code != 0
    combined = result.stdout + result.stderr
    assert "manifest_validation_error" in combined
