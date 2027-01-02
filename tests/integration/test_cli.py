"""Hermetic integration tests for the CLI's core commands (the plain,
non-judge "objective" grading path).

"Hermetic" means these tests never reach out over the network: the default
``not live`` test suite must never actually contact Hugging Face (the
service that hosts many real datasets). Whenever a CLI code path needs a
dataset that would normally come from the Hugging Face Hub, tests in this
module hand it a "canned" stand-in provider instead -- a fake
implementation that returns fixed, pre-scripted data rather than making a
real network call. An autouse fixture (one that runs automatically for
every test in this file, without being named as an argument) fails loudly
if any test accidentally tries to build the real, network-capable CLI
catalog instead of using the canned one. Coverage that does use the real
Hugging Face Hub and its Dataset Viewer API lives separately, under
``tests/live``.
"""

from __future__ import annotations

import asyncio
import json
import socket
import sys
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import pytest
from typer.testing import CliRunner

from agentic_evalkit.cli import app
from agentic_evalkit.cli import datasets as cli_datasets
from agentic_evalkit.cli import doctor as cli_doctor
from agentic_evalkit.cli import runs as cli_runs
from agentic_evalkit.cli.runs import build_target_for_document, write_canonical_report
from agentic_evalkit.datasets.base import ProviderHealth
from agentic_evalkit.datasets.cache import DatasetCache
from agentic_evalkit.datasets.catalog import DatasetCatalog
from agentic_evalkit.datasets.local import LocalDatasetProvider
from agentic_evalkit.errors import DatasetNotFound
from agentic_evalkit.manifest import (
    CallableTargetConfig,
    HttpTargetConfig,
    ManifestDocument,
    SubprocessTargetConfig,
    dump_manifest,
    load_manifest,
)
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
    SamplePage,
    SampleResult,
    SamplingPolicy,
    SearchHit,
    SearchPage,
    SourceRecord,
)
from agentic_evalkit.reporters.json import JsonReporter
from agentic_evalkit.targets import HttpTarget

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Mapping
    from pathlib import Path

runner = CliRunner()


@pytest.fixture(autouse=True)
def _reject_real_provider_catalogs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make any CLI code path that would build the real, network-connected
    dataset catalog fail immediately, instead of quietly working.
    """

    def _fail(*, offline: bool) -> DatasetCatalog:
        del offline
        raise AssertionError("default CLI tests must inject a hermetic dataset catalog")

    monkeypatch.setattr(cli_datasets, "build_catalog", _fail)
    monkeypatch.setattr(cli_runs, "build_catalog", _fail)


# --- Fixed, repeatable run-result fixtures for compare/report (no network) --

_STARTED_AT = datetime(2026, 7, 3, 12, 0, 0, tzinfo=UTC)
_FINISHED_AT = datetime(2026, 7, 3, 12, 5, 0, tzinfo=UTC)


def _sample_result(sample_id: str, *, passed: bool) -> SampleResult:
    grade_status = GradeStatus.PASS if passed else GradeStatus.FAIL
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
            status=grade_status,
            score=1.0 if passed else 0.0,
            created_at=_FINISHED_AT,
        ),
    )


def _run_result(
    *,
    run_id: str,
    dataset_revision: str = "rev-abc",
    passed_flags: tuple[bool, ...] = (True, False),
    environment_fingerprint: str | None = None,
    code_fingerprint: str | None = None,
) -> EvalRunResult:
    samples = tuple(
        _sample_result(f"gsm8k:{index}", passed=flag) for index, flag in enumerate(passed_flags)
    )
    manifest = EvalRunManifest(
        run_name=f"{run_id}-fixture",
        dataset_ref=DatasetRef(
            provider="huggingface", dataset_id="openai/gsm8k", config="main", split="test"
        ),
        adapter="gsm8k@1",
        grader="normalized-exact@1",
        target_name="cli-target",
        sampling=SamplingPolicy(seed=7, temperature=0.0, attempts=1),
        attempts=1,
        environment_fingerprint=environment_fingerprint,
        code_fingerprint=code_fingerprint,
    )
    resolved = ResolvedDataset(
        dataset_id="openai/gsm8k",
        revision=dataset_revision,
        config="main",
        split="test",
    )
    passed = sum(passed_flags)
    return EvalRunResult(
        run_id=run_id,
        manifest=manifest,
        resolved_dataset=resolved,
        samples=samples,
        summary=RunSummary(total=len(samples), passed=passed, failed=len(samples) - passed),
        started_at=_STARTED_AT,
        finished_at=_FINISHED_AT,
    )


def _write_run(tmp_path: Path, name: str, run: EvalRunResult) -> Path:
    destination = tmp_path / f"{name}.json"
    JsonReporter().write(run, destination, generated_at="2026-07-03T12:05:00+00:00")
    return destination


def test_curated_and_init_work_without_manual_import(tmp_path) -> None:  # type: ignore[no-untyped-def]
    listed = runner.invoke(app, ["datasets", "curated", "--format", "json"])
    assert listed.exit_code == 0
    assert "swe-bench-verified" in listed.stdout
    destination = tmp_path / "eval.yaml"
    created = runner.invoke(app, ["init", "--preset", "gsm8k", "--output", str(destination)])
    assert created.exit_code == 0
    assert destination.exists()
    validated = runner.invoke(app, ["validate", str(destination)])
    assert validated.exit_code == 0
    assert "valid" in validated.stdout.lower()


def test_json_output_stays_parseable_when_colour_is_forced(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``--format json`` must stay machine-readable under ``FORCE_COLOR``.

    Rich reads ``FORCE_COLOR`` once, when the module-level console is built,
    and any value (including ``0``) makes it highlight JSON with ANSI codes.
    CI systems commonly set it, which is how the 2026-09-22 audit's harness
    saw 19 CLI tests fail. This installs a console that always emits colour,
    as ``FORCE_COLOR`` would, and requires plain JSON regardless.
    """
    from rich.console import Console

    cli_app_module = sys.modules["agentic_evalkit.cli.app"]
    monkeypatch.setattr(
        cli_app_module, "console", Console(force_terminal=True, color_system="truecolor")
    )

    result = runner.invoke(app, ["datasets", "curated", "--format", "json"])

    assert result.exit_code == 0
    assert "\x1b[" not in result.stdout
    names = {preset["name"] for preset in json.loads(result.stdout)}
    assert "swe-bench-verified" in names


# --- CLI coverage for Hugging Face-backed commands, via a fake network-free provider ---


class _CannedHubProvider:
    """A fake, network-free stand-in for the real Hugging Face dataset
    provider (no network calls, no on-disk cache).

    It hands back exactly one GSM8K-shaped row of data, which is enough to
    let the CLI's ``run`` command exercise its full, real code path
    end-to-end -- without this test actually depending on Hugging Face's
    "Dataset Viewer" API (the real service normally used to preview a
    dataset's rows).
    """

    api_version = "1"

    async def search(
        self,
        query: str,
        *,
        filters: Mapping[str, str] | None = None,
        limit: int = 20,
        cursor: str | None = None,
    ) -> SearchPage:
        return SearchPage(
            hits=(SearchHit(dataset_id="openai/gsm8k", provider="huggingface"),),
            cursor=None,
            total_hits=1,
        )

    async def resolve(self, ref: DatasetRef) -> ResolvedDataset:
        return ResolvedDataset(
            dataset_id=ref.dataset_id,
            revision="canned-gsm8k-revision",
            config=ref.config,
            split=ref.split,
            row_count=1,
        )

    async def preview(
        self, dataset: ResolvedDataset, *, offset: int = 0, limit: int = 10
    ) -> SamplePage:
        records = [
            record async for record in self.iter_records(dataset, offset=offset, limit=limit)
        ]
        return SamplePage(records=tuple(records), offset=offset, total_rows=1)

    async def iter_records(
        self, dataset: ResolvedDataset, *, offset: int = 0, limit: int | None = None
    ) -> AsyncIterator[SourceRecord]:
        del dataset
        records = (
            SourceRecord(
                row_id="0",
                data={"question": "What is zero plus zero?", "answer": "#### 0"},
                digest="sha256:canned-gsm8k-row",
            ),
        )
        stop = None if limit is None else offset + limit
        for record in records[offset:stop]:
            yield record

    async def healthcheck(self) -> ProviderHealth:
        return ProviderHealth(status="ok")


class _MissingHubProvider(_CannedHubProvider):
    async def resolve(self, ref: DatasetRef) -> ResolvedDataset:
        raise DatasetNotFound(
            message=f"dataset {ref.dataset_id!r} does not exist",
            context={"dataset_id": ref.dataset_id},
        )


def _canned_hub_catalog(*, missing: bool = False) -> DatasetCatalog:
    provider = _MissingHubProvider() if missing else _CannedHubProvider()
    return DatasetCatalog(providers={"huggingface": provider}, builtin_provider_names=())


def test_provider_failure_exit_code_contract_without_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    catalog = _canned_hub_catalog(missing=True)
    monkeypatch.setattr(cli_datasets, "build_catalog", lambda *, offline: catalog)
    result = runner.invoke(app, ["datasets", "inspect", "hf:missing/not-found"])
    assert result.exit_code == 4
    assert "dataset_not_found" in result.stdout


# --- Additional coverage (plan Task 14, Steps 5-7) --------------------------


def test_root_app_shows_help_without_a_subcommand() -> None:
    # This CLI is built with Typer (on top of Click), and both treat "no
    # command given" as a usage error by convention: with no_args_is_help=True
    # set, running the bare CLI with no subcommand prints the help text but
    # exits with code 2 (not 0). That help text still lists every available
    # command, so a user immediately sees what's available even though the
    # exit code signals an error.
    result = runner.invoke(app, [])
    assert result.exit_code == 2
    assert "doctor" in result.stdout
    assert "run" in result.stdout


def test_version_flag_prints_the_installed_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert result.stdout.strip()


def test_doctor_runs_offline_and_reports_checks() -> None:
    result = runner.invoke(app, ["doctor", "--offline", "--format", "json"])
    assert result.exit_code in (0, 3)
    payload = json.loads(result.stdout)
    assert isinstance(payload, list)
    assert all("status" in entry for entry in payload)


def test_doctor_swebench_capability_reports_ok_when_installed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When the optional ``swebench`` package is installed, the "doctor"
    diagnostic command reports that capability as ok, with no fix needed
    (ADR-0009 / ADR-0014).
    """
    monkeypatch.setattr(cli_doctor, "find_spec", lambda name: object())
    result = runner.invoke(app, ["doctor", "--offline", "--format", "json"])
    assert result.exit_code in (0, 3)
    payload = json.loads(result.stdout)
    entries = [entry for entry in payload if entry["name"] == "capability_swebench"]
    assert len(entries) == 1
    assert entries[0]["status"] == "ok"
    assert entries[0]["detail"] == "optional capability swebench is installed"
    assert entries[0]["remediation"] is None


def test_doctor_swebench_capability_warns_with_install_remediation_when_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When the optional ``swebench`` package is missing, "doctor" warns and
    names both the fix (a pip "extra": an optional, named bundle of extra
    dependencies) and the Docker daemon (the background service Docker
    containers need running) that this capability actually depends on
    (ADR-0009 / ADR-0014).

    ``pip install 'agentic-evalkit[swebench]'`` is a real, actionable fix
    now that the extra is actually populated with dependencies (ADR-0014) --
    unlike the "reserved but empty" placeholder extras this repo removed on
    2026-07-11. Because it's now real, the warning message is allowed to
    name it.
    """
    monkeypatch.setattr(cli_doctor, "find_spec", lambda name: None)
    result = runner.invoke(app, ["doctor", "--offline", "--format", "json"])
    assert result.exit_code in (0, 3)
    payload = json.loads(result.stdout)
    entries = [entry for entry in payload if entry["name"] == "capability_swebench"]
    assert len(entries) == 1
    assert entries[0]["status"] == "warning"
    remediation = entries[0]["remediation"]
    assert remediation is not None
    assert "agentic-evalkit[swebench]" in remediation
    assert "docker" in remediation.lower()


def test_datasets_curated_table_format_lists_both_presets() -> None:
    result = runner.invoke(app, ["datasets", "curated"])
    assert result.exit_code == 0
    assert "gsm8k" in result.stdout
    assert "swe-bench-verified" in result.stdout


def test_init_without_preset_or_dataset_is_invalid_input() -> None:
    result = runner.invoke(app, ["init"])
    assert result.exit_code == 2


def test_init_refuses_to_overwrite_existing_file_without_force(tmp_path: Path) -> None:
    destination = tmp_path / "eval.yaml"
    destination.write_text("existing: true\n")
    result = runner.invoke(app, ["init", "--preset", "gsm8k", "--output", str(destination)])
    assert result.exit_code == 2
    assert destination.read_text() == "existing: true\n"


def test_validate_rejects_malformed_manifest(tmp_path: Path) -> None:
    destination = tmp_path / "bad.yaml"
    destination.write_text("run_name: only-one-field\n")
    result = runner.invoke(app, ["validate", str(destination)])
    assert result.exit_code == 2
    assert "manifest_validation_error" in result.stdout


def test_validate_rejects_python_tagged_yaml(tmp_path: Path) -> None:
    destination = tmp_path / "unsafe.yaml"
    destination.write_text("run_name: !!python/object/apply:os.system ['echo hi']\n")
    result = runner.invoke(app, ["validate", str(destination)])
    assert result.exit_code == 2


def test_run_executes_gsm8k_against_the_zero_target_and_writes_canonical_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cli_runs, "build_catalog", lambda *, offline: _canned_hub_catalog())
    manifest_path = tmp_path / "eval.yaml"
    created = runner.invoke(app, ["init", "--preset", "gsm8k", "--output", str(manifest_path)])
    assert created.exit_code == 0

    output_dir = tmp_path / "results"
    result = runner.invoke(
        app,
        [
            "run",
            str(manifest_path),
            "--limit",
            "1",
            "--output-dir",
            str(output_dir),
            "--yes",
        ],
    )
    assert result.exit_code == 0, result.stdout

    report_files = list(output_dir.glob("*.json"))
    assert len(report_files) == 1
    envelope = json.loads(report_files[0].read_text(encoding="utf-8"))
    assert envelope["summary"]["total"] == 1
    assert len(envelope["samples"]) == 1
    sample = envelope["samples"][0]
    assert sample["execution"]["status"] == "completed"
    assert sample["grade"]["status"] in ("pass", "fail")
    assert str(report_files[0]) in result.stdout


def test_run_missing_manifest_file_is_invalid_input(tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        ["run", str(tmp_path / "does-not-exist.yaml"), "--yes"],
    )
    assert result.exit_code == 2


def test_datasets_search_json_shape_without_network(monkeypatch: pytest.MonkeyPatch) -> None:
    catalog = _canned_hub_catalog()
    monkeypatch.setattr(cli_datasets, "build_catalog", lambda *, offline: catalog)
    result = runner.invoke(
        app,
        ["datasets", "search", "gsm8k", "--provider", "huggingface", "--format", "json"],
    )
    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert isinstance(payload, dict)
    assert payload["hits"][0]["dataset_id"] == "openai/gsm8k"
    assert payload["total_hits"] == 1


# --- `--offline` flag CLI coverage (ADR-0010; plan Task 2 Step 3) -----------


def _local_only_catalog(tmp_path: Path, *, with_cache: bool = False) -> DatasetCatalog:
    """A real ``DatasetCatalog``, wired up with only the genuine local
    provider registered.

    This deliberately registers no ``huggingface`` provider at all. That
    way, if some code path ever mistakenly tried to route to
    "huggingface", it would fail loudly with a ``KeyError`` rather than
    quietly succeeding -- this catalog can only ever serve the real,
    network-free ``local`` provider.

    About the ``with_cache`` parameter: you might expect that since
    ``local`` never needs the network, none of its operations would need a
    cache either. That's true for ``search``/``resolve``/``iter_records``,
    but not for ``preview``. Per ADR-0010, ``preview`` is deliberately
    *not* exempted the way other operations are: it's always backed by the
    on-disk cache, for every provider, even ones like ``local`` that never
    make a network call. So calling ``preview`` while offline still needs
    a configured ``DatasetCache`` to read from, even though the provider
    underneath is ``local``. This matches how the real CLI's
    ``build_catalog`` always configures a cache in practice.
    """
    provider = LocalDatasetProvider(allowed_roots=(tmp_path,))
    cache = DatasetCache(tmp_path / ".cache") if with_cache else None
    return DatasetCatalog(providers={"local": provider}, cache=cache, builtin_provider_names=())


@pytest.mark.usefixtures("_forbid_outbound_network")
def test_run_offline_over_local_dataset_succeeds_with_zero_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Running ``run --offline`` over a dataset served by the local provider
    must go through the real ``DatasetCatalog``/``LocalDatasetProvider``
    code path and complete successfully, without ever attempting an
    outbound network connection (spec item 3a).
    """
    monkeypatch.setattr(cli_runs, "build_catalog", lambda *, offline: _local_only_catalog(tmp_path))

    manifest_path = _local_gsm8k_style_manifest_path(tmp_path)
    output_dir = tmp_path / "results"
    result = runner.invoke(
        app,
        ["run", str(manifest_path), "--output-dir", str(output_dir), "--yes", "--offline"],
    )
    assert result.exit_code == 0, result.stdout

    report_files = list(output_dir.glob("*.json"))
    assert len(report_files) == 1
    envelope = json.loads(report_files[0].read_text(encoding="utf-8"))
    assert envelope["summary"]["total"] == 1
    assert envelope["samples"][0]["execution"]["status"] == "completed"


def test_run_offline_over_uncached_hf_dataset_fails_with_typed_error_not_silence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Running ``run --offline`` against a provider that needs the network,
    when nothing is cached yet, must fail loudly with the typed
    ``OfflineCacheMiss`` error. That error must surface through the CLI's
    normal error-handling path (its "error boundary": the place where
    internal exceptions get turned into a specific nonzero exit code plus
    a message) -- a nonzero, mapped exit code with the error's code and
    message in the output. It must never silently proceed as if
    ``--offline`` had simply been ignored (spec item 3b). Silently
    ignoring it would be a "worse than absent" failure: a user who asked
    to run offline would believe they got that guarantee while a real
    network call happened anyway. Closing that exact failure mode is what
    ADR-0010 exists to do.
    """
    catalog = _canned_hub_catalog()
    monkeypatch.setattr(cli_runs, "build_catalog", lambda *, offline: catalog)

    manifest = EvalRunManifest(
        run_name="hf-offline-failure",
        dataset_ref=DatasetRef(provider="huggingface", dataset_id="openai/gsm8k"),
        adapter="gsm8k@1",
        grader="normalized-exact@1",
        target_name="cli-target",
        attempts=1,
    )
    document = ManifestDocument(
        manifest=manifest,
        target=CallableTargetConfig(
            import_string="agentic_evalkit.examples.zero_target:zero_target"
        ),
    )
    manifest_path = tmp_path / "eval.yaml"
    manifest_path.write_text(dump_manifest(document), encoding="utf-8")

    result = runner.invoke(
        app,
        ["run", str(manifest_path), "--yes", "--offline"],
    )
    # Here, catalog.resolve() itself fails inside the runner -- an
    # infrastructure-level problem that aborts the whole run, not a normal
    # graded failure. (Internally, agentic_evalkit.runner.EvalRunner.run
    # emits a RunFailed event and then re-raises the original exception
    # unchanged.) The CLI's error-handling boundary maps that the same way
    # it maps any other OfflineCacheMiss: exit code 4 (PROVIDER_ERROR),
    # never exit 0 as if --offline had simply been ignored.
    assert result.exit_code == 4, result.stdout
    assert "offline_cache_miss" in result.stdout


def test_datasets_search_offline_over_local_provider_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        cli_datasets, "build_catalog", lambda *, offline: _local_only_catalog(tmp_path)
    )
    result = runner.invoke(
        app,
        ["datasets", "search", "anything", "--provider", "local", "--offline", "--format", "json"],
    )
    assert result.exit_code == 0, result.stdout
    payload = json.loads(result.stdout)
    assert payload["total_hits"] == 0


def test_datasets_search_offline_over_network_provider_fails_with_typed_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    catalog = _canned_hub_catalog()
    monkeypatch.setattr(cli_datasets, "build_catalog", lambda *, offline: catalog)
    result = runner.invoke(
        app,
        ["datasets", "search", "gsm8k", "--provider", "huggingface", "--offline"],
    )
    assert result.exit_code == 4
    assert "offline_cache_miss" in result.stdout


def test_datasets_inspect_offline_over_local_provider_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset_path = tmp_path / "local.jsonl"
    dataset_path.write_text('{"question":"1+1?","answer":"#### 2"}\n')
    monkeypatch.setattr(
        cli_datasets, "build_catalog", lambda *, offline: _local_only_catalog(tmp_path)
    )
    result = runner.invoke(
        app,
        ["datasets", "inspect", f"local:{dataset_path}", "--offline", "--format", "json"],
    )
    assert result.exit_code == 0, result.stdout
    payload = json.loads(result.stdout)
    assert payload["revision"].startswith("sha256:")


def test_datasets_inspect_offline_over_network_provider_fails_with_typed_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    catalog = _canned_hub_catalog()
    monkeypatch.setattr(cli_datasets, "build_catalog", lambda *, offline: catalog)
    result = runner.invoke(
        app,
        ["datasets", "inspect", "hf:openai/gsm8k", "--offline"],
    )
    assert result.exit_code == 4
    assert "offline_cache_miss" in result.stdout


def test_datasets_preview_offline_over_local_provider_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A regression test for a bug where this code path was only *half*
    actually hermetic: before this task existed, ``preview --offline``'s
    inner ``resolve()`` call never actually received ``offline=True`` --
    so even though the ``local`` provider never needs the network, this
    exact scenario used to make what was technically a "live" resolve call
    (it just happened to be harmless because ``local`` never reaches the
    network anyway).

    ``preview`` is never exempted by provider (per ADR-0010, it's always
    backed by the on-disk cache, for every provider) -- so this test first
    "warms" the cache with one ordinary, online ``preview`` call (writing
    an entry into the cache so a later offline read has something to
    find). This is the same "resolve once online, then later offline calls
    succeed" pattern described by ADR-0004 and ADR-0010. It then repeats
    the exact same call with ``--offline`` added, and expects it to
    succeed.
    """
    dataset_path = tmp_path / "local.jsonl"
    dataset_path.write_text(
        '{"question":"1+1?","answer":"#### 2"}\n{"question":"2+2?","answer":"#### 4"}\n'
    )
    monkeypatch.setattr(
        cli_datasets,
        "build_catalog",
        lambda *, offline: _local_only_catalog(tmp_path, with_cache=True),
    )

    warmup = runner.invoke(
        app, ["datasets", "preview", f"local:{dataset_path}", "--format", "json"]
    )
    assert warmup.exit_code == 0, warmup.stdout

    result = runner.invoke(
        app,
        ["datasets", "preview", f"local:{dataset_path}", "--offline", "--format", "json"],
    )
    assert result.exit_code == 0, result.stdout
    payload = json.loads(result.stdout)
    assert payload["page"]["total_rows"] == 2


def test_datasets_preview_offline_over_network_provider_fails_with_typed_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    catalog = _canned_hub_catalog()
    monkeypatch.setattr(cli_datasets, "build_catalog", lambda *, offline: catalog)
    result = runner.invoke(
        app,
        ["datasets", "preview", "hf:openai/gsm8k", "--offline"],
    )
    assert result.exit_code == 4
    assert "offline_cache_miss" in result.stdout


def test_canned_hub_preview_consumes_async_records_directly() -> None:
    """Regression test for a real bug in ``_CannedHubProvider.preview()``: it
    built its output records using a plain, synchronous ``tuple(...)``
    around an ``async for`` generator expression. That doesn't work in
    Python -- you cannot collect the results of an ``async for`` loop
    synchronously like that -- so it raised ``TypeError: 'async_generator'
    object is not iterable`` the moment ``preview()`` was actually awaited
    (run as a coroutine).

    This bug stayed hidden ("latent") because every *other* canned-hub
    preview test in this file uses ``--offline``, which fails early with
    ``offline_cache_miss`` before ever reaching the buggy line. This test
    exists to actually run the real coroutine (via ``asyncio.run``) and
    prove the async records get consumed correctly and a page comes back.
    """
    provider = _CannedHubProvider()
    dataset = ResolvedDataset(
        dataset_id="openai/gsm8k",
        revision="canned-gsm8k-revision",
        config=None,
        split=None,
        row_count=1,
    )
    page = asyncio.run(provider.preview(dataset))
    assert page.total_rows == 1
    assert len(page.records) == 1
    assert page.records[0].data["answer"] == "#### 0"


# --- compare (plan Task 14 Step 10) -----------------------------------------


def test_compare_two_compatible_runs_reports_estimate_and_seed(tmp_path: Path) -> None:
    left = _write_run(tmp_path, "left", _run_result(run_id="run-a", passed_flags=(True, False)))
    right = _write_run(tmp_path, "right", _run_result(run_id="run-b", passed_flags=(True, True)))

    result = runner.invoke(
        app,
        ["compare", str(left), str(right), "--bootstrap-samples", "200", "--seed", "13"],
    )
    assert result.exit_code == 0, result.stdout
    assert "estimate" in result.stdout.lower()
    assert "seed" in result.stdout.lower()
    assert "13" in result.stdout


def test_compare_json_format_carries_percentiles_and_paired_count(tmp_path: Path) -> None:
    left = _write_run(tmp_path, "left", _run_result(run_id="run-a"))
    right = _write_run(tmp_path, "right", _run_result(run_id="run-b"))

    result = runner.invoke(
        app,
        [
            "compare",
            str(left),
            str(right),
            "--bootstrap-samples",
            "200",
            "--seed",
            "5",
            "--format",
            "json",
        ],
    )
    assert result.exit_code == 0, result.stdout
    payload = json.loads(result.stdout)
    assert payload["seed"] == 5
    assert payload["paired_count"] == 2
    assert "estimate" in payload
    assert "lower_percentile" in payload
    assert "upper_percentile" in payload


def test_compare_warns_when_observations_are_unpaired(tmp_path: Path) -> None:
    left = _write_run(
        tmp_path, "left", _run_result(run_id="run-a", passed_flags=(True, False, True))
    )
    right = _write_run(tmp_path, "right", _run_result(run_id="run-b", passed_flags=(True, True)))

    result = runner.invoke(
        app,
        ["compare", str(left), str(right), "--bootstrap-samples", "200", "--seed", "13"],
    )
    assert result.exit_code == 0, result.stdout
    assert "warning: unpaired observations" in result.stdout
    assert "left_only=1" in result.stdout
    assert "right_only=0" in result.stdout


def test_compare_does_not_warn_when_every_observation_pairs(tmp_path: Path) -> None:
    left = _write_run(tmp_path, "left", _run_result(run_id="run-a"))
    right = _write_run(tmp_path, "right", _run_result(run_id="run-b"))

    result = runner.invoke(app, ["compare", str(left), str(right), "--bootstrap-samples", "200"])
    assert result.exit_code == 0, result.stdout
    assert "unpaired" not in result.stdout


def test_compare_incompatible_runs_lists_every_mismatch_and_exits_two(tmp_path: Path) -> None:
    left = _write_run(tmp_path, "left", _run_result(run_id="run-a", dataset_revision="rev-abc"))
    right = _write_run(tmp_path, "right", _run_result(run_id="run-b", dataset_revision="rev-def"))

    result = runner.invoke(app, ["compare", str(left), str(right), "--seed", "1"])
    assert result.exit_code == 2
    assert "incompatible_runs" in result.stdout
    assert "dataset revision" in result.stdout
    assert "rev-abc" in result.stdout
    assert "rev-def" in result.stdout


def test_compare_rejects_bootstrap_samples_out_of_range(tmp_path: Path) -> None:
    left = _write_run(tmp_path, "left", _run_result(run_id="run-a"))
    right = _write_run(tmp_path, "right", _run_result(run_id="run-b"))

    too_low = runner.invoke(
        app, ["compare", str(left), str(right), "--bootstrap-samples", "50", "--seed", "1"]
    )
    assert too_low.exit_code == 2

    too_high = runner.invoke(
        app, ["compare", str(left), str(right), "--bootstrap-samples", "20000", "--seed", "1"]
    )
    assert too_high.exit_code == 2


def test_compare_missing_run_file_is_invalid_input(tmp_path: Path) -> None:
    right = _write_run(tmp_path, "right", _run_result(run_id="run-b"))
    result = runner.invoke(app, ["compare", str(tmp_path / "nope.json"), str(right), "--seed", "1"])
    assert result.exit_code == 2


# --- compare --allow-cross-environment: opt-in cross-environment override (ADR-0015) ---


def test_compare_environment_fingerprint_mismatch_is_gated_by_default(tmp_path: Path) -> None:
    left = _write_run(
        tmp_path,
        "left",
        _run_result(run_id="run-a", environment_fingerprint="sha256:env-aaaa"),
    )
    right = _write_run(
        tmp_path,
        "right",
        _run_result(run_id="run-b", environment_fingerprint="sha256:env-bbbb"),
    )

    result = runner.invoke(app, ["compare", str(left), str(right), "--seed", "1"])
    assert result.exit_code == 2
    assert "incompatible_runs" in result.stdout
    assert "environment fingerprint" in result.stdout


def test_compare_allow_cross_environment_waives_fingerprint_mismatch(tmp_path: Path) -> None:
    left = _write_run(
        tmp_path,
        "left",
        _run_result(run_id="run-a", environment_fingerprint="sha256:env-aaaa"),
    )
    right = _write_run(
        tmp_path,
        "right",
        _run_result(run_id="run-b", environment_fingerprint="sha256:env-bbbb"),
    )

    result = runner.invoke(
        app,
        ["compare", str(left), str(right), "--seed", "1", "--allow-cross-environment"],
    )
    assert result.exit_code == 0, result.stdout
    assert "waived" in result.stdout.lower()
    assert "environment_fingerprint" in result.stdout


def test_compare_allow_cross_environment_json_output_carries_waived_fields(
    tmp_path: Path,
) -> None:
    left = _write_run(
        tmp_path,
        "left",
        _run_result(run_id="run-a", environment_fingerprint="sha256:env-aaaa"),
    )
    right = _write_run(
        tmp_path,
        "right",
        _run_result(run_id="run-b", environment_fingerprint="sha256:env-bbbb"),
    )

    result = runner.invoke(
        app,
        [
            "compare",
            str(left),
            str(right),
            "--seed",
            "1",
            "--allow-cross-environment",
            "--format",
            "json",
        ],
    )
    assert result.exit_code == 0, result.stdout
    payload = json.loads(result.stdout)
    assert payload["waived_provenance_fields"] == ["environment_fingerprint"]


def test_compare_allow_cross_environment_still_gates_non_waivable_mismatch(
    tmp_path: Path,
) -> None:
    # This proves the override is scoped narrowly, right at the CLI
    # boundary: --allow-cross-environment only waives the one kind of
    # mismatch it's meant for (the "environment fingerprint" -- a hash
    # summarizing things like OS/dependency versions, which can validly
    # differ between machines without invalidating the comparison). A
    # *different* kind of mismatch -- the dataset revision itself being
    # different -- is never waivable, so the command still exits 2 (its
    # "incompatible runs" error) even with the flag set.
    left = _write_run(
        tmp_path,
        "left",
        _run_result(
            run_id="run-a",
            dataset_revision="rev-abc",
            environment_fingerprint="sha256:env-aaaa",
        ),
    )
    right = _write_run(
        tmp_path,
        "right",
        _run_result(
            run_id="run-b",
            dataset_revision="rev-def",
            environment_fingerprint="sha256:env-bbbb",
        ),
    )

    result = runner.invoke(
        app,
        ["compare", str(left), str(right), "--seed", "1", "--allow-cross-environment"],
    )
    assert result.exit_code == 2
    assert "dataset revision" in result.stdout
    assert "environment fingerprint" not in result.stdout


def test_compare_html_format_writes_diff_report_and_redacts_both_runs(tmp_path: Path) -> None:
    secret_left = "sk-live_abcDEF0123456789"
    secret_right = "hf_AbCdEfGh0123456789"
    left_run = _run_result(run_id="run-base", passed_flags=(True, False))
    right_run = _run_result(run_id="run-cand", passed_flags=(False, True))

    assert left_run.samples[0].grade is not None
    assert right_run.samples[0].grade is not None
    left_run = left_run.model_copy(
        update={
            "samples": (
                left_run.samples[0].model_copy(
                    update={
                        "execution": left_run.samples[0].execution.model_copy(
                            update={"output": {"answer": f"token={secret_left}"}}
                        )
                    }
                ),
                *left_run.samples[1:],
            )
        }
    )
    right_run = right_run.model_copy(
        update={
            "samples": (
                right_run.samples[0].model_copy(
                    update={
                        "execution": right_run.samples[0].execution.model_copy(
                            update={"output": {"answer": f"token={secret_right}"}}
                        )
                    }
                ),
                *right_run.samples[1:],
            )
        }
    )

    left_path = _write_run(tmp_path, "left", left_run)
    right_path = _write_run(tmp_path, "right", right_run)
    out_html = tmp_path / "diff.html"

    result = runner.invoke(
        app,
        [
            "compare",
            str(left_path),
            str(right_path),
            "--bootstrap-samples",
            "200",
            "--seed",
            "7",
            "--format",
            "html",
            "--output",
            str(out_html),
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert out_html.exists()
    content = out_html.read_text(encoding="utf-8")
    assert "run-base" in content
    assert "run-cand" in content
    assert "http://" not in content
    assert "https://" not in content
    assert secret_left not in content
    assert secret_right not in content


def test_compare_html_enforces_provenance_gates_and_invalid_format(tmp_path: Path) -> None:
    left_path = _write_run(
        tmp_path, "left", _run_result(run_id="run-base", passed_flags=(True, True, True, True))
    )
    regressed_path = _write_run(
        tmp_path,
        "regressed",
        _run_result(run_id="run-reg", passed_flags=(False, False, False, False)),
    )
    incompat_path = _write_run(
        tmp_path, "incompat", _run_result(run_id="run-bad", dataset_revision="rev-other")
    )

    # Provenance mismatch still exits 2 and does not write output
    missing_out = tmp_path / "should_not_exist.html"
    incompat = runner.invoke(
        app,
        [
            "compare",
            str(left_path),
            str(incompat_path),
            "--format",
            "html",
            "--output",
            str(missing_out),
        ],
    )
    assert incompat.exit_code == 2
    assert not missing_out.exists()

    # Invalid format exits 2
    bad_fmt = runner.invoke(
        app, ["compare", str(left_path), str(regressed_path), "--format", "xml"]
    )
    assert bad_fmt.exit_code == 2

    # Regression gate breach exits 6 while writing the HTML diff report
    gate_fail_out = tmp_path / "gate_fail.html"
    gate_fail = runner.invoke(
        app,
        [
            "compare",
            str(left_path),
            str(regressed_path),
            "--seed",
            "0",
            "--max-regression",
            "0.05",
            "--format",
            "html",
            "--output",
            str(gate_fail_out),
        ],
    )
    assert gate_fail.exit_code == 6, gate_fail.stdout
    assert "gate: FAIL" in gate_fail.stdout
    assert gate_fail_out.exists()
    assert "Regression Gate FAIL" in gate_fail_out.read_text(encoding="utf-8")

    # Passing gate with default output path exits 0
    gate_pass = runner.invoke(
        app,
        [
            "compare",
            str(left_path),
            str(left_path),
            "--seed",
            "0",
            "--max-regression",
            "0.05",
            "--format",
            "html",
        ],
    )
    assert gate_pass.exit_code == 0, gate_pass.stdout
    assert "gate: PASS" in gate_pass.stdout
    assert (tmp_path / "left-vs-left.html").exists()


# --- report (plan Task 14 Step 10) ------------------------------------------


def test_report_regenerates_jsonl(tmp_path: Path) -> None:
    source = _write_run(tmp_path, "run", _run_result(run_id="run-a"))
    destination = tmp_path / "out.jsonl"
    result = runner.invoke(
        app, ["report", str(source), "--format", "jsonl", "--output", str(destination)]
    )
    assert result.exit_code == 0, result.stdout
    assert destination.exists()
    lines = destination.read_text(encoding="utf-8").strip().splitlines()
    # A JSONL report (one JSON object per line) always has this fixed shape:
    # one header line, then one line per sample, then one trailer line. This
    # fixture has 2 samples, so 1 (header) + 2 (samples) + 1 (trailer) = 4.
    assert len(lines) == 4
    header = json.loads(lines[0])
    assert header["record_type"] == "header"
    assert header["run_id"] == "run-a"


def test_report_regenerates_markdown(tmp_path: Path) -> None:
    source = _write_run(tmp_path, "run", _run_result(run_id="run-a"))
    destination = tmp_path / "out.md"
    result = runner.invoke(
        app, ["report", str(source), "--format", "markdown", "--output", str(destination)]
    )
    assert result.exit_code == 0, result.stdout
    content = destination.read_text(encoding="utf-8")
    assert "# Evaluation Run" in content
    assert "run-a" in content


def test_report_regenerates_self_contained_html(tmp_path: Path) -> None:
    source = _write_run(tmp_path, "run", _run_result(run_id="run-a"))
    destination = tmp_path / "out.html"
    result = runner.invoke(
        app, ["report", str(source), "--format", "html", "--output", str(destination)]
    )
    assert result.exit_code == 0, result.stdout
    content = destination.read_text(encoding="utf-8")
    assert "<html" in content.lower()
    # "Self-contained" means the HTML never references anything over the
    # network -- no remote <script>, <link rel="stylesheet">, or web font
    # URLs -- so checking that there's no http(s):// URL anywhere is a good
    # proxy for that: the whole report has to work with no internet access.
    assert "http://" not in content
    assert "https://" not in content


def _with_leaky_evidence(run: EvalRunResult, value: str) -> EvalRunResult:
    """Return a copy of ``run`` with a credential-shaped string (something
    that looks like a real secret/API key) planted inside one grade's
    evidence, so a test can check whether redaction catches it.
    """
    first = run.samples[0]
    assert first.grade is not None
    grade = first.grade.model_copy(update={"evidence": {"note": value}})
    sample = first.model_copy(update={"grade": grade})
    return run.model_copy(update={"samples": (sample, *run.samples[1:])})


def test_report_applies_default_redaction_to_regenerated_output(tmp_path: Path) -> None:
    leaky = _with_leaky_evidence(
        _run_result(run_id="run-a"),
        "captured header Authorization: Bearer hf_AbCdEf0123456789XYZq",
    )
    source = _write_run(tmp_path, "run", leaky)
    assert "hf_AbCdEf0123456789XYZq" in source.read_text(encoding="utf-8")

    destination = tmp_path / "out.jsonl"
    result = runner.invoke(
        app, ["report", str(source), "--format", "jsonl", "--output", str(destination)]
    )
    assert result.exit_code == 0, result.stdout
    regenerated = destination.read_text(encoding="utf-8")
    assert "hf_AbCdEf0123456789XYZq" not in regenerated
    assert "[REDACTED]" in regenerated


def test_run_canonical_json_is_redacted_before_reaching_disk(tmp_path: Path) -> None:
    leaky = _with_leaky_evidence(_run_result(run_id="run-a"), "token=sk-live_abcDEF0123456789")
    written = write_canonical_report(leaky, tmp_path)
    assert written == tmp_path / "run-a.json"
    text = written.read_text(encoding="utf-8")
    assert "sk-live_abcDEF0123456789" not in text
    assert "[REDACTED]" in text


def test_report_missing_run_file_is_invalid_input(tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        [
            "report",
            str(tmp_path / "nope.json"),
            "--format",
            "jsonl",
            "--output",
            str(tmp_path / "x.jsonl"),
        ],
    )
    assert result.exit_code == 2


# --- Story 2.3 (risk R-002): credential-hook secrets resolve but never persist ---
#
# This is the CLI-facing half of Story 2.3. A "credential hook" lets a
# manifest reference a secret (like an API key) by naming an environment
# variable, instead of writing the secret's actual value into the config
# file. ``build_target_for_document`` is where that hook actually gets
# resolved: internally, ``_load_http_target`` reads
# ``os.environ.get(credential_hook)`` at build time to fetch the real
# value. These tests set the hook's env var to a "sentinel" secret (an
# obviously-fake value used only so a test can check whether it leaks) and
# confirm two things: building the target must not write that resolved
# value back into the document, and the run's canonical report (the
# standard JSON output written to disk) must never contain it either. (The
# other half of Story 2.3 -- making sure the secret never gets persisted
# into a saved *manifest* -- is covered in ``tests/unit/test_manifest.py``;
# redacting the secret out of *recorded HTTP evidence* is covered in
# ``tests/unit/targets/test_http_target.py``.)

_CRED_HOOK_SECRET = "hook-secret-XYZZY-do-not-persist"
_CRED_HOOK_ENV_NAME = "AGENTIC_EVALKIT_TEST_CLI_CRED_HOOK"


def _http_hook_document() -> ManifestDocument:
    manifest = EvalRunManifest(
        run_name="http-hook-run",
        dataset_ref=DatasetRef(provider="huggingface", dataset_id="openai/gsm8k"),
        adapter="gsm8k@1",
        grader="normalized-exact@1",
        target_name="cli-target",
    )
    return ManifestDocument(
        manifest=manifest,
        target=HttpTargetConfig(
            url="https://example.test/eval", credential_hook=_CRED_HOOK_ENV_NAME
        ),
    )


def test_building_target_resolves_hook_without_persisting_the_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Building the target (through the same code path the CLI uses) reads
    the hook's environment variable -- this is the one real place the
    secret actually gets resolved -- but the source document is left
    carrying only the hook's *name*. The resolved secret value itself never
    lands on the document or the manifest.
    """
    monkeypatch.setenv(_CRED_HOOK_ENV_NAME, _CRED_HOOK_SECRET)
    document = _http_hook_document()

    target = build_target_for_document(document)
    try:
        assert isinstance(target, HttpTarget)
        # Confirm resolution actually happened (not just that the code didn't
        # crash): the hook's env var was read at build time, and the
        # resolved secret reached the target's header provider -- the piece
        # that would generate a real "Authorization: Bearer <token>" header
        # on an actual request. Without this check, the test could pass even
        # if the target silently never resolved the hook at all.
        header_provider = target._headers  # type: ignore[attr-defined]
        assert header_provider is not None
        resolved_headers = header_provider()
        assert _CRED_HOOK_SECRET in resolved_headers["Authorization"]
        # ...yet the document that produced the target is unchanged: it
        # references only the hook name and never the resolved secret value.
        assert isinstance(document.target, HttpTargetConfig)
        assert document.target.credential_hook == _CRED_HOOK_ENV_NAME
        serialized = document.model_dump_json()
        assert _CRED_HOOK_ENV_NAME in serialized
        assert _CRED_HOOK_SECRET not in serialized
    finally:
        # build_target_for_document creates its own httpx (HTTP client
        # library) client under the hood; this closes it afterward so Python
        # doesn't emit an "unclosed client" ResourceWarning into the test
        # suite's output. Using getattr() (instead of target._client
        # directly) means that if one of the assertions above already
        # failed, this cleanup step can't itself blow up with an unrelated
        # AttributeError and hide the real failure.
        client = getattr(target, "_client", None)
        if client is not None:
            asyncio.run(client.aclose())


# --- Offline CLI coverage (ADR-0010; plan Task 2 Step 3) --------------------
#
# Below is a "loopback-allowlisting socket guard": a test helper that blocks
# every outbound network connection except to loopback addresses
# (127.0.0.1, ::1, "localhost"), so a test can prove it made zero real
# network calls while still letting Python's own local plumbing work. This
# is duplicated here (not imported) from
# ``tests/unit/datasets/test_offline_socket_guard.py``, which has a more
# heavily commented version -- see that module for the full two-round
# Windows debugging story. In short: a naive "block every socket call"
# guard breaks ``pytest-asyncio``'s own event-loop setup on Windows,
# because Windows' ``ProactorEventLoop`` implements ``socketpair()`` (a
# pair of connected sockets asyncio uses internally) by making a real
# loopback connection under the hood -- blocking that call breaks
# pytest-asyncio itself, not just this test. This guard is kept local to
# this module instead of being shared through a new ``conftest.py``
# fixture, matching this test suite's existing convention that each module
# is self-sufficient (no cross-module fixture sharing exists anywhere else
# in ``tests/``).

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})


def _is_loopback_address(address: object) -> bool:
    if isinstance(address, tuple) and len(address) >= 2 and isinstance(address[0], str):
        return address[0] in _LOOPBACK_HOSTS
    return False


def _raise_unless_loopback(real: Any) -> Any:
    def _guarded(self: socket.socket, address: object, *args: Any, **kwargs: Any) -> Any:
        if _is_loopback_address(address):
            return real(self, address, *args, **kwargs)
        raise AssertionError(
            f"outbound network connection attempted during a --offline CLI "
            f"invocation (target={address!r})"
        )

    return _guarded


@pytest.fixture
def _forbid_outbound_network(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(socket.socket, "connect", _raise_unless_loopback(socket.socket.connect))
    monkeypatch.setattr(
        socket.socket, "connect_ex", _raise_unless_loopback(socket.socket.connect_ex)
    )


def _local_gsm8k_style_manifest_path(tmp_path: Path) -> Path:
    """Write a local, GSM8K-shaped dataset file plus a manifest that points at it.

    ("GSM8K" is a well-known dataset of grade-school math word problems,
    often used as a benchmark for whether a system produces the right
    numeric answer; "shaped like GSM8K" here just means the file has the
    same question/answer JSON structure.)

    This mirrors what ``agentic-evalkit init --preset gsm8k`` would
    generate, except with ``dataset_ref.provider = "local"`` instead of
    ``"huggingface"``. That swap matters: it means the code path under test
    is a real (non-fake)
    :class:`~agentic_evalkit.datasets.local.LocalDatasetProvider`, reached
    through the CLI's real ``build_catalog`` -- not a canned test double
    standing in for it. Returns the path to the written manifest YAML file.
    """
    dataset_path = tmp_path / "gsm8k_local.jsonl"
    dataset_path.write_text('{"question":"2+2?","answer":"work\\n#### 4"}\n')
    manifest = EvalRunManifest(
        run_name="local-offline-quickstart",
        dataset_ref=DatasetRef(provider="local", dataset_id=str(dataset_path)),
        adapter="gsm8k@1",
        grader="normalized-exact@1",
        target_name="cli-target",
        attempts=1,
        timeout_seconds=30.0,
        concurrency=1,
    )
    document = ManifestDocument(
        manifest=manifest,
        target=CallableTargetConfig(
            import_string="agentic_evalkit.examples.zero_target:zero_target"
        ),
    )
    manifest_path = tmp_path / "eval.yaml"
    manifest_path.write_text(dump_manifest(document), encoding="utf-8")
    return manifest_path


def test_canonical_report_of_a_hook_run_contains_no_resolved_secret(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A canonical (the run's standard, on-disk JSON) report whose manifest
    *references the hook by name* -- here, via ``run_name``, an ordinary
    free-text field -- records that hook's NAME but never the resolved
    secret VALUE, even though the hook's environment variable is set while
    the report gets written.

    Putting the hook's name into the serialized report is what makes this a
    meaningful test rather than a trivial one: the persisted bytes provably
    do carry a hook-related reference, so if the pipeline ever actually
    resolved the secret and wrote it to disk, it plausibly *could* show up
    right there -- and it must not. What this test does *not* cover: the
    actual environment-variable resolution path inside
    ``_load_http_target`` (that's exercised separately, by
    ``test_building_target_resolves_hook_without_persisting_the_secret``
    above). Here the run result is built directly in Python, so no hook
    resolution actually runs -- this test only checks what gets
    *persisted*.
    """
    monkeypatch.setenv(_CRED_HOOK_ENV_NAME, _CRED_HOOK_SECRET)
    base = _run_result(run_id="hook-run")
    hook_referencing_manifest = base.manifest.model_copy(
        update={"run_name": f"hook-run-using-{_CRED_HOOK_ENV_NAME}"}
    )
    run = base.model_copy(update={"manifest": hook_referencing_manifest})

    written = write_canonical_report(run, tmp_path)
    text = written.read_text(encoding="utf-8")
    # The report carries the hook NAME (proving it can carry hook-related
    # text)...
    assert _CRED_HOOK_ENV_NAME in text
    # ...but never the resolved secret VALUE.
    assert _CRED_HOOK_SECRET not in text


def test_cli_run_supports_repeatable_sample_id_filter_and_offset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset_path = tmp_path / "gsm8k_multi.jsonl"
    dataset_path.write_text(
        "\n".join(
            [
                '{"question":"q0","answer":"work\\n#### 0"}',
                '{"question":"q1","answer":"work\\n#### 1"}',
                '{"question":"q2","answer":"work\\n#### 2"}',
                '{"question":"q3","answer":"work\\n#### 3"}',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    manifest = EvalRunManifest(
        run_name="cli-selection-test",
        dataset_ref=DatasetRef(provider="local", dataset_id=str(dataset_path)),
        adapter="gsm8k@1",
        grader="normalized-exact@1",
        target_name="cli-target",
        attempts=1,
        timeout_seconds=30.0,
        concurrency=1,
    )
    document = ManifestDocument(
        manifest=manifest,
        target=CallableTargetConfig(
            import_string="agentic_evalkit.examples.zero_target:zero_target"
        ),
    )
    manifest_path = tmp_path / "eval.yaml"
    manifest_path.write_text(dump_manifest(document), encoding="utf-8")

    local_catalog = DatasetCatalog(
        providers={"local": LocalDatasetProvider(allowed_roots=(tmp_path,))},
        builtin_provider_names=(),
    )
    monkeypatch.setattr(cli_runs, "build_catalog", lambda *, offline: local_catalog)

    out_ids = tmp_path / "out_ids"
    id_run = runner.invoke(
        app,
        [
            "run",
            str(manifest_path),
            "--sample-id",
            "gsm8k:3",
            "--sample-id",
            "gsm8k:1",
            "--output-dir",
            str(out_ids),
            "--yes",
        ],
    )
    assert id_run.exit_code == 0, id_run.stdout
    assert "sample_ids=gsm8k:3,gsm8k:1" in id_run.stdout
    id_reports = list(out_ids.glob("*.json"))
    assert len(id_reports) == 1
    id_payload = json.loads(id_reports[0].read_text(encoding="utf-8"))
    assert [s["sample"]["sample_id"] for s in id_payload["samples"]] == ["gsm8k:1", "gsm8k:3"]

    out_filter = tmp_path / "out_filter"
    filter_run = runner.invoke(
        app,
        [
            "run",
            str(manifest_path),
            "--filter",
            "sample_id in (gsm8k:0, gsm8k:2, gsm8k:3)",
            "--offset",
            "1",
            "--limit",
            "1",
            "--output-dir",
            str(out_filter),
            "--yes",
        ],
    )
    assert filter_run.exit_code == 0, filter_run.stdout
    assert "filter='sample_id in (gsm8k:0, gsm8k:2, gsm8k:3)'" in filter_run.stdout
    assert "offset=1" in filter_run.stdout
    filter_reports = list(out_filter.glob("*.json"))
    assert len(filter_reports) == 1
    filter_payload = json.loads(filter_reports[0].read_text(encoding="utf-8"))
    assert [s["sample"]["sample_id"] for s in filter_payload["samples"]] == ["gsm8k:2"]

    bad_filter = runner.invoke(
        app,
        [
            "run",
            str(manifest_path),
            "--filter",
            "unknown_field=foo",
            "--output-dir",
            str(tmp_path / "out_bad"),
            "--yes",
        ],
    )
    assert bad_filter.exit_code != 0

    missing_id = runner.invoke(
        app,
        [
            "run",
            str(manifest_path),
            "--sample-id",
            "gsm8k:999",
            "--output-dir",
            str(tmp_path / "out_missing"),
            "--yes",
        ],
    )
    assert missing_id.exit_code != 0


def test_cli_run_shuffle_and_shuffle_seed_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import random

    dataset_path = tmp_path / "gsm8k.jsonl"
    dataset_path.write_text(
        "\n".join(
            [
                '{"question":"q0","answer":"work\\n#### 0"}',
                '{"question":"q1","answer":"work\\n#### 1"}',
                '{"question":"q2","answer":"work\\n#### 2"}',
                '{"question":"q3","answer":"work\\n#### 3"}',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    manifest = EvalRunManifest(
        run_name="cli-shuffle-test",
        dataset_ref=DatasetRef(provider="local", dataset_id=str(dataset_path)),
        adapter="gsm8k@1",
        grader="normalized-exact@1",
        target_name="cli-target",
        sampling=SamplingPolicy(seed=11, attempts=1),
        attempts=1,
        timeout_seconds=30.0,
        concurrency=1,
    )
    document = ManifestDocument(
        manifest=manifest,
        target=CallableTargetConfig(
            import_string="agentic_evalkit.examples.zero_target:zero_target"
        ),
    )
    manifest_path = tmp_path / "eval.yaml"
    manifest_path.write_text(dump_manifest(document), encoding="utf-8")

    local_catalog = DatasetCatalog(
        providers={"local": LocalDatasetProvider(allowed_roots=(tmp_path,))},
        builtin_provider_names=(),
    )
    monkeypatch.setattr(cli_runs, "build_catalog", lambda *, offline: local_catalog)

    expected_42 = ["gsm8k:0", "gsm8k:1", "gsm8k:2", "gsm8k:3"]
    random.Random(42).shuffle(expected_42)  # noqa: S311 -- deterministic test fixture

    out_shuffled = tmp_path / "out_shuffled"
    shuffled_run = runner.invoke(
        app,
        [
            "run",
            str(manifest_path),
            "--shuffle",
            "--shuffle-seed",
            "42",
            "--limit",
            "2",
            "--output-dir",
            str(out_shuffled),
            "--yes",
        ],
    )
    assert shuffled_run.exit_code == 0, shuffled_run.stdout
    assert "shuffle=true" in shuffled_run.stdout
    assert "shuffle_seed=42" in shuffled_run.stdout
    shuffled_payload = json.loads(next(out_shuffled.glob("*.json")).read_text(encoding="utf-8"))
    assert [s["sample"]["sample_id"] for s in shuffled_payload["samples"]] == expected_42[:2]

    # Passing --shuffle-seed alone implies --shuffle.
    out_seed_only = tmp_path / "out_seed_only"
    seed_only_run = runner.invoke(
        app,
        [
            "run",
            str(manifest_path),
            "--shuffle-seed",
            "42",
            "--limit",
            "2",
            "--output-dir",
            str(out_seed_only),
            "--yes",
        ],
    )
    assert seed_only_run.exit_code == 0, seed_only_run.stdout
    assert "shuffle=true" in seed_only_run.stdout
    assert "shuffle_seed=42" in seed_only_run.stdout
    seed_only_payload = json.loads(next(out_seed_only.glob("*.json")).read_text(encoding="utf-8"))
    assert [s["sample"]["sample_id"] for s in seed_only_payload["samples"]] == expected_42[:2]

    # Passing --shuffle without --shuffle-seed falls back to sampling.seed (11) in preflight.
    out_fallback = tmp_path / "out_fallback"
    fallback_run = runner.invoke(
        app,
        [
            "run",
            str(manifest_path),
            "--shuffle",
            "--output-dir",
            str(out_fallback),
            "--yes",
        ],
    )
    assert fallback_run.exit_code == 0, fallback_run.stdout
    assert "shuffle=true" in fallback_run.stdout
    assert "shuffle_seed=11" in fallback_run.stdout

    # Passing --no-shuffle overrides a shuffled manifest and clears its shuffle_seed.
    shuffled_manifest = manifest.model_copy(
        update={"selection": DatasetSelection(shuffle=True, shuffle_seed=42)}
    )
    shuffled_manifest_path = tmp_path / "eval_shuffled.yaml"
    shuffled_manifest_path.write_text(
        dump_manifest(document.model_copy(update={"manifest": shuffled_manifest})),
        encoding="utf-8",
    )
    out_no_shuffle = tmp_path / "out_no_shuffle"
    no_shuffle_run = runner.invoke(
        app,
        [
            "run",
            str(shuffled_manifest_path),
            "--no-shuffle",
            "--output-dir",
            str(out_no_shuffle),
            "--yes",
        ],
    )
    assert no_shuffle_run.exit_code == 0, no_shuffle_run.stdout
    assert "shuffle=true" not in no_shuffle_run.stdout
    no_shuffle_payload = json.loads(next(out_no_shuffle.glob("*.json")).read_text(encoding="utf-8"))
    assert [s["sample"]["sample_id"] for s in no_shuffle_payload["samples"]] == [
        "gsm8k:0",
        "gsm8k:1",
        "gsm8k:2",
        "gsm8k:3",
    ]
    assert no_shuffle_payload["manifest"]["selection"]["shuffle"] is False
    assert no_shuffle_payload["manifest"]["selection"]["shuffle_seed"] is None

    # Combining --no-shuffle with --shuffle-seed fails fast.
    conflict_run = runner.invoke(
        app,
        [
            "run",
            str(manifest_path),
            "--no-shuffle",
            "--shuffle-seed",
            "42",
            "--output-dir",
            str(tmp_path / "out_conflict"),
            "--yes",
        ],
    )
    assert conflict_run.exit_code != 0


# --- init --template and custom target scaffolding --------------------------


def test_init_local_qa_template_callable_end_to_end_offline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delitem(sys.modules, "starter_target", raising=False)
    monkeypatch.setattr(cli_runs, "build_catalog", lambda *, offline: _local_only_catalog(tmp_path))

    created = runner.invoke(app, ["init", "--template", "local-qa", "--output", "eval.yaml"])
    assert created.exit_code == 0, created.stdout
    assert "eval.yaml" in created.stdout
    assert "questions.jsonl" in created.stdout
    assert "starter_target.py" in created.stdout
    assert "agentic-evalkit run eval.yaml --yes" in created.stdout

    assert (tmp_path / "eval.yaml").is_file()
    assert (tmp_path / "questions.jsonl").is_file()
    assert (tmp_path / "starter_target.py").is_file()

    doc = load_manifest(tmp_path / "eval.yaml")
    assert doc.manifest.dataset_ref.provider == "local"
    assert doc.manifest.dataset_ref.dataset_id == "questions.jsonl"
    assert doc.manifest.adapter == "field-map@1"
    assert doc.manifest.grader == "normalized-exact@1"
    assert doc.field_map is not None
    assert isinstance(doc.target, CallableTargetConfig)
    assert doc.target.import_string == "starter_target:starter_target"

    validated = runner.invoke(app, ["validate", "eval.yaml"])
    assert validated.exit_code == 0, validated.stdout

    out_dir = tmp_path / "results"
    ran = runner.invoke(app, ["run", "eval.yaml", "--output-dir", str(out_dir), "--yes"])
    assert ran.exit_code == 0, ran.stdout

    reports = list(out_dir.glob("*.json"))
    assert len(reports) == 1
    payload = json.loads(reports[0].read_text(encoding="utf-8"))
    assert payload["summary"]["total"] == 3
    assert payload["summary"]["passed"] == 3
    assert payload["summary"]["failed"] == 0


def test_init_local_qa_template_subprocess_end_to_end_offline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli_runs, "build_catalog", lambda *, offline: _local_only_catalog(tmp_path))

    created = runner.invoke(
        app,
        ["init", "--template", "local-qa", "--output", "eval.yaml", "--target-kind", "subprocess"],
    )
    assert created.exit_code == 0, created.stdout
    assert (tmp_path / "starter_target.py").is_file()

    doc = load_manifest(tmp_path / "eval.yaml")
    assert isinstance(doc.target, SubprocessTargetConfig)
    assert doc.target.argv[-1] == "starter_target.py"

    validated = runner.invoke(app, ["validate", "eval.yaml"])
    assert validated.exit_code == 0, validated.stdout

    out_dir = tmp_path / "results"
    ran = runner.invoke(app, ["run", "eval.yaml", "--output-dir", str(out_dir), "--yes"])
    assert ran.exit_code == 0, ran.stdout

    reports = list(out_dir.glob("*.json"))
    assert len(reports) == 1
    payload = json.loads(reports[0].read_text(encoding="utf-8"))
    assert payload["summary"]["total"] == 3
    assert payload["summary"]["passed"] == 3
    assert payload["summary"]["failed"] == 0


def test_init_local_qa_template_in_subdirectory_keeps_relative_dataset_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delitem(sys.modules, "starter_target", raising=False)
    monkeypatch.setattr(cli_runs, "build_catalog", lambda *, offline: _local_only_catalog(tmp_path))

    created = runner.invoke(app, ["init", "--template", "local-qa", "--output", "nested/eval.yaml"])
    assert created.exit_code == 0, created.stdout

    doc = load_manifest(tmp_path / "nested" / "eval.yaml")
    assert doc.manifest.dataset_ref.dataset_id == "nested/questions.jsonl"

    out_dir = tmp_path / "results"
    ran = runner.invoke(app, ["run", "nested/eval.yaml", "--output-dir", str(out_dir), "--yes"])
    assert ran.exit_code == 0, ran.stdout
    reports = list(out_dir.glob("*.json"))
    assert len(reports) == 1
    payload = json.loads(reports[0].read_text(encoding="utf-8"))
    assert payload["summary"]["passed"] == 3


def test_init_local_qa_template_with_explicit_targets_skips_starter_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)

    http_dir = tmp_path / "http_case"
    http_res = runner.invoke(
        app,
        [
            "init",
            "--template",
            "local-qa",
            "--output",
            str(http_dir / "eval.yaml"),
            "--target-kind",
            "http",
            "--target-url",
            "https://agent.example.com/eval",
            "--credential-hook",
            "AGENTIC_EVALKIT_AGENT_TOKEN",
        ],
    )
    assert http_res.exit_code == 0, http_res.stdout
    assert not (http_dir / "starter_target.py").exists()
    http_raw = (http_dir / "eval.yaml").read_text(encoding="utf-8")
    assert "${" not in http_raw
    http_doc = load_manifest(http_dir / "eval.yaml")
    assert isinstance(http_doc.target, HttpTargetConfig)
    assert http_doc.target.url == "https://agent.example.com/eval"
    assert http_doc.target.credential_hook == "AGENTIC_EVALKIT_AGENT_TOKEN"

    callable_dir = tmp_path / "callable_case"
    callable_res = runner.invoke(
        app,
        [
            "init",
            "--template",
            "local-qa",
            "--output",
            str(callable_dir / "eval.yaml"),
            "--target-kind",
            "callable",
            "--target-callable",
            "agentic_evalkit.examples.zero_target:zero_target",
        ],
    )
    assert callable_res.exit_code == 0, callable_res.stdout
    assert not (callable_dir / "starter_target.py").exists()
    callable_doc = load_manifest(callable_dir / "eval.yaml")
    assert isinstance(callable_doc.target, CallableTargetConfig)
    assert callable_doc.target.import_string == "agentic_evalkit.examples.zero_target:zero_target"

    sub_dir = tmp_path / "sub_case"
    sub_res = runner.invoke(
        app,
        [
            "init",
            "--template",
            "local-qa",
            "--output",
            str(sub_dir / "eval.yaml"),
            "--target-kind",
            "subprocess",
            "--target-cmd",
            "python my_agent.py --mode fast",
        ],
    )
    assert sub_res.exit_code == 0, sub_res.stdout
    assert not (sub_dir / "starter_target.py").exists()
    sub_doc = load_manifest(sub_dir / "eval.yaml")
    assert isinstance(sub_doc.target, SubprocessTargetConfig)
    assert sub_doc.target.argv == ("python", "my_agent.py", "--mode", "fast")

    inferred_dir = tmp_path / "inferred_case"
    inferred_res = runner.invoke(
        app,
        [
            "init",
            "--template",
            "local-qa",
            "--output",
            str(inferred_dir / "eval.yaml"),
            "--target-url",
            "https://agent.example.com/eval",
        ],
    )
    assert inferred_res.exit_code == 0, inferred_res.stdout
    inferred_doc = load_manifest(inferred_dir / "eval.yaml")
    assert isinstance(inferred_doc.target, HttpTargetConfig)
    assert inferred_doc.target.credential_hook is None


def test_init_preset_preserves_defaults_and_supports_custom_targets(tmp_path: Path) -> None:
    for preset_name in ("gsm8k", "swe-bench-verified"):
        out = tmp_path / f"{preset_name}.yaml"
        res = runner.invoke(app, ["init", "--preset", preset_name, "--output", str(out)])
        assert res.exit_code == 0, res.stdout
        doc = load_manifest(out)
        assert isinstance(doc.target, CallableTargetConfig)
        assert doc.target.import_string == "agentic_evalkit.examples.zero_target:zero_target"

    callable_out = tmp_path / "preset-callable.yaml"
    res_callable = runner.invoke(
        app,
        [
            "init",
            "--preset",
            "gsm8k",
            "--output",
            str(callable_out),
            "--target-kind",
            "callable",
            "--target-callable",
            "my_pkg.agent:solve",
        ],
    )
    assert res_callable.exit_code == 0, res_callable.stdout
    assert load_manifest(callable_out).target == CallableTargetConfig(
        import_string="my_pkg.agent:solve"
    )

    sub_out = tmp_path / "preset-sub.yaml"
    res_sub = runner.invoke(
        app,
        [
            "init",
            "--preset",
            "gsm8k",
            "--output",
            str(sub_out),
            "--target-kind",
            "subprocess",
            "--target-cmd",
            "python solver.py",
        ],
    )
    assert res_sub.exit_code == 0, res_sub.stdout
    assert load_manifest(sub_out).target == SubprocessTargetConfig(argv=("python", "solver.py"))

    http_out = tmp_path / "preset-http.yaml"
    res_http = runner.invoke(
        app,
        [
            "init",
            "--preset",
            "gsm8k",
            "--output",
            str(http_out),
            "--target-kind",
            "http",
            "--target-url",
            "https://agent.example.com/eval",
            "--credential-hook",
            "AGENTIC_EVALKIT_AGENT_TOKEN",
        ],
    )
    assert res_http.exit_code == 0, res_http.stdout
    assert load_manifest(http_out).target == HttpTargetConfig(
        url="https://agent.example.com/eval",
        credential_hook="AGENTIC_EVALKIT_AGENT_TOKEN",
    )


def test_init_overwrite_guard_checks_all_planned_files_and_supports_force(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)

    questions = tmp_path / "questions.jsonl"
    questions.write_text('{"id": "keep"}\n', encoding="utf-8")
    blocked = runner.invoke(app, ["init", "--template", "local-qa", "--output", "eval.yaml"])
    assert blocked.exit_code == 2
    assert "questions.jsonl" in blocked.stdout
    assert not (tmp_path / "eval.yaml").exists()
    assert not (tmp_path / "starter_target.py").exists()
    assert questions.read_text(encoding="utf-8") == '{"id": "keep"}\n'

    questions.unlink()
    starter = tmp_path / "starter_target.py"
    starter.write_text("# keep\n", encoding="utf-8")
    blocked_starter = runner.invoke(
        app, ["init", "--template", "local-qa", "--output", "eval.yaml"]
    )
    assert blocked_starter.exit_code == 2
    assert "starter_target.py" in blocked_starter.stdout
    assert not (tmp_path / "eval.yaml").exists()
    assert not (tmp_path / "questions.jsonl").exists()
    assert starter.read_text(encoding="utf-8") == "# keep\n"

    forced = runner.invoke(
        app, ["init", "--template", "local-qa", "--output", "eval.yaml", "--force"]
    )
    assert forced.exit_code == 0, forced.stdout
    assert (tmp_path / "eval.yaml").is_file()
    assert (tmp_path / "questions.jsonl").is_file()
    assert "def starter_target" in starter.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "extra_args",
    [
        ["--preset", "gsm8k", "--template", "local-qa"],
        ["--preset", "unknown-preset"],
        ["--template", "unknown-template"],
        ["--template", "local-qa", "--target-kind", "grpc"],
        [
            "--template",
            "local-qa",
            "--target-kind",
            "callable",
            "--target-url",
            "https://agent.example.com/eval",
        ],
        [
            "--template",
            "local-qa",
            "--target-kind",
            "subprocess",
            "--credential-hook",
            "AGENT_TOKEN",
        ],
        [
            "--template",
            "local-qa",
            "--target-callable",
            "pkg.mod:fn",
            "--target-cmd",
            "python agent.py",
        ],
        ["--template", "local-qa", "--target-kind", "http"],
        ["--preset", "gsm8k", "--target-kind", "subprocess"],
        [
            "--template",
            "local-qa",
            "--target-kind",
            "http",
            "--target-url",
            "ftp://agent.example.com/eval",
        ],
        [
            "--template",
            "local-qa",
            "--target-kind",
            "http",
            "--target-url",
            "https://agent.example.com/${SECRET}",
        ],
        [
            "--template",
            "local-qa",
            "--target-kind",
            "http",
            "--target-url",
            "https://agent.example.com/eval",
            "--credential-hook",
            "${AGENT_TOKEN}",
        ],
        [
            "--template",
            "local-qa",
            "--target-kind",
            "http",
            "--target-url",
            "https://agent.example.com/eval",
            "--credential-hook",
            "Bearer not-an-env-var",
        ],
        ["--template", "local-qa", "--target-callable", "missing_colon"],
        ["--template", "local-qa", "--target-cmd", ""],
        ["--template", "local-qa", "--target-cmd", "python 'unterminated"],
        ["--template", "local-qa", "--target-cmd", "python ${SCRIPT}"],
    ],
)
def test_init_rejects_invalid_or_conflicting_flags_without_writing_disk(
    tmp_path: Path,
    extra_args: list[str],
) -> None:
    target_manifest = tmp_path / "out" / "eval.yaml"
    result = runner.invoke(app, ["init", "--output", str(target_manifest), *extra_args])
    assert result.exit_code == 2, result.stdout
    assert "manifest_validation_error" in result.stdout
    assert list(tmp_path.iterdir()) == []


def test_target_cmd_keeps_windows_path_separators() -> None:
    command = r'"C:\Program Files\Python\python.exe" agent\run.py --name "two words"'
    assert cli_runs._split_command(command, windows=True) == [
        r"C:\Program Files\Python\python.exe",
        r"agent\run.py",
        "--name",
        "two words",
    ]
    assert cli_runs._split_command("python my\\ agent.py # 1", windows=False) == [
        "python",
        "my agent.py",
        "#",
        "1",
    ]


def test_local_target_with_a_missing_dependency_names_that_dependency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "needs_a_package.py").write_text(
        "import package_that_is_not_installed\n", encoding="utf-8"
    )
    with pytest.raises(ModuleNotFoundError, match="package_that_is_not_installed"):
        cli_runs._import_target_module("needs_a_package", search_dir=tmp_path)
