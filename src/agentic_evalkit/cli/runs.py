"""``agentic-evalkit init``/``validate``/``run``: create, check, and run an evaluation manifest.

A "manifest" is the config file that describes one evaluation run: which
dataset, which adapter, which grader, and which target (the system being
tested) to use.

``init`` writes a starting manifest from a curated preset (a ready-made
template) -- or from an explicit dataset/adapter/grader combination if one is
named directly. If the developer doesn't point it at their own system to
test, ``init --preset gsm8k`` wires in the packaged
:mod:`agentic_evalkit.examples.zero_target` "smoke target" -- a trivial
stand-in system under test, not a real one -- purely so the whole pipeline
can be run immediately, end to end, with no setup (plan Task 14 Step 7).
``validate`` loads a manifest file through
:func:`~agentic_evalkit.manifest.load_manifest` and confirms it's
well-formed, without actually running anything. ``run`` loads a manifest,
turns its target section into a concrete, callable
:class:`~agentic_evalkit.targets.base.ExecutionTarget` (the actual system
being evaluated), prints a summary of what it's about to do before doing it,
streams live progress (via the Rich library) from
:class:`~agentic_evalkit.runner.EvalRunner` as samples finish, and writes the
standard run report as JSON with secrets stripped out per the default
redaction policy (design §12).

``_KNOWN_GRADERS`` (below) also registers two graders that a manifest has to
opt into by name -- they are never used unless a manifest explicitly asks for
them -- built on the packaged
:class:`~agentic_evalkit.examples.reference_judge.ReferenceJudgeClient`.
Naming ``"judge-reference@1"`` or ``"composite-reference@1"`` in a manifest
lets you exercise the full "judge" grading pipeline (an LLM grading another
system's output) end to end, without needing a real LLM provider configured.
Both are permanently *uncalibrated* -- meaning nobody has proven, using
held-out test cases, that this judge is accurate enough to trust -- so
neither one can ever "hard-gate" a release (i.e. neither can single-handedly
fail a build; design §9). They exist only to prove the judge/composite code
paths actually run, the same way the ``gsm8k`` preset's ``zero_target``
proves the execution path runs -- not to produce a grade anyone should act
on. Using either is always a deliberate, explicit choice a manifest author
makes by naming it; the default preset-generated manifests
(``init --preset ...``) never do.
"""

from __future__ import annotations

import asyncio
import importlib
import os
import shlex
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import httpx
import typer
from pydantic import ValidationError
from rich.progress import BarColumn, Progress, TextColumn, TimeElapsedColumn
from rich.text import Text

from agentic_evalkit.artifacts import ArtifactStore
from agentic_evalkit.benchmarks.field_map import FieldMapAdapter
from agentic_evalkit.benchmarks.grounding import GroundedCitationAdapter
from agentic_evalkit.benchmarks.gsm8k import Gsm8kAdapter
from agentic_evalkit.benchmarks.swebench import SweBenchVerifiedAdapter
from agentic_evalkit.checkpoints import RunCheckpoint, digest
from agentic_evalkit.cli._scoring import (
    KNOWN_GRADERS as _KNOWN_GRADERS,
)
from agentic_evalkit.cli._scoring import (
    declarative_grader,
)
from agentic_evalkit.cli._scoring import (
    enforce_calibration_gating as _enforce_calibration_gating,
)
from agentic_evalkit.cli._scoring import (
    evaluate_run_gates as _evaluate_run_gates,
)
from agentic_evalkit.cli._scoring import (
    validate_run_gates as _validate_run_gates,
)
from agentic_evalkit.cli.app import ExitCode, app, console, run_cli_command, safe_text
from agentic_evalkit.cli.datasets import build_catalog
from agentic_evalkit.components import load_component_bundle
from agentic_evalkit.datasets.presets import BUILTIN_PRESETS, DatasetPreset
from agentic_evalkit.errors import JsonValue as ErrorContextValue
from agentic_evalkit.errors import ManifestValidationError
from agentic_evalkit.events import (
    ExecutionCompleted,
    RunEvent,
    RunLimitReached,
    SampleCompleted,
    SampleStarted,
)
from agentic_evalkit.manifest import (
    AnthropicTargetConfig,
    CallableTargetConfig,
    CliTarget,
    HttpTargetConfig,
    ManifestDocument,
    OpenAiTargetConfig,
    SubprocessTargetConfig,
    dump_manifest,
    load_manifest,
)
from agentic_evalkit.models import (
    OUTPUT_SPILL_ERROR_KEY,
    DatasetRef,
    DatasetSelection,
    EvalRunManifest,
    EvalRunResult,
    ResolvedDataset,
    RunLimits,
    SamplingPolicy,
    SourceRecord,
    is_output_spill_error_record,
)
from agentic_evalkit.models.field_map import FieldMapConfig
from agentic_evalkit.provenance import (
    compute_code_fingerprint,
    compute_environment_fingerprint,
    compute_target_fingerprint,
)
from agentic_evalkit.redaction import DEFAULT_REDACTION_POLICY, apply_redaction
from agentic_evalkit.reporters import REPORTER_FORMATS
from agentic_evalkit.runner import EvalRunner
from agentic_evalkit.selection import planned_total_samples, resolve_shuffle_seed
from agentic_evalkit.stats import build_report_aggregates
from agentic_evalkit.targets._http_common import (
    is_custom_base_url,
    validate_credential_hook,
    validate_outbound_url,
)
from agentic_evalkit.targets.callable import CallableTarget
from agentic_evalkit.targets.http import HttpTarget
from agentic_evalkit.targets.subprocess import SubprocessTarget

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from types import ModuleType

    from pydantic import JsonValue as ModelJsonValue

    from agentic_evalkit.datasets.catalog import DatasetCatalog
    from agentic_evalkit.ports.benchmarks import BenchmarkAdapter
    from agentic_evalkit.ports.graders import Grader
    from agentic_evalkit.ports.targets import ExecutionTarget

__all__ = ["build_target_for_document", "init", "run", "validate", "write_canonical_report"]


class _RunnerCatalogAdapter:
    """Bridges a real :class:`DatasetCatalog` to the smaller interface ``EvalRunner`` expects.

    ``EvalRunner`` only knows about a minimal, local interface: something
    with a ``resolve(ref) -> ResolvedDataset`` method and an
    ``iter_records(dataset, *, offset, limit) -> AsyncIterator[SourceRecord]``
    method (see ``agentic_evalkit.runner._CatalogProtocol`` for that exact
    shape). The real ``DatasetCatalog.iter_records`` needs more than that: it
    also needs the original ``DatasetRef`` on every call, because that's the
    only way it can tell which provider (e.g. Hugging Face vs. local files) a
    given ``ResolvedDataset`` came from. It also takes an ``offline`` flag on
    every call, and ``EvalRunner``'s minimal interface has no place to pass
    one.

    This class exists to close that gap without changing either side. A CLI
    run picks one ``ref`` and one ``offline`` setting at the start and keeps
    them fixed for the whole run (ADR-0010), so this adapter just remembers
    those two values once (in its constructor) and supplies them itself on
    every call into the real catalog. That way neither ``DatasetCatalog`` nor
    ``EvalRunner``/``_CatalogProtocol`` has to change its method signatures
    to match the other -- this class quietly absorbs the difference.
    """

    def __init__(self, catalog: DatasetCatalog, ref: DatasetRef, *, offline: bool = False) -> None:
        self._catalog = catalog
        self._ref = ref
        self._offline = offline

    async def resolve(self, ref: DatasetRef) -> ResolvedDataset:
        return await self._catalog.resolve(ref, offline=self._offline)

    def iter_records(
        self, dataset: ResolvedDataset, *, offset: int = 0, limit: int | None = None
    ) -> AsyncIterator[SourceRecord]:
        return self._catalog.iter_records(
            self._ref, dataset, offset=offset, limit=limit, offline=self._offline
        )


_DEMO_TARGET_IMPORT_STRING = "agentic_evalkit.examples.zero_target:zero_target"

#: Adapters/graders the CLI knows how to build, indexed by name. This module
#: deliberately hardcodes this small, fully-tested lookup table instead of
#: scanning for and auto-loading plugins at runtime (more flexible, but
#: harder to test and reason about). Every name a curated preset can
#: reference already resolves here (both ``gsm8k`` and ``swe-bench-verified``
#: do); ``grounded-citation-tasks@1`` has no curated preset yet, so it's only
#: reachable if someone hand-writes a manifest that names it directly
#: (ADR-0012).
_KNOWN_ADAPTERS: dict[str, BenchmarkAdapter] = {
    "gsm8k@1": Gsm8kAdapter(),
    "grounded-citation-tasks@1": GroundedCitationAdapter(),
    "swebench-verified@1": SweBenchVerifiedAdapter(),
}


# --- init ---------------------------------------------------------------

_VALID_TARGET_KINDS: frozenset[str] = frozenset({"callable", "subprocess", "http"})
_STARTER_TARGET_FILENAME = "starter_target.py"
_STARTER_CALLABLE_IMPORT = "starter_target:starter_target"

_LOCAL_QA_DATASET_CONTENT = (
    '{"id": "q1", "question": "What is 6 x 7?", "answer": "42"}\n'
    '{"id": "q2", "question": "What is the capital of France?", "answer": "Paris"}\n'
    '{"id": "q3", "question": "Which planet is known as the Red Planet?", "answer": "Mars"}\n'
)

_LOCAL_QA_CALLABLE_STARTER = '''"""Starter callable target for the local-qa template."""

from __future__ import annotations

_ANSWERS: dict[str, str] = {
    "What is 6 x 7?": "42",
    "What is the capital of France?": "Paris",
    "Which planet is known as the Red Planet?": "Mars",
}


def starter_target(sample_input: dict[str, object]) -> dict[str, object]:
    """Return a dictionary with an ``answer`` key for ``sample_input``."""
    question = str(sample_input.get("question", ""))
    return {"answer": _ANSWERS.get(question, "")}
'''

_LOCAL_QA_SUBPROCESS_STARTER = '''"""Starter subprocess target for the local-qa template."""

from __future__ import annotations

import json
import sys

_ANSWERS: dict[str, str] = {
    "What is 6 x 7?": "42",
    "What is the capital of France?": "Paris",
    "Which planet is known as the Red Planet?": "Mars",
}


def main() -> None:
    """Read one JSONL request from stdin and write one JSONL response to stdout."""
    raw_line = sys.stdin.readline()
    if not raw_line.strip():
        return
    request = json.loads(raw_line)
    sample_input = request.get("input") or {}
    question = str(sample_input.get("question", "")) if isinstance(sample_input, dict) else ""
    response = {
        "sample_id": request.get("sample_id"),
        "output": {"answer": _ANSWERS.get(question, "")},
    }
    sys.stdout.write(json.dumps(response) + "\\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
'''


@dataclass(frozen=True, slots=True)
class _LocalTemplateSpec:
    name: str
    run_name: str
    dataset_filename: str
    dataset_content: str
    adapter: str
    grader: str
    field_map: FieldMapConfig
    callable_starter: str
    subprocess_starter: str


_LOCAL_TEMPLATES: dict[str, _LocalTemplateSpec] = {
    "local-qa": _LocalTemplateSpec(
        name="local-qa",
        run_name="local-qa-quickstart",
        dataset_filename="questions.jsonl",
        dataset_content=_LOCAL_QA_DATASET_CONTENT,
        adapter="field-map@1",
        grader="normalized-exact@1",
        field_map=FieldMapConfig(
            sample_id=("id",),
            input={"question": ("question",)},
            reference=("answer",),
        ),
        callable_starter=_LOCAL_QA_CALLABLE_STARTER,
        subprocess_starter=_LOCAL_QA_SUBPROCESS_STARTER,
    ),
}


@dataclass(frozen=True, slots=True)
class _InitPlan:
    document: ManifestDocument
    files: tuple[tuple[Path, str], ...]
    source_label: str


def _relative_local_path(path: Path) -> str:
    cwd = Path.cwd().resolve()
    resolved = path.resolve()
    if resolved.is_relative_to(cwd):
        return resolved.relative_to(cwd).as_posix()
    return path.name


def _validate_callable_import_string(import_string: str) -> str:
    module_name, sep, attr_name = import_string.partition(":")
    if (
        not sep
        or not module_name
        or not attr_name
        or any(ch.isspace() for ch in import_string)
        or "${" in import_string
    ):
        raise ManifestValidationError(
            message=(
                f"--target-callable {import_string!r} must be of the form "
                "'module.path:attribute' with no whitespace or shell interpolation"
            ),
            context={"errors": ({"path": "target_callable", "message": "invalid import string"},)},
        )
    return import_string


def _split_command(command: str, *, windows: bool = os.name == "nt") -> list[str]:
    """Split a command line, keeping the backslashes of a Windows path."""
    lexer = shlex.shlex(command, posix=True, punctuation_chars=False)
    lexer.whitespace_split = True
    lexer.commenters = ""
    if windows:
        lexer.escape = ""
    return list(lexer)


def _parse_subprocess_command(target_cmd: str) -> tuple[str, ...]:
    if "${" in target_cmd:
        raise ManifestValidationError(
            message="--target-cmd must not contain shell variable interpolation ('${...}')",
            context={"errors": ({"path": "target_cmd", "message": "interpolation not allowed"},)},
        )
    try:
        argv = _split_command(target_cmd)
    except ValueError as error:
        raise ManifestValidationError(
            message=f"could not parse --target-cmd: {error}",
            context={"errors": ({"path": "target_cmd", "message": str(error)},)},
        ) from error
    if not argv:
        raise ManifestValidationError(
            message="--target-cmd must specify a non-empty command",
            context={"errors": ({"path": "target_cmd", "message": "must be non-empty"},)},
        )
    return tuple(argv)


def _validate_http_url(url: str, *, allow_private_targets: bool = False) -> str:
    try:
        return validate_outbound_url(url, allow_private=allow_private_targets)
    except ValueError as error:
        raise ManifestValidationError(
            message=f"--target-url {url!r} is not allowed: {error}",
            context={"errors": ({"path": "target_url", "message": str(error)},)},
        ) from error


def _validate_credential_hook(credential_hook: str) -> str:
    try:
        return validate_credential_hook(credential_hook)
    except ValueError as error:
        raise ManifestValidationError(
            message=f"--credential-hook {credential_hook!r} is not allowed: {error}",
            context={"errors": ({"path": "credential_hook", "message": str(error)},)},
        ) from error


def _resolve_init_target(
    *,
    template_spec: _LocalTemplateSpec | None,
    output: Path,
    target_kind: str | None,
    target_callable: str | None,
    target_cmd: str | None,
    target_url: str | None,
    credential_hook: str | None,
) -> tuple[CliTarget, tuple[Path, str] | None]:
    if target_kind is not None and target_kind not in _VALID_TARGET_KINDS:
        raise ManifestValidationError(
            message=(
                f"unknown --target-kind {target_kind!r}; "
                f"expected one of: {', '.join(sorted(_VALID_TARGET_KINDS))}"
            ),
            context={"errors": ({"path": "target_kind", "message": f"unknown {target_kind!r}"},)},
        )

    implied_kinds: set[str] = set()
    if target_callable is not None:
        implied_kinds.add("callable")
    if target_cmd is not None:
        implied_kinds.add("subprocess")
    if target_url is not None or credential_hook is not None:
        implied_kinds.add("http")

    if len(implied_kinds) > 1:
        raise ManifestValidationError(
            message=(
                "conflicting target flags: combine only options matching one target kind "
                "(--target-callable, --target-cmd, or --target-url/--credential-hook)"
            ),
            context={"errors": ({"path": "target", "message": "conflicting target options"},)},
        )

    if target_kind is not None and implied_kinds and target_kind not in implied_kinds:
        mismatched = next(iter(implied_kinds))
        raise ManifestValidationError(
            message=(
                f"conflicting target options: {mismatched} option(s) cannot be used with "
                f"--target-kind {target_kind!r}"
            ),
            context={"errors": ({"path": "target_kind", "message": "conflicting target options"},)},
        )

    resolved_kind = target_kind or (next(iter(implied_kinds)) if implied_kinds else "callable")

    if resolved_kind == "callable":
        if target_callable is not None:
            return (
                CallableTargetConfig(
                    import_string=_validate_callable_import_string(target_callable)
                ),
                None,
            )
        if template_spec is not None:
            starter_path = output.parent / _STARTER_TARGET_FILENAME
            return (
                CallableTargetConfig(import_string=_STARTER_CALLABLE_IMPORT),
                (starter_path, template_spec.callable_starter),
            )
        return CallableTargetConfig(import_string=_DEMO_TARGET_IMPORT_STRING), None

    if resolved_kind == "subprocess":
        if target_cmd is not None:
            return SubprocessTargetConfig(argv=_parse_subprocess_command(target_cmd)), None
        if template_spec is not None:
            starter_path = output.parent / _STARTER_TARGET_FILENAME
            return (
                SubprocessTargetConfig(argv=(sys.executable, _relative_local_path(starter_path))),
                (starter_path, template_spec.subprocess_starter),
            )
        raise ManifestValidationError(
            message="--target-kind subprocess requires --target-cmd when used with --preset",
            context={"errors": ({"path": "target_cmd", "message": "required"},)},
        )

    if target_url is None:
        raise ManifestValidationError(
            message="--target-kind http requires --target-url",
            context={"errors": ({"path": "target_url", "message": "required"},)},
        )
    validated_url = _validate_http_url(target_url)
    validated_hook = (
        _validate_credential_hook(credential_hook) if credential_hook is not None else None
    )
    return HttpTargetConfig(url=validated_url, credential_hook=validated_hook), None


def _plan_init(
    *,
    preset: str | None,
    template: str | None,
    output: Path,
    target_kind: str | None,
    target_callable: str | None,
    target_cmd: str | None,
    target_url: str | None,
    credential_hook: str | None,
    force: bool,
) -> _InitPlan:
    if preset is not None and template is not None:
        raise ManifestValidationError(
            message="pass either --preset or --template, not both",
            context={
                "errors": ({"path": "template", "message": "cannot be combined with --preset"},)
            },
        )

    extra_files: list[tuple[Path, str]] = []
    if preset is not None:
        if preset not in BUILTIN_PRESETS:
            raise ManifestValidationError(
                message=f"unknown preset {preset!r}; run 'agentic-evalkit datasets curated'",
                context={"errors": ({"path": "preset", "message": f"unknown preset {preset!r}"},)},
            )
        source_label = f"preset {preset!r}"
        target_config, starter_file = _resolve_init_target(
            template_spec=None,
            output=output,
            target_kind=target_kind,
            target_callable=target_callable,
            target_cmd=target_cmd,
            target_url=target_url,
            credential_hook=credential_hook,
        )
        document = _manifest_document_for_preset(BUILTIN_PRESETS[preset], target=target_config)
    elif template is not None:
        if template not in _LOCAL_TEMPLATES:
            available = ", ".join(sorted(_LOCAL_TEMPLATES))
            raise ManifestValidationError(
                message=f"unknown template {template!r}; available templates: {available}",
                context={
                    "errors": ({"path": "template", "message": f"unknown template {template!r}"},)
                },
            )
        template_spec = _LOCAL_TEMPLATES[template]
        source_label = f"template {template!r}"
        target_config, starter_file = _resolve_init_target(
            template_spec=template_spec,
            output=output,
            target_kind=target_kind,
            target_callable=target_callable,
            target_cmd=target_cmd,
            target_url=target_url,
            credential_hook=credential_hook,
        )
        dataset_path = output.parent / template_spec.dataset_filename
        extra_files.append((dataset_path, template_spec.dataset_content))
        document = _manifest_document_for_template(
            template_spec,
            dataset_id=_relative_local_path(dataset_path),
            target=target_config,
        )
    else:
        raise ManifestValidationError(
            message=(
                "agentic-evalkit init requires --preset (e.g. --preset gsm8k) "
                "or --template (e.g. --template local-qa)"
            ),
            context={"errors": ({"path": "preset", "message": "required"},)},
        )

    if starter_file is not None:
        extra_files.append(starter_file)

    rendered_manifest = dump_manifest(document)
    planned_files = ((output, rendered_manifest), *extra_files)
    existing = [path for path, _ in planned_files if path.exists()]
    if existing and not force:
        raise ManifestValidationError(
            message=f"{existing[0]} already exists; pass --force to overwrite it",
            context={
                "errors": tuple(
                    {"path": str(path), "message": "file already exists"} for path in existing
                )
            },
        )
    return _InitPlan(document=document, files=planned_files, source_label=source_label)


@app.command()
def init(
    preset: Annotated[
        str | None, typer.Option("--preset", help="A curated preset name, e.g. 'gsm8k'.")
    ] = None,
    template: Annotated[
        str | None,
        typer.Option("--template", help="A built-in local starter template, e.g. 'local-qa'."),
    ] = None,
    output: Annotated[
        Path, typer.Option("--output", help="Where to write the manifest YAML.")
    ] = Path("eval.yaml"),
    target_kind: Annotated[
        str | None,
        typer.Option(
            "--target-kind",
            help="Target kind to configure: 'callable', 'subprocess', or 'http'.",
        ),
    ] = None,
    target_callable: Annotated[
        str | None,
        typer.Option(
            "--target-callable",
            help="Python import string 'module.path:attribute' for a callable target.",
        ),
    ] = None,
    target_cmd: Annotated[
        str | None,
        typer.Option(
            "--target-cmd",
            help="Command line string for a subprocess target.",
        ),
    ] = None,
    target_url: Annotated[
        str | None,
        typer.Option("--target-url", help="Endpoint URL for an HTTP target."),
    ] = None,
    credential_hook: Annotated[
        str | None,
        typer.Option(
            "--credential-hook",
            help="Environment variable name supplying an HTTP target credential (never a secret).",
        ),
    ] = None,
    force: Annotated[
        bool, typer.Option("--force", help="Overwrite existing scaffolded files.")
    ] = False,
    debug: Annotated[bool, typer.Option("--debug", help="Show full tracebacks on error.")] = False,
) -> None:
    """Write a starting manifest from a curated preset or local starter template."""

    def _action() -> _InitPlan:
        plan = _plan_init(
            preset=preset,
            template=template,
            output=output,
            target_kind=target_kind,
            target_callable=target_callable,
            target_cmd=target_cmd,
            target_url=target_url,
            credential_hook=credential_hook,
            force=force,
        )
        for path, content in plan.files:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
        load_manifest(output)
        return plan

    plan = run_cli_command(_action, debug=debug)
    console.print(safe_text(f"Wrote manifest for {plan.source_label} to {output}"), soft_wrap=True)
    created_paths = ", ".join(str(path) for path, _ in plan.files)
    console.print(safe_text(f"Created files: {created_paths}"), soft_wrap=True)
    console.print(safe_text(f"Next: agentic-evalkit run {output} --yes"), soft_wrap=True)


def _manifest_document_for_preset(
    preset: DatasetPreset,
    *,
    target: CliTarget | None = None,
) -> ManifestDocument:
    manifest = EvalRunManifest(
        run_name=f"{preset.name}-quickstart",
        dataset_ref=preset.ref,
        adapter=preset.adapter,
        grader=preset.grader,
        target_name="cli-target",
        selection=DatasetSelection(limit=10),
        sampling=SamplingPolicy(attempts=1),
        attempts=1,
        timeout_seconds=30.0,
        concurrency=1,
        # Copy the preset's data-contamination warning label onto the
        # manifest too, so it later reaches the run report's
        # resolved_dataset field (ADR-0013) instead of sitting unused on the
        # preset object alone. ("Contamination" = the risk that the system
        # under test already saw this dataset during its own training,
        # which would make a high score misleading -- see
        # _with_contamination's docstring below for the full explanation.)
        contamination=preset.contamination,
    )
    resolved_target: CliTarget = (
        target
        if target is not None
        else CallableTargetConfig(import_string=_DEMO_TARGET_IMPORT_STRING)
    )
    return ManifestDocument(manifest=manifest, target=resolved_target)


def _manifest_document_for_template(
    template: _LocalTemplateSpec,
    *,
    dataset_id: str,
    target: CliTarget,
) -> ManifestDocument:
    manifest = EvalRunManifest(
        run_name=template.run_name,
        dataset_ref=DatasetRef(provider="local", dataset_id=dataset_id),
        adapter=template.adapter,
        grader=template.grader,
        target_name="cli-target",
        selection=DatasetSelection(limit=10),
        sampling=SamplingPolicy(attempts=1),
        attempts=1,
        timeout_seconds=30.0,
        concurrency=1,
    )
    return ManifestDocument(
        manifest=manifest,
        field_map=template.field_map,
        target=target,
    )


# --- validate -------------------------------------------------------------


@app.command()
def validate(
    manifest_path: Annotated[Path, typer.Argument(help="Path to a manifest YAML file.")],
    allow_private_targets: Annotated[
        bool,
        typer.Option(
            "--allow-private-targets",
            help=(
                "Allow private/loopback HTTP target URLs and pairing a custom "
                "base_url with a credential_hook."
            ),
        ),
    ] = False,
    debug: Annotated[bool, typer.Option("--debug", help="Show full tracebacks on error.")] = False,
) -> None:
    """Validate a manifest file without running anything."""
    document = run_cli_command(
        lambda: load_manifest(manifest_path, allow_private_targets=allow_private_targets),
        debug=debug,
    )
    prefix = Text("valid", style="bold green")
    detail = safe_text(f": {manifest_path} (run_name={document.manifest.run_name!r})")
    console.print(Text.assemble(prefix, detail), soft_wrap=True)


# --- run --------------------------------------------------------------------


def _import_target_module(module_name: str, *, search_dir: Path | None = None) -> ModuleType:
    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError as initial_error:
        top_level = module_name.partition(".")[0]
        if initial_error.name != top_level:
            raise
        candidates: list[Path] = []
        if search_dir is not None:
            candidates.append(search_dir.resolve())
        cwd = Path.cwd().resolve()
        if cwd not in candidates:
            candidates.append(cwd)
        for directory in candidates:
            dir_str = str(directory)
            added = dir_str not in sys.path
            if added:
                sys.path.append(dir_str)
            try:
                importlib.invalidate_caches()
                return importlib.import_module(module_name)
            except ModuleNotFoundError as local_error:
                # The module was found but needs a package that is missing.
                if local_error.name != top_level:
                    raise
            finally:
                if added and dir_str in sys.path:
                    sys.path.remove(dir_str)
        raise


def _load_callable_target(
    config: CallableTargetConfig,
    *,
    search_dir: Path | None = None,
) -> ExecutionTarget:
    module_name, _, attr_name = config.import_string.partition(":")
    if not module_name or not attr_name:
        raise ManifestValidationError(
            message=(
                f"callable target import string {config.import_string!r} must be of the form "
                "'module.path:attribute'"
            ),
            context={"import_string": config.import_string},
        )
    try:
        module = _import_target_module(module_name, search_dir=search_dir)
    except ImportError as error:
        raise ManifestValidationError(
            message=f"could not import module {module_name!r} for target: {error}",
            context={"import_string": config.import_string},
        ) from error
    try:
        func = getattr(module, attr_name)
    except AttributeError as error:
        raise ManifestValidationError(
            message=f"module {module_name!r} has no attribute {attr_name!r}",
            context={"import_string": config.import_string},
        ) from error
    return CallableTarget(func, name=config.import_string)


def _load_subprocess_target(config: SubprocessTargetConfig) -> ExecutionTarget:
    return SubprocessTarget(command=config.argv)


def _validate_target_url(
    url: str,
    *,
    path: str,
    allow_private_targets: bool,
) -> str:
    try:
        return validate_outbound_url(url, allow_private=allow_private_targets)
    except ValueError as error:
        raise ManifestValidationError(
            message=f"invalid target URL {url!r}: {error}",
            context={"errors": ({"path": path, "message": str(error)},)},
        ) from error


def _validate_target_credential_hook(credential_hook: str) -> str:
    try:
        return validate_credential_hook(credential_hook)
    except ValueError as error:
        raise ManifestValidationError(
            message=f"invalid target credential_hook {credential_hook!r}: {error}",
            context={"errors": ({"path": "target.credential_hook", "message": str(error)},)},
        ) from error


def _load_http_target(
    config: HttpTargetConfig,
    *,
    allow_private_targets: bool = False,
) -> ExecutionTarget:
    # The manifest file itself never contains an actual secret/API key
    # (design §12). Instead it can name a credential_hook -- a string this
    # code looks up as an environment-variable name, right here, at run
    # time. The resulting token is never written into or saved back to the
    # manifest file.
    validated_url = _validate_target_url(
        config.url,
        path="target.url",
        allow_private_targets=allow_private_targets,
    )
    headers = None
    if config.credential_hook:
        hook_name = _validate_target_credential_hook(config.credential_hook)
        token = os.environ.get(hook_name)
        if token:

            def _headers() -> dict[str, str]:
                return {"Authorization": f"Bearer {token}"}

            headers = _headers
    client = httpx.AsyncClient(timeout=30.0, follow_redirects=False)
    return HttpTarget(
        client=client,
        url=validated_url,
        name=validated_url,
        headers=headers,
        allow_private_targets=allow_private_targets,
    )


def _resolve_provider_token(
    *,
    provider: str,
    credential_hook: str | None,
    default_env_var: str,
    base_url: str | None,
    default_base_url: str,
    allow_private_targets: bool = False,
) -> str | None:
    """Resolve an API key from the environment, failing fast if invalid or missing."""
    if credential_hook is not None:
        _validate_target_credential_hook(credential_hook)
        if not allow_private_targets and is_custom_base_url(
            base_url, default_base_url=default_base_url
        ):
            raise ManifestValidationError(
                message=(
                    f"{provider} target cannot pair a custom base_url with credential_hook "
                    "without --allow-private-targets"
                ),
                context={
                    "errors": (
                        {
                            "path": "target.base_url",
                            "message": (
                                "pairing a custom base_url with credential_hook requires "
                                "--allow-private-targets"
                            ),
                        },
                    )
                },
            )
    env_var = credential_hook or (default_env_var if base_url is None else None)
    if env_var is None:
        return None
    token = os.environ.get(env_var, "").strip()
    if not token:
        if credential_hook is not None:
            message = (
                f"{provider} target credential_hook environment variable {env_var!r} "
                "is not set or empty"
            )
        else:
            message = (
                f"{provider} target requires credentials: export {default_env_var} "
                "or set target.credential_hook"
            )
        raise ManifestValidationError(
            message=message,
            context={
                "errors": (
                    {
                        "path": "target.credential_hook",
                        "message": f"environment variable {env_var!r} is not set or empty",
                    },
                )
            },
        )
    return token


def _load_openai_target(
    config: OpenAiTargetConfig,
    *,
    allow_private_targets: bool = False,
) -> ExecutionTarget:
    from jinja2 import TemplateError

    from agentic_evalkit.targets.openai import DEFAULT_OPENAI_BASE_URL, OpenAiTarget

    effective_base_url = _validate_target_url(
        config.base_url or DEFAULT_OPENAI_BASE_URL,
        path="target.base_url",
        allow_private_targets=allow_private_targets,
    )
    token = _resolve_provider_token(
        provider="openai",
        credential_hook=config.credential_hook,
        default_env_var="OPENAI_API_KEY",
        base_url=config.base_url,
        default_base_url=DEFAULT_OPENAI_BASE_URL,
        allow_private_targets=allow_private_targets,
    )
    headers = (lambda: {"Authorization": f"Bearer {token}"}) if token else None
    client = httpx.AsyncClient(
        timeout=httpx.Timeout(connect=30.0, read=120.0, write=30.0, pool=30.0),
        follow_redirects=False,
    )
    try:
        return OpenAiTarget(
            client=client,
            model=config.model,
            name=config.model,
            base_url=effective_base_url,
            headers=headers,
            system_prompt=config.system_prompt,
            prompt_field=config.prompt_field,
            prompt_template=config.prompt_template,
            output_key=config.output_key,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            top_p=config.top_p,
            seed=config.seed,
            allow_private_targets=allow_private_targets,
        )
    except (TemplateError, ValueError) as exc:
        raise ManifestValidationError(
            message=f"invalid openai target configuration: {exc}",
            context={"errors": ({"path": "target", "message": str(exc)},)},
        ) from exc


def _load_anthropic_target(
    config: AnthropicTargetConfig,
    *,
    allow_private_targets: bool = False,
) -> ExecutionTarget:
    from jinja2 import TemplateError

    from agentic_evalkit.targets.anthropic import DEFAULT_ANTHROPIC_BASE_URL, AnthropicTarget

    effective_base_url = _validate_target_url(
        config.base_url or DEFAULT_ANTHROPIC_BASE_URL,
        path="target.base_url",
        allow_private_targets=allow_private_targets,
    )
    token = _resolve_provider_token(
        provider="anthropic",
        credential_hook=config.credential_hook,
        default_env_var="ANTHROPIC_API_KEY",
        base_url=config.base_url,
        default_base_url=DEFAULT_ANTHROPIC_BASE_URL,
        allow_private_targets=allow_private_targets,
    )
    headers = (lambda: {"x-api-key": token}) if token else None
    client = httpx.AsyncClient(
        timeout=httpx.Timeout(connect=30.0, read=120.0, write=30.0, pool=30.0),
        follow_redirects=False,
    )
    try:
        return AnthropicTarget(
            client=client,
            model=config.model,
            name=config.model,
            base_url=effective_base_url,
            headers=headers,
            system_prompt=config.system_prompt,
            prompt_field=config.prompt_field,
            prompt_template=config.prompt_template,
            output_key=config.output_key,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            top_p=config.top_p,
            anthropic_version=config.anthropic_version,
            allow_private_targets=allow_private_targets,
        )
    except (TemplateError, ValueError) as exc:
        raise ManifestValidationError(
            message=f"invalid anthropic target configuration: {exc}",
            context={"errors": ({"path": "target", "message": str(exc)},)},
        ) from exc


def _build_target(
    config: CliTarget,
    *,
    search_dir: Path | None = None,
    allow_private_targets: bool = False,
) -> ExecutionTarget:
    if isinstance(config, CallableTargetConfig):
        return _load_callable_target(config, search_dir=search_dir)
    if isinstance(config, SubprocessTargetConfig):
        return _load_subprocess_target(config)
    if isinstance(config, OpenAiTargetConfig):
        return _load_openai_target(config, allow_private_targets=allow_private_targets)
    if isinstance(config, AnthropicTargetConfig):
        return _load_anthropic_target(config, allow_private_targets=allow_private_targets)
    return _load_http_target(config, allow_private_targets=allow_private_targets)


def _require_known_component(name: str, table: dict[str, object], *, kind: str) -> None:
    if name not in table:
        raise ManifestValidationError(
            message=(
                f"manifest references {kind} {name!r}, which this CLI does not know how to "
                f"construct; known {kind}s: {sorted(table)}"
            ),
            context={"errors": ({"path": kind, "message": f"unknown {kind} {name!r}"},)},
        )


def components_for_document(
    document: ManifestDocument,
    *,
    allow_private_judge_url: bool = False,
    allow_custom_credential_hook: bool = False,
) -> tuple[EvalRunManifest, dict[str, BenchmarkAdapter], dict[str, Grader]]:
    """Resolve declarative or explicitly selected domain components."""
    manifest = document.manifest
    adapters = dict(_KNOWN_ADAPTERS)
    graders = dict(_KNOWN_GRADERS)
    if document.grader_config is not None:
        grader_name, graders[grader_name] = declarative_grader(
            document.grader_config,
            allow_private_urls=allow_private_judge_url,
            allow_custom_credential_hook=allow_custom_credential_hook,
        )
        manifest = manifest.model_copy(update={"grader": grader_name})
    if document.field_map is not None:
        identity = digest(document.field_map.model_dump(mode="json"))
        name = f"field-map@1:{identity}"
        adapters[name] = FieldMapAdapter(document.field_map, grader=manifest.grader)
        manifest = manifest.model_copy(update={"adapter": name})
    if document.components is not None:
        loaded = load_component_bundle(document.components)
        adapter_name = f"component-adapter@1:{loaded.identity.fingerprint}"
        grader_name = f"component-grader@1:{loaded.identity.fingerprint}"
        adapters[adapter_name] = loaded.bundle.adapter
        graders[grader_name] = loaded.bundle.grader
        compatibility: dict[str, ModelJsonValue] = dict(manifest.baseline_compatibility_rules)
        component_factory: dict[str, ModelJsonValue] = dict(loaded.identity.as_manifest_value())
        compatibility["component_factory"] = component_factory
        manifest = manifest.model_copy(
            update={
                "adapter": adapter_name,
                "grader": grader_name,
                "baseline_compatibility_rules": compatibility,
            }
        )
    _require_known_component(manifest.adapter, adapters, kind="adapter")  # type: ignore[arg-type]
    _require_known_component(manifest.grader, graders, kind="grader")  # type: ignore[arg-type]
    return manifest, adapters, graders


def _with_provenance_fingerprints(
    manifest: EvalRunManifest,
    target_config: CliTarget,
) -> EvalRunManifest:
    """Return a copy of ``manifest`` with all three "provenance" fingerprints filled in.

    A "fingerprint" here is a hash that captures exactly what ran: which
    Python interpreter/package versions, which code, and which target.
    Recording these is what lets us later prove two runs are truly
    comparable (or catch it when they aren't) -- that proof is what
    "provenance" means throughout this codebase.

    Design §5.6 describes ``environment_fingerprint``/``code_fingerprint``/
    ``target_fingerprint`` as the fields that pin down "environment and code
    fingerprints" and "execution target and target fingerprint" for a run.
    But before this function was added, nothing in the CLI actually called
    the generator functions in :mod:`agentic_evalkit.provenance` -- so every
    real ``run`` wrote ``None`` into all three fields, no matter what a
    hand-written manifest file put there. Whatever this function computes
    always overrides anything already in the manifest: a fingerprint is a
    claim about what *this specific run* actually used, and that isn't
    something a person can honestly fill in by hand in advance -- it has to
    be measured at run time.

    This function is called exactly once, right before the preflight summary
    and the run itself, so that everything downstream -- the preflight
    message printed to the console, ``EvalRunner``, the JSON report, and
    that report's provenance section -- all see the exact same fingerprinted
    manifest. There's no second, separate fingerprinting step anywhere else
    that could drift out of sync with this one.

    This function does not modify ``manifest`` in place (we never mutate
    data in this codebase -- see ADR-0002): it returns a brand-new
    ``EvalRunManifest`` via ``model_copy``, the same pattern used one line
    above, at this function's only call site, for the ``--limit`` override.
    """
    return manifest.model_copy(
        update={
            "environment_fingerprint": compute_environment_fingerprint(),
            "code_fingerprint": compute_code_fingerprint(),
            "target_fingerprint": compute_target_fingerprint(target_config.model_dump(mode="json")),
        }
    )


def _preflight_summary(manifest: EvalRunManifest, target_config: object, *, ref: DatasetRef) -> str:
    selection = manifest.selection
    parts = [
        f"dataset={ref.provider}:{ref.dataset_id}",
        f"config={ref.config or '<auto>'}",
        f"split={ref.split or '<auto>'}",
        f"adapter={manifest.adapter}",
        f"grader={manifest.grader}",
        f"target={type(target_config).__name__}",
    ]
    if selection.sample_ids:
        parts.append(f"sample_ids={','.join(selection.sample_ids)}")
    if selection.filter is not None:
        parts.append(f"filter={selection.filter!r}")
    if selection.shuffle:
        seed = resolve_shuffle_seed(selection, sampling_seed=manifest.sampling.seed)
        parts.append("shuffle=true")
        parts.append(f"shuffle_seed={seed}")
    if selection.offset:
        parts.append(f"offset={selection.offset}")
    parts.extend(
        [
            f"limit={selection.limit}",
            f"attempts={manifest.attempts}",
            f"concurrency={manifest.concurrency}",
        ]
    )
    return " ".join(parts)


def _default_output_dir() -> Path:
    return Path("agentic-evalkit-runs")


def _with_contamination(result: EvalRunResult, manifest: EvalRunManifest) -> EvalRunResult:
    """Copy the manifest's "contamination" warning label onto the run report's resolved dataset.

    "Contamination" here means: has this dataset been public, and mirrored
    elsewhere, for long enough that the system under test might have already
    seen these exact questions and answers during its own training? If so, a
    high score doesn't prove real capability -- it might just mean the
    answers were memorized. ADR-0013 lets a preset carry a best-effort
    ``SUSPECT`` label flagging that risk.

    That label lives on ``DatasetPreset`` and gets copied onto the manifest
    by ``_manifest_document_for_preset``, but the dataset provider's
    ``resolve`` method has no way to see the original preset. So without
    this function, the run report's ``resolved_dataset.contamination`` field
    would always end up ``None`` -- silently dropping the warning the label
    exists to surface. A value the provider resolved on its own always wins
    over the manifest's value; the manifest's label only fills in when the
    provider didn't already set one. As always in this codebase, nothing is
    modified in place (ADR-0002): this returns a new ``EvalRunResult`` via
    ``model_copy``.
    """
    if manifest.contamination is None or result.resolved_dataset.contamination is not None:
        return result
    return result.model_copy(
        update={
            "resolved_dataset": result.resolved_dataset.model_copy(
                update={"contamination": manifest.contamination}
            )
        }
    )


def _raise_yes_required() -> None:
    raise ManifestValidationError(
        message="run is noninteractive; pass --yes to proceed without a prompt",
        context={"errors": ({"path": "yes", "message": "required when noninteractive"},)},
    )


def _checkpoint_required() -> None:
    raise ManifestValidationError(
        message="--resume, --retry-interrupted, and --retry-errors require --checkpoint-dir"
    )


def _resume_required_for_retry_errors() -> None:
    raise ManifestValidationError(message="--retry-errors requires --resume")


def _parse_fail_on_error(raw: str) -> int | float:
    """Parse ``--fail-on-error`` into an integer count or fractional rate."""
    stripped = raw.strip()
    if not stripped:
        raise ManifestValidationError(
            message="--fail-on-error must be a positive integer or a float in (0.0, 1.0]",
            context={
                "errors": (
                    {
                        "path": "fail_on_error",
                        "message": "must be a positive integer or a float in (0.0, 1.0]",
                    },
                )
            },
        )
    if stripped.lstrip("+-").isdigit():
        return int(stripped)
    try:
        return float(stripped)
    except ValueError as error:
        raise ManifestValidationError(
            message=(
                f"--fail-on-error must be a positive integer or a float in (0.0, 1.0], got {raw!r}"
            ),
            context={
                "errors": (
                    {
                        "path": "fail_on_error",
                        "message": "must be a positive integer or a float in (0.0, 1.0]",
                    },
                )
            },
        ) from error


def _parse_cli_run_limits(
    *,
    cost_limit: float | None,
    token_limit: int | None,
    time_limit: float | None,
    fail_on_error: str | None,
) -> RunLimits | None:
    """Validate CLI run-limit flags upfront and return a ``RunLimits`` or ``None``."""
    if cost_limit is None and token_limit is None and time_limit is None and fail_on_error is None:
        return None
    parsed_fail_on_error = (
        _parse_fail_on_error(fail_on_error) if fail_on_error is not None else None
    )
    try:
        return RunLimits(
            cost_limit_usd=cost_limit,
            token_limit=token_limit,
            time_limit_seconds=time_limit,
            fail_on_error=parsed_fail_on_error,
        )
    except ValidationError as error:
        entries: tuple[ErrorContextValue, ...] = tuple(
            {
                "path": ".".join(str(part) for part in item["loc"]) or "limits",
                "message": item["msg"],
            }
            for item in error.errors()
        )
        raise ManifestValidationError(
            message=f"invalid run limits: {error.errors()[0]['msg']}",
            context={"errors": entries},
        ) from error


def _merge_run_limits(
    manifest_limits: RunLimits | None, cli_limits: RunLimits | None
) -> RunLimits | None:
    """Merge manifest ``limits`` with CLI overrides (CLI wins per field)."""
    if manifest_limits is None:
        return cli_limits
    if cli_limits is None:
        return manifest_limits
    updates: dict[str, object] = {}
    if cli_limits.cost_limit_usd is not None:
        updates["cost_limit_usd"] = cli_limits.cost_limit_usd
    if cli_limits.token_limit is not None:
        updates["token_limit"] = cli_limits.token_limit
    if cli_limits.time_limit_seconds is not None:
        updates["time_limit_seconds"] = cli_limits.time_limit_seconds
    if cli_limits.fail_on_error is not None:
        updates["fail_on_error"] = cli_limits.fail_on_error
    return manifest_limits.model_copy(update=updates) if updates else manifest_limits


def _reject_no_shuffle_with_seed(shuffle_seed: int) -> None:
    raise ManifestValidationError(
        message="--shuffle-seed cannot be combined with --no-shuffle",
        context={"shuffle": False, "shuffle_seed": shuffle_seed},
    )


@app.command()
def run(
    manifest_path: Annotated[Path, typer.Argument(help="Path to a manifest YAML file.")],
    limit: Annotated[
        int | None, typer.Option("--limit", help="Override the manifest's sample limit.")
    ] = None,
    offset: Annotated[
        int | None, typer.Option("--offset", help="Override the manifest's sample offset.")
    ] = None,
    sample_ids: Annotated[
        list[str] | None,
        typer.Option(
            "--sample-id",
            help="Run only the specified sample ID(s). Repeat to select multiple samples.",
        ),
    ] = None,
    filter_expr: Annotated[
        str | None,
        typer.Option("--filter", help="Override the manifest's sample filter predicate."),
    ] = None,
    shuffle: Annotated[
        bool | None,
        typer.Option(
            "--shuffle/--no-shuffle",
            help="Deterministically shuffle eligible samples before applying offset and limit.",
        ),
    ] = None,
    shuffle_seed: Annotated[
        int | None,
        typer.Option(
            "--shuffle-seed",
            help="Seed for deterministic sample shuffling (implies --shuffle).",
        ),
    ] = None,
    output_dir: Annotated[
        Path | None, typer.Option("--output-dir", help="Directory for the JSON report.")
    ] = None,
    junit_output: Annotated[
        Path | None,
        typer.Option("--junit-output", help="Optional path to write a redacted JUnit XML report."),
    ] = None,
    min_pass_rate: Annotated[
        float | None,
        typer.Option(
            "--min-pass-rate",
            help=(
                "Opt-in quality gate: minimum definitive pass rate in [0.0, 1.0]. "
                "Exits with code 6 when breached."
            ),
        ),
    ] = None,
    max_failures: Annotated[
        int | None,
        typer.Option(
            "--max-failures",
            help=(
                "Opt-in quality gate: maximum allowed graded failures (>= 0). "
                "Exits with code 6 when breached."
            ),
        ),
    ] = None,
    allow_advisory_gate: Annotated[
        bool,
        typer.Option(
            "--allow-advisory-gate",
            help=(
                "Allow quality gating on runs whose grades are advisory-only "
                "(hard_gate=False under ADR-0007)."
            ),
        ),
    ] = False,
    cost_limit: Annotated[
        float | None,
        typer.Option(
            "--cost-limit",
            help=(
                "Stop scheduling new attempts once cumulative cost_usd reaches "
                "this positive USD ceiling."
            ),
        ),
    ] = None,
    token_limit: Annotated[
        int | None,
        typer.Option(
            "--token-limit",
            help=(
                "Stop scheduling new attempts once cumulative input+output tokens "
                "reach this positive ceiling."
            ),
        ),
    ] = None,
    time_limit: Annotated[
        float | None,
        typer.Option(
            "--time-limit",
            help=(
                "Stop scheduling new attempts once elapsed wall time reaches "
                "this positive limit in seconds."
            ),
        ),
    ] = None,
    fail_on_error: Annotated[
        str | None,
        typer.Option(
            "--fail-on-error",
            help=(
                "Stop scheduling new attempts on operational errors: positive integer "
                "count or fractional error rate in (0.0, 1.0]."
            ),
        ),
    ] = None,
    yes: Annotated[
        bool, typer.Option("--yes", help="Skip the interactive confirmation prompt.")
    ] = False,
    allow_private_targets: Annotated[
        bool,
        typer.Option(
            "--allow-private-targets",
            help=(
                "Allow private/loopback HTTP target URLs and pairing a custom "
                "base_url with a credential_hook (for trusted local servers)."
            ),
        ),
    ] = False,
    offline: Annotated[
        bool, typer.Option("--offline", help="Only use exact cached dataset pages.")
    ] = False,
    debug: Annotated[bool, typer.Option("--debug", help="Show full tracebacks on error.")] = False,
    checkpoint_dir: Annotated[
        Path | None,
        typer.Option("--checkpoint-dir", help="Persist completed attempts for restart."),
    ] = None,
    resume: Annotated[
        bool,
        typer.Option(
            "--resume", help="Resume this checkpoint without replaying completed attempts."
        ),
    ] = False,
    retry_interrupted: Annotated[
        bool,
        typer.Option(
            "--retry-interrupted",
            help="Explicitly retry interrupted attempts after checking target isolation.",
        ),
    ] = False,
    retry_errors: Annotated[
        bool,
        typer.Option(
            "--retry-errors",
            help=(
                "With --checkpoint-dir and --resume, retry attempts that ended in an "
                "operational error or timeout."
            ),
        ),
    ] = False,
    allow_private_judge_url: Annotated[
        bool,
        typer.Option(
            "--allow-private-judge-url",
            help=(
                "Allow llm-judge@1 manifests to target loopback or private-network "
                "endpoints (for local model servers)."
            ),
        ),
    ] = False,
    allow_custom_credential_hook: Annotated[
        bool,
        typer.Option(
            "--allow-custom-credential-hook",
            help=(
                "Allow llm-judge@1 manifests to read environment variables outside the "
                "default EVALKIT_JUDGE_* / standard judge API key allowlist."
            ),
        ),
    ] = False,
) -> None:
    """Run a manifest end to end and write a canonical JSON report."""
    run_cli_command(
        lambda: _validate_run_gates(min_pass_rate=min_pass_rate, max_failures=max_failures),
        debug=debug,
    )
    cli_limits = run_cli_command(
        lambda: _parse_cli_run_limits(
            cost_limit=cost_limit,
            token_limit=token_limit,
            time_limit=time_limit,
            fail_on_error=fail_on_error,
        ),
        debug=debug,
    )
    document = run_cli_command(
        lambda: load_manifest(
            manifest_path,
            allow_private_targets=allow_private_targets,
            allow_private_judge_url=allow_private_judge_url,
        ),
        debug=debug,
    )
    effective_limits = _merge_run_limits(document.limits, cli_limits)
    if (resume or retry_interrupted or retry_errors) and checkpoint_dir is None:
        run_cli_command(lambda: _checkpoint_required(), debug=debug)
    if retry_errors and not resume:
        run_cli_command(lambda: _resume_required_for_retry_errors(), debug=debug)
    manifest, adapters, graders = run_cli_command(
        lambda: components_for_document(
            document,
            allow_private_judge_url=allow_private_judge_url,
            allow_custom_credential_hook=allow_custom_credential_hook,
        ),
        debug=debug,
    )
    if shuffle is False and shuffle_seed is not None:
        run_cli_command(lambda: _reject_no_shuffle_with_seed(shuffle_seed), debug=debug)
    selection_updates: dict[str, object] = {}
    if limit is not None:
        selection_updates["limit"] = limit
    if offset is not None:
        selection_updates["offset"] = offset
    if sample_ids is not None:
        selection_updates["sample_ids"] = tuple(sample_ids)
    if filter_expr is not None:
        selection_updates["filter"] = filter_expr
    if shuffle is False:
        selection_updates["shuffle"] = False
        selection_updates["shuffle_seed"] = None
    elif shuffle_seed is not None:
        selection_updates["shuffle"] = True
        selection_updates["shuffle_seed"] = shuffle_seed
    elif shuffle is True:
        selection_updates["shuffle"] = True
    if selection_updates:
        manifest = manifest.model_copy(
            update={"selection": manifest.selection.model_copy(update=selection_updates)}
        )
    manifest = _with_provenance_fingerprints(manifest, document.target)

    ref = manifest.dataset_ref
    prefix = Text("preflight", style="bold")
    detail = safe_text(f": {_preflight_summary(manifest, document.target, ref=ref)}")
    console.print(Text.assemble(prefix, detail), soft_wrap=True)

    if not yes and not sys.stdin.isatty():
        run_cli_command(_raise_yes_required, debug=debug)
    elif not yes:
        confirmed = typer.confirm("Proceed with this run?", default=True)
        if not confirmed:
            console.print("[yellow]cancelled[/yellow]")
            raise typer.Exit(code=int(ExitCode.CANCELLED))

    def _validate_components() -> None:
        _require_known_component(manifest.adapter, adapters, kind="adapter")  # type: ignore[arg-type]
        _require_known_component(manifest.grader, graders, kind="grader")  # type: ignore[arg-type]

    run_cli_command(_validate_components, debug=debug)
    target = run_cli_command(
        lambda: _build_target(
            document.target,
            search_dir=manifest_path.resolve().parent,
            allow_private_targets=allow_private_targets,
        ),
        debug=debug,
    )

    progress = Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        console=console,
    )
    task_id = progress.add_task("running", total=planned_total_samples(manifest.selection) or None)

    def _sink(event: RunEvent) -> None:
        # Rich's Progress.update() expects `description` to be a plain `str`
        # (it won't accept the Text/RenderableType wrapper that safe_text()
        # produces), so this can't be routed through safe_text() the way the
        # table cells and console.print() calls elsewhere in this file are.
        # safe_text() exists to stop a string like "[bold]" from being
        # misread as Rich markup instead of literal text -- normally a
        # concern for text sourced from an external provider or dataset
        # card. Skipping it here is safe because sample_id is always
        # generated by our own adapter code (e.g. "gsm8k:0", built from an
        # f-string over a row index in Gsm8kAdapter.prepare), never raw text
        # from a provider or dataset card, so it can never contain a
        # "[...]"-style sequence that Rich would misinterpret.
        if isinstance(event, SampleStarted):
            progress.update(
                task_id, description=f"sample {event.sample_id} (attempt {event.attempt})"
            )
        elif isinstance(event, ExecutionCompleted):
            progress.update(task_id, description=f"executed {event.sample_id}: {event.status}")
        elif isinstance(event, SampleCompleted):
            progress.advance(task_id)
        elif isinstance(event, RunLimitReached):
            progress.update(task_id, description=f"limit reached: {event.limit_kind}")

    def _action():  # type: ignore[no-untyped-def]
        catalog = _RunnerCatalogAdapter(build_catalog(offline=offline), ref, offline=offline)
        artifact_store = ArtifactStore(
            (output_dir or _default_output_dir()) / "artifacts" / _run_stamp()
        )
        runner = EvalRunner(
            catalog=catalog,
            adapters=adapters,
            targets={"cli-target": target},
            graders=graders,
            artifact_store=artifact_store,
        )
        with progress:
            if checkpoint_dir is None:
                return asyncio.run(runner.run(manifest, event_sink=_sink, limits=effective_limits))
            with RunCheckpoint(
                checkpoint_dir,
                resume=resume,
                retry_interrupted=retry_interrupted,
                retry_errors=retry_errors,
            ) as checkpoint:
                return asyncio.run(
                    runner.run(
                        manifest, event_sink=_sink, checkpoint=checkpoint, limits=effective_limits
                    )
                )

    result = run_cli_command(_action, debug=debug)
    result = _with_contamination(result, manifest)

    resolved_output_dir = output_dir or _default_output_dir()
    report_path, junit_path = _write_run_reports(
        result, resolved_output_dir, junit_output=junit_output
    )

    summary = result.summary
    console.print(
        f"[bold]outcomes[/bold]: total={summary.total} passed={summary.passed} "
        f"failed={summary.failed} partial={summary.partial} errors={summary.errors} "
        f"timeouts={summary.timeouts} cancelled={summary.cancelled} "
        f"abstained={summary.abstained} unavailable={summary.unavailable}"
    )
    if result.halt_reason is not None:
        halt = result.halt_reason
        console.print(
            safe_text(
                f"halted: limit={halt.limit_kind} threshold={halt.threshold} "
                f"observed={halt.observed} skipped_attempts={halt.skipped_attempts}"
            ),
            soft_wrap=True,
        )
    # A sample whose oversized output could not be stored keeps the status
    # and the grade it genuinely earned, so it shows up in `outcomes` above
    # as an ordinary pass or fail and changes no count -- which is correct,
    # but would otherwise make the run look completely clean while some of
    # its evidence was quietly lost. Say so explicitly instead: the whole
    # point of the isolation is that the run survives, not that the loss
    # goes unmentioned.
    spilled = _failed_spill_count(result)
    if spilled:
        # soft_wrap=True for the same reason the report path below uses it,
        # and with more at stake: this line is 146 characters, the console is
        # pinned to width 120 whenever stdout is not a terminal
        # (``cli.app._MIN_CONSOLE_WIDTH``), and the CLI guide tells scripts to
        # check for this warning. Left to Rich's word-wrapping it arrives
        # split, with ``artifacts.output_spill_error`` stranded on a line of
        # its own -- so the one signal that a run lost evidence would break
        # exactly the consumers the guide points at it.
        console.print(
            f"[yellow]warning[/yellow]: {spilled} sample(s) lost their output -- it could not be "
            "written to the artifact store and is not in the report; see "
            "artifacts.output_spill_error",
            soft_wrap=True,
        )
    # soft_wrap=True because the report path must appear on stdout as one
    # single, unbroken piece of text (both scripts and our own tests search
    # the output for the exact path string) -- it must never get broken
    # across multiple lines the way Rich's normal word-wrapping would do
    # once it hits the console's width.
    console.print(safe_text(f"report: {report_path}"), soft_wrap=True)
    if junit_path is not None:
        console.print(safe_text(f"junit: {junit_path}"), soft_wrap=True)

    if result.halt_reason is not None or summary.errors > 0 or summary.timeouts > 0:
        if checkpoint_dir is not None and (summary.errors > 0 or summary.timeouts > 0):
            console.print(
                safe_text(
                    f"hint: retry errored attempts with --checkpoint-dir {checkpoint_dir} "
                    "--resume --retry-errors"
                ),
                soft_wrap=True,
            )
        raise typer.Exit(code=int(ExitCode.INFRASTRUCTURE_ERROR))

    if min_pass_rate is not None or max_failures is not None:
        run_cli_command(
            lambda: _enforce_calibration_gating(result, allow_advisory_gate=allow_advisory_gate),
            debug=debug,
        )
        gates_passed, verdicts = _evaluate_run_gates(
            result, min_pass_rate=min_pass_rate, max_failures=max_failures
        )
        for verdict in verdicts:
            console.print(safe_text(verdict), soft_wrap=True)
        if not gates_passed:
            raise typer.Exit(code=int(ExitCode.QUALITY_GATE_FAILED))


def _failed_spill_count(result: EvalRunResult) -> int:
    """Count distinct samples whose oversized output could not be stored.

    This is deliberately not a ``RunSummary`` field. ``RunSummary`` counts
    how each sample *turned out* -- passed, failed, errored, timed out --
    and a failed spill is none of those: the attempt ran, the grader graded
    it, and only the archiving of the answer went wrong. Adding it there
    would either invent a bucket that isn't an outcome or inflate
    ``errors``, which is exactly the operational-vs-task conflation ADR-0008
    forbids. So it is recomputed here, from the per-sample records, purely
    to tell the person at the terminal that something was lost.

    Counted per ``sample_id``, not per record. ``result.samples`` holds one
    entry per *attempt*, so a run configured with ``attempts=3`` against a
    store that is refusing writes would otherwise report three lost outputs
    for a single sample -- overstating the damage in the one message whose
    whole purpose is to size it accurately.

    The record must also look like one the runner wrote. ``artifacts`` is
    target-controlled, so testing for the key alone would let a target that
    keeps its own upload diagnostics under that name make a perfectly
    healthy run print a warning about evidence it never lost.

    And the output must actually be gone. A spill-failure record does not by
    itself mean anything was lost: ``_spill_failure_result`` records the
    failure whenever the spill boundary raises, but drops the output only
    when it was genuinely oversized, so a boundary that fails *before* the
    size check -- a malformed ``secret_patterns``, which is a per-runner
    setting and therefore fails every sample in the run -- leaves a record
    beside an output that is still sitting right there in the report.
    Counting those would make this warning claim a total loss of evidence on
    a run that lost none, in the one message whose whole purpose is to size
    the loss accurately. ``output is None`` is what the warning is actually
    about.
    """
    return len(
        {
            sample.sample.sample_id
            for sample in result.samples
            if sample.execution.output is None
            and is_output_spill_error_record(sample.execution.artifacts.get(OUTPUT_SPILL_ERROR_KEY))
        }
    )


def _run_stamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f")


def _write_run_reports(
    result: EvalRunResult, destination_dir: Path, *, junit_output: Path | None = None
) -> tuple[Path, Path | None]:
    """Redact ``result`` once, write canonical JSON, and optionally write JUnit XML."""
    destination_dir.mkdir(parents=True, exist_ok=True)
    report_path = destination_dir / f"{result.run_id}.json"
    aggregates = build_report_aggregates(result)
    redacted = apply_redaction(result, DEFAULT_REDACTION_POLICY)
    # Look up each reporter through the central REPORTER_FORMATS registry
    # rather than constructing one directly, so that only formats we've
    # actually registered here -- and therefore verified go through
    # redaction -- can be written. Redaction itself is still applied exactly
    # once, immediately before any write (design §12).
    REPORTER_FORMATS["json"]().write(redacted, report_path, aggregates=aggregates)
    junit_path: Path | None = None
    if junit_output is not None:
        junit_path = REPORTER_FORMATS["junit"]().write(
            redacted, junit_output, aggregates=aggregates
        )
    return (report_path, junit_path)


def write_canonical_report(result: EvalRunResult, destination_dir: Path) -> Path:
    """Write ``result`` to disk as the standard run-report JSON, with secrets stripped out first.

    The secret-stripping step ("redaction" -- see design §12) happens
    exactly once, right here, before anything is written to disk. That
    guarantees every downstream reader of this file -- the
    ``report``/``compare`` commands and anything else that opens it later --
    only ever sees data that never contained an un-redacted API key or
    token. This function is exposed publicly (like
    :func:`build_target_for_document`) specifically so tests can check that
    redaction actually happens, without needing to run a whole evaluation
    first.

    ``aggregates`` is computed via
    :func:`agentic_evalkit.stats.build_report_aggregates`, from the result
    *before* redaction. It includes things like a "Wilson-bounded" pass rate
    (a statistically conservative version of the raw pass rate that accounts
    for how small the sample was), how resources like time/tokens were
    distributed across samples, and "pass@k" (the fraction of samples where
    at least one of several repeated attempts succeeded, when the manifest
    configured more than one attempt per sample). None of that touches the
    actual evidence/output text that redaction is scrubbing -- aggregation
    only ever looks at counts, scores, and resource numbers -- so computing
    it before or after redaction gives the exact same numbers either way.
    It's done before redaction here simply so that this function's one call
    to the redaction step stays the single, obvious place in the code where
    secrets are ever removed.
    """
    report_path, _ = _write_run_reports(result, destination_dir)
    return report_path


def build_target_for_document(
    document: ManifestDocument,
    *,
    allow_private_targets: bool = False,
) -> ExecutionTarget:
    """Construct the concrete execution target ``document.target`` describes.

    Exposed so tests/tools can build the same target a ``run`` invocation
    would use without duplicating the ``_build_target`` dispatch table.
    """
    return _build_target(document.target, allow_private_targets=allow_private_targets)
