"""``agentic-evalkit compare``/``report``: turn a saved run into a comparison or a report.

(A few comments below cite internal project-planning labels like "Slice
4a", "Task 12", or "Task 13" -- these just point back to the
implementation phase that made or built a given decision; they're not
concepts you need to look anything up to understand.)

When ``agentic-evalkit run`` finishes, it writes one JSON file that this
project treats as the single, authoritative record of that run (a choice
made in Slice 4a) -- both commands in this module read that file back
rather than re-running anything. :func:`load_run_result` undoes what
``reporters.json.build_envelope`` did when that file was first written: it
reads the same top-level keys back out of the file and rebuilds them, via
Pydantic's ``model_validate``, into a real
:class:`~agentic_evalkit.models.EvalRunResult` object. So ``compare`` and
``report`` both end up working with the exact same frozen, structured
object a Python caller would get directly from the library -- with no
re-running of the evaluation and no network access needed.

``compare`` (implemented as Task 12) statistically compares two runs'
success rates using a paired bootstrap -- a resampling technique for
estimating how much two matched sets of results could plausibly differ
just by chance, implemented in :func:`agentic_evalkit.stats.compare_runs`.
If the two runs turn out not to be comparable at all (for example, they
used different graders or datasets), that counts as bad input from the
user rather than a system failure: the command exits with code 2 and
lists every specific mismatch it found, since the user is the one who
chose two runs that cannot be meaningfully compared. ``report``
(implemented as Task 13) instead regenerates a JSONL, Markdown, or
self-contained HTML report file from one run's saved JSON. Either way,
that saved JSON file stays the one source of truth, and everything else
here -- comparison statistics, alternate report formats -- is derived
from it, never the other way around.
"""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

if TYPE_CHECKING:
    from pydantic import JsonValue

    from agentic_evalkit.ports.graders import Grader

from agentic_evalkit.artifacts import ArtifactStore
from agentic_evalkit.cli._scoring import (
    KNOWN_GRADERS,
    declarative_grader,
    enforce_calibration_gating,
    evaluate_run_gates,
    validate_run_gates,
)
from agentic_evalkit.cli.app import (
    ExitCode,
    app,
    console,
    print_output,
    run_cli_command,
    safe_text,
)
from agentic_evalkit.components import load_component_bundle
from agentic_evalkit.errors import ManifestValidationError
from agentic_evalkit.manifest import load_manifest
from agentic_evalkit.models import EvalRunResult
from agentic_evalkit.redaction import DEFAULT_REDACTION_POLICY, apply_redaction
from agentic_evalkit.reporters import REPORTER_FORMATS, HtmlComparisonReporter, Reporter
from agentic_evalkit.runner import EvalRunner
from agentic_evalkit.stats import ComparisonResult, build_report_aggregates, compare_runs

__all__ = ["compare", "load_run_result", "report", "score"]

#: The top-level keys, out of everything ``build_envelope`` writes, that are
#: actually needed to rebuild an ``EvalRunResult`` object. The envelope also
#: contains ``provenance`` and ``generated_at``, but those two are only
#: extra information echoed into the file for a human or another tool to
#: read -- they aren't fields ``EvalRunResult`` itself has, so they're
#: deliberately left out of this tuple. ``model_validate`` recomputes
#: provenance on its own anyway, from the manifest and resolved-dataset
#: values it gets back from the keys listed here.
_REQUIRED_ENVELOPE_KEYS = (
    "run_id",
    "manifest",
    "resolved_dataset",
    "summary",
    "samples",
    "started_at",
    "finished_at",
)


def load_run_result(path: str | Path) -> EvalRunResult:
    """Read a saved run's JSON file back into a real :class:`EvalRunResult` object.

    This does exactly the reverse of what ``reporters.json.build_envelope``
    did when it first wrote that file: it takes the envelope's ``run_id``,
    ``manifest``, ``resolved_dataset``, ``summary``, ``samples``,
    ``started_at``, and ``finished_at`` keys and validates them back into
    the frozen ``EvalRunResult`` model via Pydantic's ``model_validate``
    (which, along the way, also re-parses the nested manifest,
    resolved-dataset, sample, and summary objects that those keys contain).
    ``schema_version`` gets checked too, as part of ``EvalRunResult``'s own
    validation.

    Raises:
        ManifestValidationError: Raised if the file can't be found or read,
            isn't valid JSON, doesn't decode to a JSON object, is missing
            one of the required keys listed above, or fails
            ``EvalRunResult``'s own validation. ``context["errors"]`` spells
            out exactly what went wrong, so a caller sees an actionable
            message at the CLI level instead of a raw Python traceback.
    """
    resolved_path = Path(path)
    try:
        raw_text = resolved_path.read_text(encoding="utf-8")
    except OSError as error:
        raise ManifestValidationError(
            message=f"could not read run file {resolved_path}: {error}",
            context={
                "path": str(resolved_path),
                "errors": ({"path": "<file>", "message": str(error)},),
            },
        ) from error

    try:
        envelope = json.loads(raw_text)
    except json.JSONDecodeError as error:
        raise ManifestValidationError(
            message=f"run file {resolved_path} is not valid JSON: {error}",
            context={
                "path": str(resolved_path),
                "errors": ({"path": "<root>", "message": str(error)},),
            },
        ) from error

    if not isinstance(envelope, dict):
        raise ManifestValidationError(
            message=f"run file {resolved_path} must decode to a JSON object",
            context={
                "path": str(resolved_path),
                "errors": ({"path": "<root>", "message": "expected a JSON object"},),
            },
        )

    missing = [key for key in _REQUIRED_ENVELOPE_KEYS if key not in envelope]
    if missing:
        raise ManifestValidationError(
            message=(
                f"run file {resolved_path} is not a canonical run report (missing keys: {missing})"
            ),
            context={
                "path": str(resolved_path),
                "errors": tuple(
                    {"path": key, "message": "required envelope key"} for key in missing
                ),
            },
        )

    model_input = {key: envelope[key] for key in _REQUIRED_ENVELOPE_KEYS}
    if "schema_version" in envelope:
        model_input["schema_version"] = envelope["schema_version"]
    if "halt_reason" in envelope:
        model_input["halt_reason"] = envelope["halt_reason"]
    if "parent_run_id" in envelope:
        model_input["parent_run_id"] = envelope["parent_run_id"]
    try:
        return EvalRunResult.model_validate(model_input)
    except ValueError as error:
        raise ManifestValidationError(
            message=f"run file {resolved_path} failed run-result validation",
            context={
                "path": str(resolved_path),
                "errors": ({"path": "<root>", "message": str(error)},),
            },
        ) from error


# --- compare ----------------------------------------------------------------


_GATE_MODES = ("ci", "point")
_COMPARE_FORMATS = ("table", "json", "html")


def _validate_compare_format(format_: str) -> None:
    if format_ not in _COMPARE_FORMATS:
        raise ManifestValidationError(
            message=f"--format must be one of {list(_COMPARE_FORMATS)}, got {format_!r}",
            context={"errors": ({"path": "format", "message": f"invalid format {format_!r}"},)},
        )


def _validate_bootstrap_samples(value: int) -> None:
    if not (100 <= value <= 10_000):
        raise ManifestValidationError(
            message=(f"--bootstrap-samples must be in [100, 10000], got {value}"),
            context={
                "errors": ({"path": "bootstrap_samples", "message": "must be in [100, 10000]"},)
            },
        )


def _validate_regression_gate(*, max_regression: float | None, gate_mode: str) -> None:
    if gate_mode not in _GATE_MODES:
        raise ManifestValidationError(
            message=f"--gate-mode must be one of {list(_GATE_MODES)}, got {gate_mode!r}",
            context={"errors": ({"path": "gate_mode", "message": f"invalid mode {gate_mode!r}"},)},
        )
    if max_regression is not None and (
        math.isnan(max_regression) or math.isinf(max_regression) or max_regression < 0.0
    ):
        raise ManifestValidationError(
            message=f"--max-regression must be a finite float >= 0.0, got {max_regression}",
            context={
                "errors": ({"path": "max_regression", "message": "must be a finite float >= 0.0"},)
            },
        )


def _evaluate_regression_gate(
    comparison: ComparisonResult, *, max_regression: float, gate_mode: str
) -> tuple[bool, float]:
    """Evaluate a regression gate against ``comparison``.

    Returns ``(passed, observed)`` where ``observed`` is ``upper_percentile``
    in ``"ci"`` mode and ``estimate`` in ``"point"`` mode.
    """
    observed = comparison.upper_percentile if gate_mode == "ci" else comparison.estimate
    return (observed >= -max_regression, observed)


@app.command()
def compare(
    left: Annotated[
        Path, typer.Argument(help="Baseline run's saved JSON file (from 'agentic-evalkit run').")
    ],
    right: Annotated[
        Path, typer.Argument(help="Candidate run's saved JSON file (from 'agentic-evalkit run').")
    ],
    bootstrap_samples: Annotated[
        int,
        typer.Option(
            "--bootstrap-samples",
            help="Number of resamples to draw for the bootstrap confidence interval (100-10000).",
        ),
    ] = 1000,
    seed: Annotated[
        int,
        typer.Option(
            "--seed",
            help="Random seed for resampling, so the same seed always reproduces the same result.",
        ),
    ] = 0,
    allow_cross_environment: Annotated[
        bool,
        typer.Option(
            "--allow-cross-environment",
            help=(
                "Allow comparing two runs even if they were produced on different "
                "machines/environments or different code versions (i.e., their "
                "environment_fingerprint and/or code_fingerprint differ), instead of refusing "
                "the comparison outright (ADR-0015). Every other consistency check between the "
                "two runs is still enforced."
            ),
        ),
    ] = False,
    max_regression: Annotated[
        float | None,
        typer.Option(
            "--max-regression",
            help=(
                "Opt-in regression gate: maximum allowed pass-rate drop (non-negative float). "
                "Exits with code 6 when breached."
            ),
        ),
    ] = None,
    gate_mode: Annotated[
        str,
        typer.Option(
            "--gate-mode",
            help=(
                "Regression gate mode: 'ci' fails when upper_percentile < -max-regression "
                "(default); 'point' fails when estimate < -max-regression."
            ),
        ),
    ] = "ci",
    format_: Annotated[
        str, typer.Option("--format", help="Output format: table, json, or html.")
    ] = "table",
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            help="Where to write the self-contained HTML diff report when --format html is used.",
        ),
    ] = None,
    debug: Annotated[bool, typer.Option("--debug", help="Show full tracebacks on error.")] = False,
) -> None:
    """Compare two runs' paired success rates, with a confidence interval from a seeded bootstrap.

    If the two runs are not actually compatible with each other -- say, they
    used a different dataset revision, adapter, grader, target, or sampling
    policy -- that counts as the user choosing two things that can't be
    meaningfully compared, not a provider or infrastructure problem. So the
    command exits with code 2 and lists every specific mismatch it found.
    ``--allow-cross-environment`` narrowly waives just an
    environment_fingerprint and/or code_fingerprint mismatch -- meaning the
    two runs were produced on different machines/environments or different
    code versions (ADR-0015) -- while every other consistency check between
    the two runs still applies. Any field waived this way is reported back
    to you, never silently dropped.
    """

    def _action() -> tuple[EvalRunResult, EvalRunResult, ComparisonResult]:
        _validate_bootstrap_samples(bootstrap_samples)
        _validate_regression_gate(max_regression=max_regression, gate_mode=gate_mode)
        _validate_compare_format(format_)
        left_run = load_run_result(left)
        right_run = load_run_result(right)
        comparison_result = compare_runs(
            left_run,
            right_run,
            bootstrap_samples=bootstrap_samples,
            seed=seed,
            allow_cross_environment=allow_cross_environment,
        )
        return left_run, right_run, comparison_result

    left_run, right_run, comparison = run_cli_command(_action, debug=debug)
    gate_passed = True
    observed_metric: float | None = None
    gate_payload: dict[str, JsonValue] | None = None
    if max_regression is not None:
        gate_passed, observed_metric = _evaluate_regression_gate(
            comparison, max_regression=max_regression, gate_mode=gate_mode
        )
        gate_payload = {
            "passed": gate_passed,
            "mode": gate_mode,
            "max_regression": max_regression,
            "threshold": -max_regression,
            "observed": observed_metric,
        }

    if format_ == "html":
        redacted_left = apply_redaction(left_run, DEFAULT_REDACTION_POLICY)
        redacted_right = apply_redaction(right_run, DEFAULT_REDACTION_POLICY)
        destination = (
            output if output is not None else right.with_name(f"{left.stem}-vs-{right.stem}.html")
        )
        written = HtmlComparisonReporter().write(
            redacted_left,
            redacted_right,
            comparison,
            destination,
            gate=gate_payload,
        )
        console.print(safe_text(f"report: {written}"), soft_wrap=True)
        if max_regression is not None and observed_metric is not None:
            status_label = "PASS" if gate_passed else "FAIL"
            metric_label = "upper_percentile" if gate_mode == "ci" else "estimate"
            console.print(
                safe_text(
                    f"gate: {status_label} (mode={gate_mode} {metric_label}={observed_metric:.4f} "
                    f"threshold>={-max_regression:.4f} max_regression={max_regression:.4f})"
                ),
                soft_wrap=True,
            )
            if not gate_passed:
                raise typer.Exit(code=int(ExitCode.QUALITY_GATE_FAILED))
        return

    if format_ == "json":
        payload = comparison.model_dump(mode="json")
        if gate_payload is not None:
            payload["gate"] = gate_payload
        print_output(payload, format_=format_)
        if not gate_passed:
            raise typer.Exit(code=int(ExitCode.QUALITY_GATE_FAILED))
        return

    waived_segment = (
        f" waived={','.join(comparison.waived_provenance_fields)}"
        if comparison.waived_provenance_fields
        else ""
    )
    console.print(
        safe_text(
            f"estimate={comparison.estimate:.4f} "
            f"2.5th={comparison.lower_percentile:.4f} "
            f"97.5th={comparison.upper_percentile:.4f} "
            f"paired={comparison.paired_count} "
            f"seed={comparison.seed}"
            f"{waived_segment}"
        ),
        soft_wrap=True,
    )
    if comparison.left_only_count or comparison.right_only_count:
        console.print(
            safe_text(
                f"warning: unpaired observations were left out "
                f"(left_only={comparison.left_only_count} "
                f"right_only={comparison.right_only_count}); "
                "the estimate covers only the paired subset"
            ),
            soft_wrap=True,
        )
    if max_regression is not None and observed_metric is not None:
        status_label = "PASS" if gate_passed else "FAIL"
        metric_label = "upper_percentile" if gate_mode == "ci" else "estimate"
        console.print(
            safe_text(
                f"gate: {status_label} (mode={gate_mode} {metric_label}={observed_metric:.4f} "
                f"threshold>={-max_regression:.4f} max_regression={max_regression:.4f})"
            ),
            soft_wrap=True,
        )
        if not gate_passed:
            raise typer.Exit(code=int(ExitCode.QUALITY_GATE_FAILED))


# --- report -----------------------------------------------------------------

# This dict is built directly from REPORTER_FORMATS -- the one master list
# (defined in reporters/__init__.py) of every report format this project
# knows how to write -- instead of listing the formats again by hand here.
# That way this command can never quietly drift out of sync with that
# master list: add a new format to REPORTER_FORMATS and this command can
# already regenerate it, and nothing can be written by some other path
# without also being registered there (that "every writable format must
# come from the one registry" rule is tracked as Story 2.2 / R-002). "json"
# itself is left out here because this command's whole job is to
# regenerate other formats starting from a run's canonical JSON file --
# "canonical" meaning that saved file is already treated as the one
# authoritative record of the run -- so regenerating "json" from "json"
# would be pointless.
_REPORTERS: dict[str, Reporter] = {
    name: reporter_type() for name, reporter_type in REPORTER_FORMATS.items() if name != "json"
}


@app.command()
def report(
    source: Annotated[
        Path,
        typer.Argument(
            help="The run's saved JSON file to build a report from (from 'agentic-evalkit run')."
        ),
    ],
    format_: Annotated[
        str, typer.Option("--format", help="Output format: jsonl, markdown, html, or junit.")
    ] = "markdown",
    output: Annotated[
        Path | None, typer.Option("--output", help="Where to write the regenerated report.")
    ] = None,
    debug: Annotated[bool, typer.Option("--debug", help="Show full tracebacks on error.")] = False,
) -> None:
    """Regenerate a JSONL, Markdown, or self-contained HTML report from a run's saved JSON.

    "Self-contained" for the HTML report means that one HTML file has
    everything it needs embedded in it (styles, data, and so on) -- it
    doesn't load anything else, so it can be opened directly or emailed
    around. Before rendering, this command re-applies the project's
    default redaction policy (the step that blanks out anything that looks
    like a secret). ``run`` already writes out redacted JSON in the first
    place, so doing it again here is just a defense-in-depth safety net --
    for example, a run file produced by an older version of this tool, or
    hand-edited afterward, might not already be clean. Either way, a
    credential-shaped piece of evidence can never make it into a
    regenerated report.

    ``aggregates`` (the summary statistics shown in the report) is
    recomputed here, via :func:`agentic_evalkit.stats.build_report_aggregates`,
    rather than simply copied from the source file's own ``"aggregates"``
    key -- which only exists on JSON reports written after that field was
    added to the format. Recomputing it fresh from the reconstructed
    ``EvalRunResult`` means every regenerated report includes these
    statistics, even one regenerated from an older or hand-edited run file
    that predates that field.
    """

    def _action() -> Path:
        if format_ not in _REPORTERS:
            raise ManifestValidationError(
                message=(f"unknown report format {format_!r}; choose one of {sorted(_REPORTERS)}"),
                context={"errors": ({"path": "format", "message": f"unknown format {format_!r}"},)},
            )
        run = apply_redaction(load_run_result(source), DEFAULT_REDACTION_POLICY)
        default_suffix = _SUFFIXES.get(format_, f".{format_}")
        destination = output if output is not None else source.with_suffix(default_suffix)
        return _REPORTERS[format_].write(run, destination, aggregates=build_report_aggregates(run))

    destination = run_cli_command(_action, debug=debug)
    console.print(safe_text(f"report: {destination}"), soft_wrap=True)


#: Default output suffix per format when ``--output`` is omitted.
_SUFFIXES = {"jsonl": ".jsonl", "markdown": ".md", "html": ".html", "junit": ".xml"}


# --- score ------------------------------------------------------------------


def _resolve_score_grader(
    *,
    grader_name: str | None,
    manifest_path: Path | None,
    existing_compatibility_rules: dict[str, JsonValue],
    allow_private_judge_url: bool = False,
    allow_custom_credential_hook: bool = False,
) -> tuple[str, Grader, dict[str, JsonValue] | None]:
    """Resolve a built-in or manifest component-bundle grader without importing any target."""
    if grader_name is None and manifest_path is None:
        raise ManifestValidationError(
            message="specify --grader or --manifest to select a grader for scoring",
            context={
                "errors": ({"path": "grader", "message": "required when --manifest is omitted"},)
            },
        )

    graders: dict[str, Grader] = dict(KNOWN_GRADERS)
    compatibility_rules: dict[str, JsonValue] | None = None
    selected_name = grader_name

    if manifest_path is not None:
        document = load_manifest(
            manifest_path,
            allow_private_judge_url=allow_private_judge_url,
        )
        if document.components is not None:
            loaded = load_component_bundle(document.components)
            component_grader_name = f"component-grader@1:{loaded.identity.fingerprint}"
            graders[component_grader_name] = loaded.bundle.grader
            if selected_name is None or selected_name == component_grader_name:
                selected_name = component_grader_name
                compatibility_rules = dict(existing_compatibility_rules)
                compatibility_rules["component_factory"] = dict(loaded.identity.as_manifest_value())
        elif selected_name in (None, document.manifest.grader):
            if document.grader_config is not None:
                selected_name, graders[selected_name] = declarative_grader(
                    document.grader_config,
                    allow_private_urls=allow_private_judge_url,
                    allow_custom_credential_hook=allow_custom_credential_hook,
                )
            else:
                selected_name = document.manifest.grader

    if selected_name is None or selected_name not in graders:
        raise ManifestValidationError(
            message=(f"unknown grader {selected_name!r}; known graders: {sorted(graders)}"),
            context={
                "errors": ({"path": "grader", "message": f"unknown grader {selected_name!r}"},)
            },
        )
    return (selected_name, graders[selected_name], compatibility_rules)


@app.command()
def score(
    source: Annotated[
        Path,
        typer.Argument(
            help="Saved canonical run JSON file to rescore offline (from 'agentic-evalkit run')."
        ),
    ],
    grader: Annotated[
        str | None,
        typer.Option(
            "--grader",
            help="Built-in grader name to apply (e.g. normalized-exact@1, judge-reference@1).",
        ),
    ] = None,
    manifest: Annotated[
        Path | None,
        typer.Option(
            "--manifest",
            help="Optional manifest YAML file to resolve a grader or component bundle.",
        ),
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            help=(
                "Where to write the rescored canonical run JSON file. "
                "Must not overwrite the input file in place."
            ),
        ),
    ] = None,
    artifact_dir: Annotated[
        Path | None,
        typer.Option(
            "--artifact-dir",
            help=(
                "Directory containing spilled execution output artifacts to reload before grading."
            ),
        ),
    ] = None,
    concurrency: Annotated[
        int | None,
        typer.Option(
            "--concurrency",
            help="Override how many samples are graded concurrently.",
        ),
    ] = None,
    min_pass_rate: Annotated[
        float | None,
        typer.Option(
            "--min-pass-rate",
            help=(
                "Opt-in quality gate: minimum definitive pass rate in [0.0, 1.0]. "
                "Exits 6 on breach."
            ),
        ),
    ] = None,
    max_failures: Annotated[
        int | None,
        typer.Option(
            "--max-failures",
            help="Opt-in quality gate: maximum definitive failures (>= 0). Exits 6 on breach.",
        ),
    ] = None,
    allow_advisory_gate: Annotated[
        bool,
        typer.Option(
            "--allow-advisory-gate",
            help="Allow quality gates to evaluate advisory-only (hard_gate=False) grades.",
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
    debug: Annotated[bool, typer.Option("--debug", help="Show full tracebacks on error.")] = False,
) -> None:
    """Rescore a saved canonical run JSON file offline with a new grader and zero target calls."""

    def _action() -> tuple[EvalRunResult, Path]:
        validate_run_gates(min_pass_rate=min_pass_rate, max_failures=max_failures)
        if concurrency is not None and concurrency < 1:
            raise ManifestValidationError(
                message=f"--concurrency must be >= 1, got {concurrency}",
                context={"errors": ({"path": "concurrency", "message": "must be >= 1"},)},
            )
        if output is not None and output.resolve() == source.resolve():
            raise ManifestValidationError(
                message=(
                    f"refusing to overwrite source run file in place ({source}); "
                    "choose a different --output path"
                ),
                context={"errors": ({"path": "output", "message": "cannot equal source path"},)},
            )
        artifact_store: ArtifactStore | None = None
        if artifact_dir is not None:
            if not artifact_dir.is_dir():
                raise ManifestValidationError(
                    message=f"artifact directory does not exist: {artifact_dir}",
                    context={
                        "errors": ({"path": "artifact_dir", "message": "directory does not exist"},)
                    },
                )
            artifact_store = ArtifactStore(artifact_dir)

        source_run = load_run_result(source)
        resolved_name, resolved_grader, compatibility_rules = _resolve_score_grader(
            grader_name=grader,
            manifest_path=manifest,
            existing_compatibility_rules=source_run.manifest.baseline_compatibility_rules,
            allow_private_judge_url=allow_private_judge_url,
            allow_custom_credential_hook=allow_custom_credential_hook,
        )
        runner = EvalRunner(artifact_store=artifact_store)
        rescored = asyncio.run(
            runner.rescore(
                source_run,
                resolved_grader,
                grader_name=resolved_name,
                artifact_store=artifact_store,
                concurrency=concurrency,
                baseline_compatibility_rules=compatibility_rules,
            )
        )
        destination = output if output is not None else source.parent / f"{rescored.run_id}.json"
        if destination.resolve() == source.resolve():
            raise ManifestValidationError(
                message=(
                    f"refusing to overwrite source run file in place ({source}); "
                    "choose a different --output path"
                ),
                context={"errors": ({"path": "output", "message": "cannot equal source path"},)},
            )
        aggregates = build_report_aggregates(rescored)
        redacted = apply_redaction(rescored, DEFAULT_REDACTION_POLICY)
        written = REPORTER_FORMATS["json"]().write(redacted, destination, aggregates=aggregates)
        return (rescored, written)

    rescored, report_path = run_cli_command(_action, debug=debug)
    summary = rescored.summary
    console.print(
        f"[bold]outcomes[/bold]: total={summary.total} passed={summary.passed} "
        f"failed={summary.failed} partial={summary.partial} errors={summary.errors} "
        f"timeouts={summary.timeouts} cancelled={summary.cancelled} "
        f"abstained={summary.abstained} unavailable={summary.unavailable}"
    )
    console.print(safe_text(f"report: {report_path}"), soft_wrap=True)

    if min_pass_rate is not None or max_failures is not None:
        run_cli_command(
            lambda: enforce_calibration_gating(rescored, allow_advisory_gate=allow_advisory_gate),
            debug=debug,
        )
        gates_passed, verdicts = evaluate_run_gates(
            rescored, min_pass_rate=min_pass_rate, max_failures=max_failures
        )
        for verdict in verdicts:
            console.print(safe_text(verdict), soft_wrap=True)
        if not gates_passed:
            raise typer.Exit(code=int(ExitCode.QUALITY_GATE_FAILED))
