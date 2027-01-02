"""Self-contained HTML reporters for single runs and run-to-run diffs (design §11.3).

Renders each report as a single HTML file with all CSS, JSON data, and
JavaScript embedded directly in the page. Neither report ever makes an
external network request for scripts, fonts, analytics, or stylesheets, so
both work identically offline or online. When JavaScript is disabled, each
page still renders a readable static summary and sample table via a
``<noscript>`` notice and server-rendered markup.

Jinja2 autoescaping is enabled for all packaged templates, and the embedded
JSON escapes ``</`` to ``<\\/`` so model- or target-controlled payloads such
as ``</script>`` cannot break out of their ``<script type="application/json">``
element. Client-side DOM updates insert untrusted strings exclusively via
``textContent``.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from jinja2 import Environment, PackageLoader, select_autoescape

from agentic_evalkit.models.runs import RunLimitKind
from agentic_evalkit.reporters.json import (
    _atomic_write_text,
    _default_generated_at,
    build_envelope,
)
from agentic_evalkit.stats.compare import build_sample_diffs

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from pydantic import JsonValue

    from agentic_evalkit.models import EvalRunResult, ResolvedDataset, RunHaltReason, SampleResult
    from agentic_evalkit.stats.compare import ComparisonResult, RunDiffSummary

_TEMPLATE_NAME = "report.html.j2"
_COMPARE_TEMPLATE_NAME = "compare_report.html.j2"
_PREVIEW_LIMIT = 400
_LINE_BREAK_RE = re.compile(r"[\r\n]+")
_UTC_TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M:%S UTC"

_PROVENANCE_FIELD_LABELS: dict[str, str] = {
    "adapter": "Adapter",
    "grader": "Grader",
    "target_name": "Target name",
    "target_fingerprint_policy": "Target fingerprint policy",
    "target_fingerprint": "Target fingerprint",
    "sampling.temperature": "Sampling temperature",
    "sampling.seed": "Sampling seed",
    "attempts": "Attempt count",
    "environment_fingerprint": "Environment fingerprint",
    "code_fingerprint": "Code fingerprint",
    "dataset_id": "Dataset ID",
    "revision": "Dataset revision",
    "config": "Dataset config",
    "split": "Dataset split",
}

_LIMIT_KIND_LABELS: dict[RunLimitKind, str] = {
    RunLimitKind.COST: "cost",
    RunLimitKind.TOKENS: "token",
    RunLimitKind.TIME: "time",
    RunLimitKind.ERROR_COUNT: "error count",
    RunLimitKind.ERROR_RATE: "error rate",
}


def _format_dataset_split(dataset: ResolvedDataset) -> str:
    parts = [part.strip() for part in (dataset.config, dataset.split) if part and part.strip()]
    if not parts:
        return "Not specified"
    return " / ".join(parts)


def _format_timestamp(value: datetime | str | None, *, fallback: str = "Unfinished") -> str:
    if value is None:
        return fallback
    if isinstance(value, datetime):
        utc_dt = value.astimezone(UTC) if value.tzinfo is not None else value.replace(tzinfo=UTC)
        return utc_dt.strftime(_UTC_TIMESTAMP_FORMAT)
    cleaned = value.strip()
    if not cleaned:
        return fallback
    try:
        parsed = datetime.fromisoformat(cleaned)
    except ValueError:
        return cleaned
    utc_dt = parsed.astimezone(UTC) if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)
    return utc_dt.strftime(_UTC_TIMESTAMP_FORMAT)


def _format_fingerprint(value: str | None) -> str:
    if value is None or not value.strip():
        return "Not recorded"
    return value


def _format_limit_value(kind: RunLimitKind, value: int | float) -> str:
    if kind is RunLimitKind.COST:
        # Two decimals would show a limit under a cent as $0.00.
        return f"${value:.2g}" if 0 < value < 0.01 else f"${value:,.2f}"
    if kind is RunLimitKind.TOKENS:
        count = round(value)
        unit = "token" if count == 1 else "tokens"
        return f"{count:,} {unit}"
    if kind is RunLimitKind.TIME:
        return f"{value:.1f} s"
    if kind is RunLimitKind.ERROR_COUNT:
        count = round(value)
        unit = "error" if count == 1 else "errors"
        return f"{count:,} {unit}"
    return f"{value * 100:.1f}%"


def _format_halt_detail(halt_reason: RunHaltReason) -> str:
    label = _LIMIT_KIND_LABELS[halt_reason.limit_kind]
    threshold_text = _format_limit_value(halt_reason.limit_kind, halt_reason.threshold)
    observed_text = _format_limit_value(halt_reason.limit_kind, halt_reason.observed)
    attempt_word = "attempt" if halt_reason.skipped_attempts == 1 else "attempts"
    return (
        f"The {label} limit of {threshold_text} was reached at {observed_text}, "
        f"and {halt_reason.skipped_attempts:,} {attempt_word} did not run."
    )


def _format_halt_reason(halt_reason: RunHaltReason) -> str:
    return f"{_format_halt_detail(halt_reason)} The counts below cover only the attempts that did."


def _format_provenance_field_label(field_name: str) -> str:
    mapped = _PROVENANCE_FIELD_LABELS.get(field_name)
    if mapped is not None:
        return mapped
    return field_name.replace(".", " ").replace("_", " ").strip().capitalize()


def _join_human_list(items: Sequence[str]) -> str:
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return f"{', '.join(items[:-1])}, and {items[-1]}"


def _build_run_view_model(run: EvalRunResult, *, generated_at: str) -> dict[str, object]:
    return {
        "dataset_split": _format_dataset_split(run.resolved_dataset),
        "generated_at": _format_timestamp(generated_at, fallback="Not recorded"),
        "started_at": _format_timestamp(run.started_at),
        "finished_at": _format_timestamp(run.finished_at, fallback="Unfinished"),
        "environment_fingerprint": _format_fingerprint(run.manifest.environment_fingerprint),
        "code_fingerprint": _format_fingerprint(run.manifest.code_fingerprint),
        "halt_summary": (
            _format_halt_reason(run.halt_reason) if run.halt_reason is not None else None
        ),
    }


def _build_comparison_view_model(
    left: EvalRunResult,
    right: EvalRunResult,
    comparison: ComparisonResult,
    *,
    generated_at: str,
) -> dict[str, object]:
    waived_set = frozenset(comparison.waived_provenance_fields)
    waived_labels = tuple(
        _format_provenance_field_label(field) for field in comparison.waived_provenance_fields
    )
    left_finished = _format_timestamp(left.finished_at, fallback="Unfinished")
    right_finished = _format_timestamp(right.finished_at, fallback="Unfinished")
    left_split = _format_dataset_split(left.resolved_dataset)
    right_split = _format_dataset_split(right.resolved_dataset)
    left_env = _format_fingerprint(left.manifest.environment_fingerprint)
    right_env = _format_fingerprint(right.manifest.environment_fingerprint)
    left_code = _format_fingerprint(left.manifest.code_fingerprint)
    right_code = _format_fingerprint(right.manifest.code_fingerprint)

    provenance_rows: list[dict[str, object]] = [
        {
            "key": "run_name",
            "label": "Run name",
            "baseline": left.manifest.run_name,
            "candidate": right.manifest.run_name,
            "waived": False,
            "baseline_muted": False,
            "candidate_muted": False,
        },
        {
            "key": "started_at",
            "label": "Started at",
            "baseline": _format_timestamp(left.started_at),
            "candidate": _format_timestamp(right.started_at),
            "waived": False,
            "baseline_muted": False,
            "candidate_muted": False,
        },
        {
            "key": "finished_at",
            "label": "Finished at",
            "baseline": left_finished,
            "candidate": right_finished,
            "waived": False,
            "baseline_muted": left.finished_at is None,
            "candidate_muted": right.finished_at is None,
        },
        {
            "key": "dataset_split",
            "label": "Dataset split",
            "baseline": left_split,
            "candidate": right_split,
            "waived": False,
            "baseline_muted": left_split == "Not specified",
            "candidate_muted": right_split == "Not specified",
        },
        {
            "key": "environment_fingerprint",
            "label": _format_provenance_field_label("environment_fingerprint"),
            "baseline": left_env,
            "candidate": right_env,
            "waived": "environment_fingerprint" in waived_set,
            "baseline_muted": left_env == "Not recorded",
            "candidate_muted": right_env == "Not recorded",
        },
        {
            "key": "code_fingerprint",
            "label": _format_provenance_field_label("code_fingerprint"),
            "baseline": left_code,
            "candidate": right_code,
            "waived": "code_fingerprint" in waived_set,
            "baseline_muted": left_code == "Not recorded",
            "candidate_muted": right_code == "Not recorded",
        },
    ]

    halt_entries: list[dict[str, str]] = [
        {
            "role": role,
            "run_id": run.run_id,
            "detail": _format_halt_detail(run.halt_reason),
        }
        for role, run in (("Baseline", left), ("Candidate", right))
        if run.halt_reason is not None
    ]
    halt_roles_summary = _join_human_list([entry["role"].lower() for entry in halt_entries])

    return {
        "dataset_split": right_split,
        "generated_at": _format_timestamp(generated_at, fallback="Not recorded"),
        "waived_labels": waived_labels,
        "waived_summary": _join_human_list(waived_labels),
        "waived_count": len(waived_labels),
        "has_waived_provenance": bool(waived_labels),
        "provenance_rows": provenance_rows,
        "halt_entries": halt_entries,
        "has_early_halt": bool(halt_entries),
        "halt_roles_summary": halt_roles_summary,
    }


def _outcome(sample: SampleResult) -> str:
    if sample.grade is not None:
        return str(sample.grade.status.value)
    return str(sample.execution.status.value)


def _filter_bucket(outcome: str) -> str:
    if outcome == "failed":
        return "error"
    if outcome == "completed":
        return "ungraded"
    return outcome


def _filter_counts(sample_rows: list[dict[str, object]]) -> dict[str, int]:
    counts: dict[str, int] = {
        "all": len(sample_rows),
        "pass": 0,
        "fail": 0,
        "partial": 0,
        "error": 0,
        "timeout": 0,
        "cancelled": 0,
        "abstain": 0,
        "unavailable": 0,
        "ungraded": 0,
    }
    for row in sample_rows:
        bucket = str(row["filter_bucket"])
        counts[bucket] = counts.get(bucket, 0) + 1
    return counts


def _output_text(sample: SampleResult) -> str:
    output = sample.execution.output
    if output is None:
        return "-"
    if isinstance(output, str):
        text = output
    elif isinstance(output, dict):
        if len(output) == 1:
            only_value = next(iter(output.values()))
            text = (
                only_value
                if isinstance(only_value, str)
                else json.dumps(output, sort_keys=True, ensure_ascii=False)
            )
        elif isinstance(output.get("text"), str):
            text = str(output["text"])
        elif isinstance(output.get("answer"), str):
            text = str(output["answer"])
        else:
            text = json.dumps(output, sort_keys=True, ensure_ascii=False)
    else:
        text = json.dumps(output, sort_keys=True, ensure_ascii=False)
    return _LINE_BREAK_RE.sub(" ", text)


def _preview_text(text: str, *, limit: int = _PREVIEW_LIMIT) -> str:
    if len(text) <= limit:
        return text
    return f"{text[:limit]}..."


def _total_tokens(sample: SampleResult) -> int | None:
    input_tokens = sample.execution.input_tokens
    output_tokens = sample.execution.output_tokens
    if input_tokens is None and output_tokens is None:
        return None
    return (input_tokens or 0) + (output_tokens or 0)


def _sample_row(sample: SampleResult) -> dict[str, object]:
    outcome = _outcome(sample)
    return {
        "sample_id": sample.sample.sample_id,
        "attempt": sample.execution.attempt,
        "execution_status": sample.execution.status.value,
        "outcome": outcome,
        "filter_bucket": _filter_bucket(outcome),
        "score": sample.grade.score if sample.grade is not None else None,
        "latency_ms": sample.execution.latency_ms,
        "input_tokens": sample.execution.input_tokens,
        "output_tokens": sample.execution.output_tokens,
        "total_tokens": _total_tokens(sample),
        "cost_usd": sample.execution.cost_usd,
        "tool_calls_count": len(sample.execution.tool_calls),
        "has_error": sample.execution.error is not None,
        "output_preview": _preview_text(_output_text(sample)),
    }


def _safe_embedded_json(payload: object) -> str:
    # If any string value in the JSON contains "</" (for example, part of a
    # "</script>" tag that shows up inside a sample's output), a browser
    # reading the raw HTML would see it as the end of this <script> block
    # and cut the page off early. Escaping it to "<\/" prevents that, and is
    # safe: once JavaScript parses this text, "\/" reads back as an ordinary
    # "/", so the actual data is unchanged.
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return raw.replace("</", "<\\/")


def _embedded_run_json(
    run: EvalRunResult,
    *,
    aggregates: dict[str, JsonValue] | None,
    generated_at: str,
) -> str:
    envelope = build_envelope(run, aggregates=aggregates, generated_at=generated_at)
    return _safe_embedded_json(envelope)


def _diff_rows(
    left: EvalRunResult,
    right: EvalRunResult,
    diff_summary: RunDiffSummary,
) -> list[dict[str, object]]:
    left_index: dict[tuple[str, int], tuple[int, SampleResult]] = {
        (item.sample.sample_id, item.execution.attempt): (idx, item)
        for idx, item in enumerate(left.samples)
    }
    right_index: dict[tuple[str, int], tuple[int, SampleResult]] = {
        (item.sample.sample_id, item.execution.attempt): (idx, item)
        for idx, item in enumerate(right.samples)
    }
    rows: list[dict[str, object]] = []
    for entry in diff_summary.entries:
        key = (entry.sample_id, entry.attempt)
        left_pair = left_index.get(key)
        right_pair = right_index.get(key)
        left_preview = _preview_text(_output_text(left_pair[1])) if left_pair is not None else "-"
        right_preview = (
            _preview_text(_output_text(right_pair[1])) if right_pair is not None else "-"
        )
        rows.append(
            {
                "sample_id": entry.sample_id,
                "attempt": entry.attempt,
                "transition": entry.transition.value,
                "left_outcome": entry.left_outcome,
                "right_outcome": entry.right_outcome,
                "left_score": entry.left_score,
                "right_score": entry.right_score,
                "score_delta": entry.score_delta,
                "latency_delta_ms": entry.latency_delta_ms,
                "cost_delta_usd": entry.cost_delta_usd,
                "left_output_preview": left_preview,
                "right_output_preview": right_preview,
                "left_index": left_pair[0] if left_pair is not None else -1,
                "right_index": right_pair[0] if right_pair is not None else -1,
            }
        )
    return rows


def _build_environment() -> Environment:
    return Environment(
        loader=PackageLoader("agentic_evalkit.reporters", "templates"),
        autoescape=select_autoescape(enabled_extensions=("j2", "html", "xml")),
    )


class HtmlReporter:
    """Renders one self-contained HTML file with embedded CSS, JSON, and JS."""

    def __init__(self) -> None:
        self._environment = _build_environment()

    def write(
        self,
        run: EvalRunResult,
        destination: Path,
        *,
        aggregates: dict[str, JsonValue] | None = None,
        generated_at: str | None = None,
    ) -> Path:
        resolved_generated_at = (
            generated_at if generated_at is not None else _default_generated_at()
        )
        sample_rows = [_sample_row(sample) for sample in run.samples]
        template = self._environment.get_template(_TEMPLATE_NAME)
        content = template.render(
            run=run,
            run_meta=_build_run_view_model(run, generated_at=resolved_generated_at),
            generated_at=resolved_generated_at,
            aggregates=aggregates,
            sample_rows=sample_rows,
            filter_counts=_filter_counts(sample_rows),
            run_json=_embedded_run_json(
                run, aggregates=aggregates, generated_at=resolved_generated_at
            ),
        )
        _atomic_write_text(destination, content)
        return destination


class HtmlComparisonReporter:
    """Renders a self-contained HTML diff report comparing baseline and candidate runs."""

    def __init__(self) -> None:
        self._environment = _build_environment()

    def write(
        self,
        left: EvalRunResult,
        right: EvalRunResult,
        comparison: ComparisonResult,
        destination: Path,
        *,
        diff_summary: RunDiffSummary | None = None,
        gate: dict[str, JsonValue] | None = None,
        generated_at: str | None = None,
    ) -> Path:
        resolved_generated_at = (
            generated_at if generated_at is not None else _default_generated_at()
        )
        resolved_diff = (
            diff_summary if diff_summary is not None else build_sample_diffs(left, right)
        )
        compare_payload: dict[str, object] = {
            "generated_at": resolved_generated_at,
            "left": build_envelope(left, aggregates=None, generated_at=resolved_generated_at),
            "right": build_envelope(right, aggregates=None, generated_at=resolved_generated_at),
            "comparison": comparison.model_dump(mode="json"),
            "diff_summary": resolved_diff.model_dump(mode="json"),
            "gate": gate,
        }
        template = self._environment.get_template(_COMPARE_TEMPLATE_NAME)
        content = template.render(
            left=left,
            right=right,
            comparison=comparison,
            compare_meta=_build_comparison_view_model(
                left, right, comparison, generated_at=resolved_generated_at
            ),
            diff_summary=resolved_diff,
            gate=gate,
            generated_at=resolved_generated_at,
            diff_rows=_diff_rows(left, right, resolved_diff),
            compare_json=_safe_embedded_json(compare_payload),
        )
        _atomic_write_text(destination, content)
        return destination


__all__ = ["HtmlComparisonReporter", "HtmlReporter"]
