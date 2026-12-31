"""Canonical JSON reporter (design doc section 11.3, plan Task 13).

This module produces the "canonical" report: the one official JSON
structure (we call it the "envelope") that holds everything about a run --
provenance, manifest, summary, samples, and so on. Every other report format
(JSONL, Markdown, HTML) pulls its content from these same fields rather than
deciding independently what to include, so this module is the single place
that defines what a report contains.

The JSON text itself is produced the same way every time: keys are always
sorted alphabetically, indentation is fixed, and the file is written
atomically (to a temporary file, then renamed into place, so a crash
mid-write can never leave a half-written file behind). Because of this,
running the reporter twice on the same frozen run data with the same
``generated_at`` timestamp produces two files that are byte-for-byte
identical, not just equivalent in meaning.
"""

from __future__ import annotations

import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from pydantic import JsonValue

    from agentic_evalkit.models import EvalRunResult


def _provenance(run: EvalRunResult) -> dict[str, JsonValue]:
    manifest = run.manifest
    resolved = run.resolved_dataset
    provenance: dict[str, JsonValue] = {
        "dataset_id": resolved.dataset_id,
        "dataset_revision": resolved.revision,
        "config": resolved.config,
        "split": resolved.split,
        "adapter": manifest.adapter,
        "grader": manifest.grader,
        "target_name": manifest.target_name,
        "environment_fingerprint": manifest.environment_fingerprint,
        "code_fingerprint": manifest.code_fingerprint,
    }
    if run.parent_run_id is not None:
        provenance["parent_run_id"] = run.parent_run_id
    return provenance


def _default_generated_at() -> str:
    return datetime.now(UTC).isoformat()


def build_envelope(
    run: EvalRunResult,
    *,
    aggregates: dict[str, JsonValue] | None = None,
    generated_at: str | None = None,
) -> dict[str, JsonValue]:
    """Build the canonical JSON envelope (the full run-report dict) for ``run``.

    Used by :class:`JsonReporter` itself, and also imported by the other
    reporters (JSONL, HTML) so they can reuse the exact same structure --
    including the "provenance" fields that record exactly what produced
    this run (which dataset and revision, which grader, which code version,
    and so on) -- instead of each format re-deciding which fields to
    include.
    """
    # Pydantic's `model_dump(mode="json")` really does return plain,
    # JSON-safe data (dicts, lists, strings, numbers) at runtime -- but its
    # type stubs only promise the loose type `Any`, which tells a type
    # checker nothing useful. `cast()` below doesn't change the data at
    # all; it just tells the type checker to trust that this `Any` is
    # actually a `JsonValue` (the precise type used everywhere else in this
    # envelope), so the rest of the file can be checked accurately.
    manifest_payload = cast("JsonValue", run.manifest.model_dump(mode="json"))
    resolved_dataset_payload = cast("JsonValue", run.resolved_dataset.model_dump(mode="json"))
    summary_payload = cast("JsonValue", run.summary.model_dump(mode="json"))
    samples_payload = cast("JsonValue", [sample.model_dump(mode="json") for sample in run.samples])
    envelope: dict[str, JsonValue] = {
        "schema_version": run.schema_version,
        "run_id": run.run_id,
        "provenance": _provenance(run),
        "manifest": manifest_payload,
        "resolved_dataset": resolved_dataset_payload,
        "summary": summary_payload,
        "samples": samples_payload,
        "started_at": run.started_at.isoformat(),
        "finished_at": run.finished_at.isoformat() if run.finished_at is not None else None,
        "generated_at": generated_at if generated_at is not None else _default_generated_at(),
    }
    if run.parent_run_id is not None:
        envelope["parent_run_id"] = run.parent_run_id
    if run.halt_reason is not None:
        envelope["halt_reason"] = cast("JsonValue", run.halt_reason.model_dump(mode="json"))
    if aggregates is not None:
        envelope["aggregates"] = aggregates
    return envelope


def _atomic_write_text(destination: Path, content: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=destination.parent, prefix=f".{destination.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, destination)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


class JsonReporter:
    """Writes the complete versioned run as one canonical JSON file."""

    def write(
        self,
        run: EvalRunResult,
        destination: Path,
        *,
        aggregates: dict[str, JsonValue] | None = None,
        generated_at: str | None = None,
    ) -> Path:
        envelope = build_envelope(run, aggregates=aggregates, generated_at=generated_at)
        content = _dump_sorted_indented(envelope)
        _atomic_write_text(destination, content)
        return destination


def _dump_sorted_indented(payload: dict[str, JsonValue]) -> str:
    return json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False) + "\n"


__all__ = ["JsonReporter", "build_envelope"]
