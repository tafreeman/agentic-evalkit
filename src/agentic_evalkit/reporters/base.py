"""Shared contract for every report format.

A reporter's only job is to take a finished evaluation run (an
:class:`~agentic_evalkit.models.EvalRunResult` -- the full record of what
happened during one evaluation) and write it out as a file. A reporter never
runs the system under test, never decides whether a sample passed or failed,
and never computes summary statistics -- all of that already happened before
a reporter ever sees the data (see design doc section 11.3). Nor does a
reporter redact: secret-scrubbing happens exactly once, in
:func:`agentic_evalkit.redaction.apply_redaction`, before any reporter runs
-- so every output format (JSON, HTML, etc.) starts from the same
already-cleaned data and none of them can accidentally leak something that
should have been hidden (see design doc section 12).

The redaction names below lived in this module until 0.5.0, when they moved
to :mod:`agentic_evalkit.redaction` (ADR-0029). They are re-exported here
unchanged so existing imports keep working.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

from agentic_evalkit.redaction import (
    DEFAULT_REDACTION_POLICY,
    RedactionPolicy,
    apply_redaction,
    redact_text,
)

if TYPE_CHECKING:
    from pathlib import Path

    from pydantic import JsonValue

    from agentic_evalkit.models import EvalRunResult


@runtime_checkable
class Reporter(Protocol):
    """The shared interface every report format implements: turn a finished run into a written file.

    A reporter must not modify the ``run`` object it's given -- it only
    reads from it. Callers may also hand in ``aggregates``: pre-computed
    summary statistics (for example, a pass rate together with a margin of
    error showing how much to trust it) that were calculated separately by
    the ``agentic_evalkit.stats`` module. This package deliberately never
    imports ``agentic_evalkit.stats`` itself -- that computation is kept out
    of the reporters entirely, so a caller who wants those numbers in the
    report has to compute them first and pass them in.
    """

    def write(
        self,
        run: EvalRunResult,
        destination: Path,
        *,
        aggregates: dict[str, JsonValue] | None = None,
        generated_at: str | None = None,
    ) -> Path:
        """Render ``run`` to ``destination`` and return the written path."""
        ...


__all__ = [
    "DEFAULT_REDACTION_POLICY",
    "RedactionPolicy",
    "Reporter",
    "apply_redaction",
    "redact_text",
]
