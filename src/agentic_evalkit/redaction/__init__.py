"""Redaction: what is scrubbed out of run data before it leaves the process.

This package is the one home of the secret-scrubbing rules every egress path
shares (ADR-0029):

* :class:`RedactionPolicy` and :data:`DEFAULT_REDACTION_POLICY` declare what a
  secret looks like (:mod:`~agentic_evalkit.redaction.policy`).
* :func:`apply_redaction` scrubs a whole finished run exactly once, before any
  reporter writes it or any exporter transmits it, and :func:`redact_text`
  scrubs one free-standing string with the same patterns
  (:mod:`~agentic_evalkit.redaction.scrub`).

It depends on nothing but the shared model kernel
(:mod:`agentic_evalkit.models`), so the runner, graders, checkpoints,
integrity audit and host-platform exporters can all reach it without
depending on the report writers. ``tests/contract/test_redaction_boundary.py``
keeps it that way. Which report formats are routed through
:func:`apply_redaction` is still recorded next to the formats themselves, in
``agentic_evalkit.reporters.REDACTION_ROUTED_FORMATS``.

The same public names stay importable from ``agentic_evalkit.reporters`` and
``agentic_evalkit.reporters.base``, where they lived until 0.5.0.
"""

from agentic_evalkit.redaction.policy import DEFAULT_REDACTION_POLICY, RedactionPolicy
from agentic_evalkit.redaction.scrub import apply_redaction, redact_text

__all__ = [
    "DEFAULT_REDACTION_POLICY",
    "RedactionPolicy",
    "apply_redaction",
    "redact_text",
]
