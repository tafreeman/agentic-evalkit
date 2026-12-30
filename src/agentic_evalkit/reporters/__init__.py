"""Portable JSON, JSONL, Markdown, HTML, and JUnit XML reporters."""

from collections.abc import Mapping
from types import MappingProxyType

# The redaction names are re-exported for backward compatibility: they lived
# in this package until 0.5.0 and now live in agentic_evalkit.redaction
# (ADR-0029). They are the same objects, not copies.
from agentic_evalkit.redaction import (
    DEFAULT_REDACTION_POLICY,
    RedactionPolicy,
    apply_redaction,
    redact_text,
)
from agentic_evalkit.reporters.base import Reporter
from agentic_evalkit.reporters.html import HtmlComparisonReporter, HtmlReporter
from agentic_evalkit.reporters.json import JsonReporter
from agentic_evalkit.reporters.jsonl import JsonlReporter
from agentic_evalkit.reporters.junit import JunitReporter
from agentic_evalkit.reporters.markdown import MarkdownReporter

#: Maps each format's official name (like "json" or "html") to the reporter
#: class that implements it. Every place in the CLI that writes a report --
#: both ``cli/runs.py:write_canonical_report`` and the
#: ``cli/reports.py:report`` command -- looks up which reporter to use
#: through this one table, instead of importing or hard-coding a specific
#: reporter class. That means the list of supported formats can always be
#: read off this table (nothing is hidden elsewhere), and a reporter that
#: isn't registered here simply can't be chosen or written to disk -- there's
#: no way around it (tracked as Story 2.2 / requirement R-002).
REPORTER_FORMATS: Mapping[str, type[Reporter]] = MappingProxyType(
    {
        "json": JsonReporter,
        "jsonl": JsonlReporter,
        "markdown": MarkdownReporter,
        "html": HtmlReporter,
        "junit": JunitReporter,
    }
)

#: The set of format names whose write path calls :func:`apply_redaction`
#: (the secret-scrubbing pass, :mod:`agentic_evalkit.redaction`) before
#: writing the file to disk. It stays here, next to :data:`REPORTER_FORMATS`,
#: because registering a format is where the routing decision gets made.
#:
#: This list is written out by hand here, deliberately NOT computed from
#: :data:`REPORTER_FORMATS` above (e.g. by just taking its keys). That's on
#: purpose: an automated test compares this set against
#: ``REPORTER_FORMATS`` to make sure every registered format is accounted
#: for. If this set were instead auto-derived from ``REPORTER_FORMATS``,
#: that comparison would always trivially pass -- it could never catch
#: anything, because both sides would always be identical by definition.
#: Keeping the two lists independent means that if someone adds a new
#: report format and forgets to also wire up redaction for it, the test
#: suite (CI) catches the mismatch and fails, instead of silently shipping
#: a report format that never gets its secrets scrubbed.
REDACTION_ROUTED_FORMATS: frozenset[str] = frozenset({"json", "jsonl", "markdown", "html", "junit"})

__all__ = [
    "DEFAULT_REDACTION_POLICY",
    "REDACTION_ROUTED_FORMATS",
    "REPORTER_FORMATS",
    "HtmlComparisonReporter",
    "HtmlReporter",
    "JsonReporter",
    "JsonlReporter",
    "JunitReporter",
    "MarkdownReporter",
    "RedactionPolicy",
    "Reporter",
    "apply_redaction",
    "redact_text",
]
