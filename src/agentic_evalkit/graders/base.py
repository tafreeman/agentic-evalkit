"""Compatibility re-export: moved to :mod:`agentic_evalkit.ports.graders`.

The old import path keeps working and exposes the same objects.
"""

from agentic_evalkit.ports.graders import (
    Grader as Grader,
)

__all__ = [
    "Grader",
]
