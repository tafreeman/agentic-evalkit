"""Compatibility re-export: moved to :mod:`agentic_evalkit.ports.targets`.

The old import path keeps working and exposes the same objects.
"""

from agentic_evalkit.ports.targets import (
    ExecutionTarget as ExecutionTarget,
)

__all__ = [
    "ExecutionTarget",
]
