"""Compatibility re-export: moved to :mod:`agentic_evalkit.ports.benchmarks`.

The old import path keeps working and exposes the same objects.
"""

from agentic_evalkit.ports.benchmarks import (
    BenchmarkAdapter as BenchmarkAdapter,
)

__all__ = [
    "BenchmarkAdapter",
]
