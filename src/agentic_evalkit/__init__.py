"""agentic-evalkit: reproducible, evidence-first grading for agentic systems.

This top-level module re-exports only a small, hand-picked set of names --
the minimum you need to wrap an AI system you want to test (``CallableTarget``
/ ``ExecutionTarget``), describe what a run should do (``DatasetRef`` /
``EvalRunManifest``), and hand it off to ``EvalRunner`` to actually execute
it. Everything else this package offers -- other kinds of targets, graders,
report renderers, dataset providers, benchmark adapters, statistics helpers
-- is still just one import away, but lives in its own subpackage instead
(for example ``agentic_evalkit.graders``, ``agentic_evalkit.reporters``),
each with its own curated list of exported names. See the "Python API"
section of README.md for a short usage example.

The names resolve on first access (PEP 562), so importing any submodule, such
as ``agentic_evalkit.ports.targets``, does not also import the runner and every
target implementation.
"""

from importlib import import_module
from importlib.metadata import version
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agentic_evalkit.models import DatasetRef, EvalRunManifest
    from agentic_evalkit.runner import EvalRunner
    from agentic_evalkit.targets import CallableTarget, ExecutionTarget

__version__ = version("agentic-evalkit")

_LAZY_EXPORTS = {
    "CallableTarget": "agentic_evalkit.targets",
    "DatasetRef": "agentic_evalkit.models",
    "EvalRunManifest": "agentic_evalkit.models",
    "EvalRunner": "agentic_evalkit.runner",
    "ExecutionTarget": "agentic_evalkit.targets",
}

__all__ = [
    "CallableTarget",
    "DatasetRef",
    "EvalRunManifest",
    "EvalRunner",
    "ExecutionTarget",
    "__version__",
]


def __getattr__(name: str) -> object:
    module = _LAZY_EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_LAZY_EXPORTS})
