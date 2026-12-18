"""Compatibility re-export: moved to :mod:`agentic_evalkit.ports.datasets`.

The old import path keeps working and exposes the same objects.
"""

from agentic_evalkit.ports.datasets import (
    DatasetProvider as DatasetProvider,
)
from agentic_evalkit.ports.datasets import (
    ProviderHealth as ProviderHealth,
)

__all__ = [
    "DatasetProvider",
    "ProviderHealth",
]
