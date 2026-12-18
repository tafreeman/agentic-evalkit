"""The ports package: light imports and stable legacy import paths."""

from __future__ import annotations

import importlib
import subprocess
import sys

import pytest

_LEGACY_PATHS = [
    ("agentic_evalkit.targets.base", "agentic_evalkit.ports.targets"),
    ("agentic_evalkit.graders.base", "agentic_evalkit.ports.graders"),
    ("agentic_evalkit.datasets.base", "agentic_evalkit.ports.datasets"),
    ("agentic_evalkit.benchmarks.base", "agentic_evalkit.ports.benchmarks"),
    ("agentic_evalkit.benchmarks.harness", "agentic_evalkit.ports.harness"),
]


@pytest.mark.parametrize(("old", "new"), _LEGACY_PATHS)
def test_legacy_paths_expose_the_same_objects(old: str, new: str) -> None:
    old_module = importlib.import_module(old)
    new_module = importlib.import_module(new)
    assert old_module.__all__
    for name in old_module.__all__:
        assert getattr(old_module, name) is getattr(new_module, name)


@pytest.mark.parametrize("module", [new for _, new in _LEGACY_PATHS])
def test_importing_a_port_does_not_load_adapters(module: str) -> None:
    code = (
        f"import sys, {module}\n"
        "heavy = {'httpx', 'agentic_evalkit.runner', 'agentic_evalkit.targets',\n"
        "         'agentic_evalkit.graders', 'agentic_evalkit.benchmarks',\n"
        "         'agentic_evalkit.datasets'}\n"
        "print(sorted(heavy & set(sys.modules)))\n"
    )
    result = subprocess.run(  # noqa: S603 - fixed interpreter and inline code
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]"


def test_package_facade_names_still_resolve() -> None:
    import agentic_evalkit

    for name in agentic_evalkit.__all__:
        assert getattr(agentic_evalkit, name) is not None
    assert "EvalRunner" in dir(agentic_evalkit)
    with pytest.raises(AttributeError):
        _ = agentic_evalkit.not_a_name  # type: ignore[attr-defined]
