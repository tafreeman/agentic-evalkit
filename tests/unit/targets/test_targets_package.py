"""The targets package loads each target only when it is used."""

from __future__ import annotations

import subprocess
import sys

import pytest

import agentic_evalkit.targets as targets


def test_every_exported_target_resolves() -> None:
    for name in targets.__all__:
        assert getattr(targets, name).__name__ == name
    assert set(targets.__all__) <= set(dir(targets))
    with pytest.raises(AttributeError):
        _ = targets.NotATarget


def test_the_cli_does_not_load_the_claude_agent_sdk() -> None:
    code = (
        "import sys, agentic_evalkit.cli\n"
        "print(sorted({'claude_agent_sdk', 'mcp'} & set(sys.modules)))\n"
    )
    result = subprocess.run(  # noqa: S603 - fixed interpreter and inline code
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]"
