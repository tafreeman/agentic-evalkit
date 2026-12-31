"""Callable, subprocess, HTTP, MCP, and Claude Agent SDK execution targets.

Each target loads on first use. ``ClaudeAgentTarget`` probes the optional
``claude-agent-sdk`` at import, which also loads ``mcp``. Importing it here
put that cost on every ``agentic-evalkit`` command, ``--help`` included,
whenever the ``claude`` extra is installed.
"""

from importlib import import_module
from typing import TYPE_CHECKING

from agentic_evalkit.ports.targets import ExecutionTarget

if TYPE_CHECKING:
    from agentic_evalkit.targets.anthropic import AnthropicTarget
    from agentic_evalkit.targets.callable import CallableTarget
    from agentic_evalkit.targets.claude_agent import ClaudeAgentTarget
    from agentic_evalkit.targets.http import HttpTarget
    from agentic_evalkit.targets.mcp import McpTarget
    from agentic_evalkit.targets.openai import OpenAiTarget
    from agentic_evalkit.targets.subprocess import SubprocessTarget

__all__ = [
    "AnthropicTarget",
    "CallableTarget",
    "ClaudeAgentTarget",
    "ExecutionTarget",
    "HttpTarget",
    "McpTarget",
    "OpenAiTarget",
    "SubprocessTarget",
]

_LAZY_EXPORTS = {
    "AnthropicTarget": "agentic_evalkit.targets.anthropic",
    "CallableTarget": "agentic_evalkit.targets.callable",
    "ClaudeAgentTarget": "agentic_evalkit.targets.claude_agent",
    "HttpTarget": "agentic_evalkit.targets.http",
    "McpTarget": "agentic_evalkit.targets.mcp",
    "OpenAiTarget": "agentic_evalkit.targets.openai",
    "SubprocessTarget": "agentic_evalkit.targets.subprocess",
}


def __getattr__(name: str) -> object:
    module = _LAZY_EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_LAZY_EXPORTS})
