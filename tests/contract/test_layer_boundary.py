"""Layer boundaries inside the package (ADR-0030).

The package is split into layers: the kernel, the domain logic, the
adapters, the orchestrator and the entry points. Each layer may import only
the layers below it, so a change to the CLI or the runner never reaches the
wire models or the statistics. #128 and #129 removed the last upward
imports; this test keeps them from coming back.

The layers and their allowed directions are read from
``.archify/analysis.config.json``, the same file the Archify analysis uses,
so the test and the analysis cannot disagree. Like
``test_dependency_boundary.py`` it is an AST scan: it sees an import inside
a branch no test runs, and it counts ``if TYPE_CHECKING:`` imports.
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

CONFIG = Path(".archify/analysis.config.json")
SRC = Path("src")
PACKAGE = SRC / "agentic_evalkit"


def _glob_regex(glob: str) -> re.Pattern[str]:
    out = []
    for i, part in enumerate(re.split(r"(\*\*/?|\*)", glob)):
        if i % 2 == 0:
            out.append(re.escape(part))
        else:
            out.append(".*" if part.startswith("**") else "[^/]*")
    return re.compile("".join(out) + r"\Z")


def _load_layers() -> tuple[list[tuple[str, re.Pattern[str]]], dict[str, set[str]]]:
    boundaries = json.loads(CONFIG.read_text(encoding="utf-8"))["boundaries"]
    globs = [
        (layer, _glob_regex(glob))
        for layer, patterns in boundaries["layers"].items()
        for glob in patterns
    ]
    allowed = {rule["from"]: {rule["from"], *rule["allow"]} for rule in boundaries["rules"]}
    return globs, allowed


def _layer_of(path: Path, globs: list[tuple[str, re.Pattern[str]]]) -> str | None:
    posix = path.as_posix()
    return next((layer for layer, pattern in globs if pattern.match(posix)), None)


def _module_name(path: Path) -> str:
    parts = path.relative_to(SRC).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _imports(source: str, module: str, *, is_package: bool) -> list[tuple[int, str]]:
    """Every ``(line, dotted name)`` that ``source`` imports, relative imports resolved."""
    package = module if is_package else module.rpartition(".")[0]
    found: list[tuple[int, str]] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found += [(node.lineno, alias.name) for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                anchor = package.split(".")
                anchor = anchor[: len(anchor) - (node.level - 1)]
                base = ".".join([*anchor, base] if base else anchor)
            found += [(node.lineno, f"{base}.{alias.name}") for alias in node.names]
    return found


def _file_of(name: str) -> Path | None:
    """The source file a dotted name lives in, trimming trailing attribute names."""
    parts = name.split(".")
    while parts and parts[0] == "agentic_evalkit":
        candidate = SRC.joinpath(*parts)
        for path in (candidate.with_suffix(".py"), candidate / "__init__.py"):
            if path.is_file():
                return path
        parts.pop()
    return None


def _violations(
    path: Path,
    source: str,
    globs: list[tuple[str, re.Pattern[str]]],
    allowed: dict[str, set[str]],
) -> list[str]:
    from_layer = _layer_of(path, globs)
    found = []
    for line, name in _imports(source, _module_name(path), is_package=path.name == "__init__.py"):
        target = _file_of(name)
        if from_layer is None or target is None:
            continue
        to_layer = _layer_of(target, globs)
        if to_layer is not None and to_layer not in allowed[from_layer]:
            found.append(f"{path.as_posix()}:{line} {from_layer} -> {to_layer} ({name})")
    return found


def test_every_package_file_belongs_to_a_layer() -> None:
    globs, _ = _load_layers()
    unassigned = sorted(
        path.as_posix() for path in PACKAGE.rglob("*.py") if _layer_of(path, globs) is None
    )
    assert unassigned == [], f"add these files to a layer in {CONFIG}: {unassigned}"


def test_no_module_imports_a_layer_it_is_not_allowed_to() -> None:
    globs, allowed = _load_layers()
    violations = [
        violation
        for path in sorted(PACKAGE.rglob("*.py"))
        for violation in _violations(path, path.read_text(encoding="utf-8"), globs, allowed)
    ]
    assert violations == [], "\n".join(violations)


def test_the_scan_reports_an_upward_import() -> None:
    globs, allowed = _load_layers()
    kernel_file = PACKAGE / "models" / "_synthetic.py"
    for source in (
        "from agentic_evalkit.runner import EvalRunner",
        "from ..runner import EvalRunner",
        "if TYPE_CHECKING:\n    from agentic_evalkit.cli import app",
    ):
        assert _violations(kernel_file, source, globs, allowed), source
    assert _violations(kernel_file, "from agentic_evalkit.errors import X", globs, allowed) == []
