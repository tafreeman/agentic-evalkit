"""Redaction package boundary (ADR-0029).

Redaction decides what leaves the process: a report, a checkpoint, a judge
prompt, an export to a tracking server. Until 0.5.0 it lived inside the
report writers (``reporters/base.py``), so the runner, the graders, the
integrity audit and the host-platform exporters all depended on the
reporters package just to scrub a string, and two of them reached into it
for a private helper. Two checks keep the split from eroding:

* The redaction package imports only the standard library, pydantic, the
  shared model kernel and itself, so anything may depend on it without
  dragging in the report writers, the runner or the CLI.
* Outside the reporters package itself, only the CLI imports
  ``agentic_evalkit.reporters``. The CLI is what writes report files, so it
  is the one legitimate consumer; everything else reaches redaction through
  ``agentic_evalkit.redaction``.

Both are static AST scans, like ``test_dependency_boundary.py``, so they see
an import inside a branch that no test happens to execute.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import agentic_evalkit.redaction as redaction
import agentic_evalkit.reporters as reporters
import agentic_evalkit.reporters.base as reporters_base

SRC = Path("src")
PACKAGE = SRC / "agentic_evalkit"
REDACTION = PACKAGE / "redaction"

#: What the redaction package may import besides the standard library.
REDACTION_ALLOWED_IMPORTS = ("pydantic", "agentic_evalkit.models", "agentic_evalkit.redaction")

#: The reporters package, and the only other subpackage allowed to import it.
REPORTERS_MODULE = "agentic_evalkit.reporters"
REPORTER_CONSUMERS = (PACKAGE / "reporters", PACKAGE / "cli")


def _module_name(path: Path) -> str:
    """Dotted module name of a file under ``src/``."""
    parts = path.relative_to(SRC).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _import_targets(source: str, module: str, *, is_package: bool) -> set[str]:
    """Every dotted name ``source`` imports, with relative imports resolved.

    ``from a.b import c`` yields ``a.b.c``, so ``from agentic_evalkit import
    reporters`` is seen as importing ``agentic_evalkit.reporters``.
    """
    package = module if is_package else module.rpartition(".")[0]
    targets: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            targets.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                anchor = package.split(".")
                anchor = anchor[: len(anchor) - (node.level - 1)]
                base = ".".join([*anchor, base] if base else anchor)
            targets.update(f"{base}.{alias.name}" for alias in node.names)
    return targets


def _file_targets(path: Path) -> set[str]:
    return _import_targets(
        path.read_text(encoding="utf-8"),
        _module_name(path),
        is_package=path.name == "__init__.py",
    )


def _is_within(name: str, prefix: str) -> bool:
    return name == prefix or name.startswith(f"{prefix}.")


def test_redaction_imports_only_the_standard_library_pydantic_and_models() -> None:
    stdlib = set(sys.stdlib_module_names)
    offenders = sorted(
        f"{path.name} imports {target}"
        for path in REDACTION.glob("*.py")
        for target in _file_targets(path)
        if target.split(".")[0] not in stdlib
        and not any(_is_within(target, allowed) for allowed in REDACTION_ALLOWED_IMPORTS)
    )
    assert offenders == [], (
        "agentic_evalkit.redaction must stay a leaf that anything can depend on "
        f"(ADR-0029): {offenders}"
    )


def test_only_the_cli_imports_the_reporters_package() -> None:
    offenders = sorted(
        f"{path.relative_to(PACKAGE).as_posix()} imports {target}"
        for path in PACKAGE.rglob("*.py")
        if not any(path.is_relative_to(allowed) for allowed in REPORTER_CONSUMERS)
        for target in _file_targets(path)
        if _is_within(target, REPORTERS_MODULE)
    )
    assert offenders == [], (
        "import redaction from agentic_evalkit.redaction, not from the report writers "
        f"(ADR-0029): {offenders}"
    )


def test_the_scan_sees_each_import_form() -> None:
    # Guard against the scan going blind: every spelling of an import of the
    # reporters package must resolve to a name inside it.
    module = "agentic_evalkit.graders.judge"
    for source in (
        "import agentic_evalkit.reporters",
        "import agentic_evalkit.reporters.base as base",
        "from agentic_evalkit.reporters import apply_redaction",
        "from agentic_evalkit.reporters.base import RedactionPolicy",
        "from agentic_evalkit import reporters",
        "from ..reporters import apply_redaction",
        "from ..reporters.base import RedactionPolicy",
        "from .. import reporters",
    ):
        targets = _import_targets(source, module, is_package=False)
        assert any(_is_within(target, REPORTERS_MODULE) for target in targets), source
    for clean in (
        "from agentic_evalkit.redaction import apply_redaction",
        "from ..redaction import redact_text",
        "import agentic_evalkit.reporters_extra",
    ):
        targets = _import_targets(clean, module, is_package=False)
        assert not any(_is_within(target, REPORTERS_MODULE) for target in targets), clean


def test_the_old_import_paths_still_resolve_to_the_same_objects() -> None:
    # Published releases exported these from the reporters package; moving
    # them must not break `from agentic_evalkit.reporters(.base) import ...`.
    for name in redaction.__all__:
        assert getattr(reporters, name) is getattr(redaction, name), name
        assert getattr(reporters_base, name) is getattr(redaction, name), name
