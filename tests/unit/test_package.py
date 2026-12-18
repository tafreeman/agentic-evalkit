from importlib.metadata import version

from typer.testing import CliRunner

import agentic_evalkit
from agentic_evalkit.cli import app


def test_package_version_matches_distribution() -> None:
    assert agentic_evalkit.__version__ == version("agentic-evalkit")


def test_cli_version_flag_prints_installed_version() -> None:
    result = CliRunner().invoke(app, ["--version"])
    assert result.exit_code == 0
    assert result.stdout.strip() == version("agentic-evalkit")


def test_version_and_field_map_moves_keep_the_old_import_paths() -> None:
    from agentic_evalkit import _version
    from agentic_evalkit.benchmarks import field_map as old
    from agentic_evalkit.models import field_map as new

    assert agentic_evalkit.__version__ is _version.__version__
    for name in ("FieldMapConfig", "FieldPath", "PathPart"):
        assert getattr(old, name) is getattr(new, name)


def test_field_map_config_is_defined_in_models() -> None:
    from agentic_evalkit import manifest

    assert manifest.FieldMapConfig.__module__ == "agentic_evalkit.models.field_map"
