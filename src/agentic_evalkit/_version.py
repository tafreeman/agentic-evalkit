"""The installed distribution version, importable without the package facade."""

from importlib.metadata import version

__version__ = version("agentic-evalkit")
