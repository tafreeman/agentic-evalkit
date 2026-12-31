"""Declarative field-map configuration for projecting rows into samples."""

from typing import Annotated

from pydantic import Field, JsonValue

from agentic_evalkit.errors import DatasetSchemaMismatch
from agentic_evalkit.models.base import FrozenModel

__all__ = ["FieldMapConfig", "FieldPath", "PathPart", "select_path"]

PathPart = str | Annotated[int, Field(ge=0)]
FieldPath = tuple[PathPart, ...]


def select_path(value: JsonValue, path: FieldPath) -> JsonValue:
    """Follow literal object keys and nonnegative list indexes only."""
    for part in path:
        if isinstance(value, dict):
            if isinstance(part, str) and part in value:
                value = value[part]
                continue
        elif (
            isinstance(value, list)
            and isinstance(part, int)
            and not isinstance(part, bool)
            and 0 <= part < len(value)
        ):
            value = value[part]
            continue
        raise DatasetSchemaMismatch(message=f"missing field-map path {path!r}")
    return value


class FieldMapConfig(FrozenModel):
    sample_id: FieldPath | None = None
    input: dict[str, FieldPath] = Field(min_length=1)
    reference: FieldPath
