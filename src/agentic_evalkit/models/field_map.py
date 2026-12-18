"""Declarative field-map configuration for projecting rows into samples."""

from typing import Annotated

from pydantic import Field

from agentic_evalkit.models.base import FrozenModel

__all__ = ["FieldMapConfig", "FieldPath", "PathPart"]

PathPart = str | Annotated[int, Field(ge=0)]
FieldPath = tuple[PathPart, ...]


class FieldMapConfig(FrozenModel):
    sample_id: FieldPath | None = None
    input: dict[str, FieldPath] = Field(min_length=1)
    reference: FieldPath
