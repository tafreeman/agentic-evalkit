"""Declarative assertion configuration models for deterministic manifest grading."""

from __future__ import annotations

import math
import re
from typing import Annotated, Literal

import regex
from pydantic import AliasChoices, Field, JsonValue, field_validator

from agentic_evalkit.models.base import FrozenModel
from agentic_evalkit.models.field_map import FieldPath

__all__ = [
    "DEFAULT_MAX_REGEX_PATTERN_LENGTH",
    "AssertionConfig",
    "AssertionsGraderConfig",
    "ContainsAllAssertion",
    "ContainsAnyAssertion",
    "ContainsAssertion",
    "ExactAssertion",
    "IContainsAssertion",
    "IExactAssertion",
    "IsJsonAssertion",
    "JsonSchemaAssertion",
    "RegexAssertion",
    "RegexFlagName",
    "StartsWithAssertion",
    "regex_flags_to_int",
]

#: Maximum accepted regex pattern length (in characters) to bound compile/match cost.
DEFAULT_MAX_REGEX_PATTERN_LENGTH: int = 1_024

#: "" is in every string, so a check for it could never fail.
_NonEmptyText = Annotated[str, Field(min_length=1)]

RegexFlagName = Literal["ignorecase", "multiline", "dotall"]

_REGEX_FLAG_MAP: dict[RegexFlagName, int] = {
    "ignorecase": int(re.IGNORECASE),
    "multiline": int(re.MULTILINE),
    "dotall": int(re.DOTALL),
}


def regex_flags_to_int(flags: tuple[RegexFlagName, ...]) -> int:
    """Convert declarative regex flag names into a combined ``re`` bitmask."""
    mask = 0
    for flag in flags:
        mask |= _REGEX_FLAG_MAP[flag]
    return mask


class _BaseAssertion(FrozenModel):
    """Common fields shared by all declarative deterministic assertions."""

    name: str | None = Field(default=None, min_length=1)
    weight: float = Field(default=1.0, ge=0.0)
    hard_gate: bool = False
    output_path: FieldPath | None = None

    @field_validator("weight")
    @classmethod
    def _validate_finite_weight(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError(f"weight must be finite, got {value!r}")
        return value


class ExactAssertion(_BaseAssertion):
    """Normalized exact match against ``value`` or the sample reference."""

    type: Literal["exact"] = "exact"
    value: str | None = None
    case_fold: bool = False


class IExactAssertion(_BaseAssertion):
    """Case-insensitive normalized exact match against ``value`` or the sample reference."""

    type: Literal["iexact"] = "iexact"
    value: str | None = None


class ContainsAssertion(_BaseAssertion):
    """Substring check against ``value`` or the sample reference."""

    type: Literal["contains"] = "contains"
    value: str | None = Field(default=None, min_length=1)
    case_sensitive: bool = True


class IContainsAssertion(_BaseAssertion):
    """Case-insensitive substring check against ``value`` or the sample reference."""

    type: Literal["icontains"] = "icontains"
    value: str | None = Field(default=None, min_length=1)


class ContainsAllAssertion(_BaseAssertion):
    """Checks that every configured substring appears in the extracted output."""

    type: Literal["contains_all"] = "contains_all"
    values: tuple[_NonEmptyText, ...] = Field(min_length=1)
    case_sensitive: bool = True


class ContainsAnyAssertion(_BaseAssertion):
    """Checks that at least one configured substring appears in the extracted output."""

    type: Literal["contains_any"] = "contains_any"
    values: tuple[_NonEmptyText, ...] = Field(min_length=1)
    case_sensitive: bool = True


class StartsWithAssertion(_BaseAssertion):
    """Prefix check against ``value`` or the sample reference."""

    type: Literal["starts_with"] = "starts_with"
    value: str | None = Field(default=None, min_length=1)
    case_sensitive: bool = True


class RegexAssertion(_BaseAssertion):
    """Regular expression search against ``pattern`` or the sample reference."""

    type: Literal["regex"] = "regex"
    pattern: str | None = None
    flags: tuple[RegexFlagName, ...] = ()

    @field_validator("pattern")
    @classmethod
    def _validate_regex_pattern(cls, value: str | None) -> str | None:
        if value is not None:
            if len(value) > DEFAULT_MAX_REGEX_PATTERN_LENGTH:
                raise ValueError(
                    f"regex pattern length {len(value)} exceeds maximum "
                    f"{DEFAULT_MAX_REGEX_PATTERN_LENGTH}"
                )
            try:
                regex.compile(value)
            except regex.error as error:
                raise ValueError(f"invalid regex pattern: {error}") from error
        return value


class IsJsonAssertion(_BaseAssertion):
    """Checks that the extracted output is valid JSON."""

    type: Literal["is_json"] = "is_json"


class JsonSchemaAssertion(_BaseAssertion):
    """Validates the extracted JSON output against a Draft 2020-12 JSON Schema."""

    type: Literal["json_schema"] = "json_schema"
    json_schema: dict[str, JsonValue] = Field(
        validation_alias=AliasChoices("json_schema", "schema")
    )

    @field_validator("json_schema")
    @classmethod
    def _validate_json_schema(cls, value: dict[str, JsonValue]) -> dict[str, JsonValue]:
        try:
            from jsonschema import Draft202012Validator
            from jsonschema.exceptions import SchemaError
        except ImportError:
            return value
        try:
            Draft202012Validator.check_schema(value)
        except SchemaError as error:
            raise ValueError(f"invalid JSON schema: {error.message}") from error
        return value


AssertionConfig = Annotated[
    ExactAssertion
    | IExactAssertion
    | ContainsAssertion
    | IContainsAssertion
    | ContainsAllAssertion
    | ContainsAnyAssertion
    | StartsWithAssertion
    | RegexAssertion
    | IsJsonAssertion
    | JsonSchemaAssertion,
    Field(discriminator="type"),
]


class AssertionsGraderConfig(FrozenModel):
    """Declarative configuration block for ``grader: assertions@1`` manifests."""

    output_path: FieldPath = ("answer",)
    assertions: tuple[AssertionConfig, ...] = Field(min_length=1)
