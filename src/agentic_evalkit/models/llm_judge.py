"""Declarative configuration model for ``grader: llm-judge@1`` manifests."""

from __future__ import annotations

import math
import re
from urllib.parse import urlsplit

from pydantic import Field, field_validator, model_validator

from agentic_evalkit.models.base import FrozenModel
from agentic_evalkit.models.rubric import Rubric

__all__ = [
    "LlmJudgeGraderConfig",
]

# Environment variable identifier pattern. Rejects literal secrets (e.g.
# "sk-...", "Bearer ..."), shell expansion syntax ("${OPENAI_API_KEY}"),
# whitespace, and empty strings so manifests only ever name a runtime hook.
_CREDENTIAL_HOOK_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class LlmJudgeGraderConfig(FrozenModel):
    """Declarative configuration block for ``grader: llm-judge@1`` manifests.

    Never stores literal API keys or performs ``${VAR}`` expansion:
    ``credential_hook`` must name an environment variable looked up at runtime.
    """

    base_url: str = Field(min_length=1)
    model: str = Field(min_length=1)
    credential_hook: str | None = None
    rubric: Rubric
    pass_score_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    gate: bool = True
    timeout_seconds: float = Field(default=30.0, gt=0.0)
    calibration_path: str | None = Field(default=None, min_length=1)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1)
    seed: int | None = None

    @field_validator("base_url")
    @classmethod
    def _validate_base_url(cls, value: str) -> str:
        if any(ch.isspace() for ch in value):
            raise ValueError("base_url must not contain whitespace")
        parsed = urlsplit(value)
        if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
            raise ValueError(f"base_url must be a valid http(s) URL with a host, got {value!r}")
        return value

    @field_validator("credential_hook")
    @classmethod
    def _validate_credential_hook(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not _CREDENTIAL_HOOK_PATTERN.fullmatch(value):
            raise ValueError(
                "credential_hook must be a valid environment variable name "
                "(matching ^[A-Za-z_][A-Za-z0-9_]*$), never a literal secret or ${VAR} reference"
            )
        return value

    @field_validator("pass_score_threshold", "timeout_seconds", "temperature")
    @classmethod
    def _validate_finite_floats(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError(f"value must be finite, got {value!r}")
        return value

    @model_validator(mode="after")
    def _validate_rubric_non_empty(self) -> LlmJudgeGraderConfig:
        if not self.rubric.criteria:
            raise ValueError("rubric must define at least one criterion")
        return self
