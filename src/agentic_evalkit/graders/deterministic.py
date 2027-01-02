"""Built-in deterministic graders and compiler for declarative assertion suites."""

from __future__ import annotations

import asyncio
import json
import math
import re
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal

import regex

from agentic_evalkit.errors import DatasetSchemaMismatch
from agentic_evalkit.graders.composite import CompositeGrader, WeightedGrader
from agentic_evalkit.graders.exact import _canonicalize
from agentic_evalkit.models import (
    EvalSample,
    ExecutionStatus,
    GradeResult,
    GradeStatus,
    NormalizedExecutionResult,
)
from agentic_evalkit.models.assertions import (
    DEFAULT_MAX_REGEX_PATTERN_LENGTH,
    AssertionConfig,
    AssertionsGraderConfig,
    ContainsAllAssertion,
    ContainsAnyAssertion,
    ContainsAssertion,
    ExactAssertion,
    IContainsAssertion,
    IExactAssertion,
    IsJsonAssertion,
    JsonSchemaAssertion,
    RegexAssertion,
    StartsWithAssertion,
    regex_flags_to_int,
)
from agentic_evalkit.models.field_map import FieldPath, select_path

if TYPE_CHECKING:
    from pydantic import JsonValue

    from agentic_evalkit.ports.graders import Grader

__all__ = [
    "DEFAULT_MAX_REGEX_INPUT_LENGTH",
    "DEFAULT_MAX_REGEX_PATTERN_LENGTH",
    "DEFAULT_REGEX_TIMEOUT_SECONDS",
    "ContainsGrader",
    "ContainsSetGrader",
    "IsJsonGrader",
    "JsonSchemaGrader",
    "NormalizedExactAssertionGrader",
    "RegexGrader",
    "StartsWithGrader",
    "compile_assertions_grader",
]

_DEFAULT_OUTPUT_PATH: FieldPath = ("answer",)
DEFAULT_MAX_REGEX_INPUT_LENGTH: int = 65_536
DEFAULT_REGEX_TIMEOUT_SECONDS: float = 0.5


def _unavailable_result(
    *,
    sample: EvalSample,
    grader: str,
    grader_type: str,
    reason: str,
    now: datetime,
    extra: dict[str, Any] | None = None,
) -> GradeResult:
    evidence: dict[str, Any] = {"reason": reason}
    if extra:
        evidence.update(extra)
    return GradeResult(
        sample_id=sample.sample_id,
        grader=grader,
        grader_type=grader_type,
        status=GradeStatus.UNAVAILABLE,
        score=None,
        hard_gate=False,
        evidence=evidence,
        created_at=now,
    )


def _abstain_result(
    *,
    sample: EvalSample,
    grader: str,
    grader_type: str,
    reason: str,
    now: datetime,
) -> GradeResult:
    return GradeResult(
        sample_id=sample.sample_id,
        grader=grader,
        grader_type=grader_type,
        status=GradeStatus.ABSTAIN,
        score=None,
        hard_gate=False,
        evidence={"reason": reason},
        created_at=now,
    )


def _pass_fail_result(
    *,
    sample: EvalSample,
    grader: str,
    grader_type: str,
    passed: bool,
    evidence: dict[str, Any],
    now: datetime,
) -> GradeResult:
    return GradeResult(
        sample_id=sample.sample_id,
        grader=grader,
        grader_type=grader_type,
        status=GradeStatus.PASS if passed else GradeStatus.FAIL,
        score=1.0 if passed else 0.0,
        hard_gate=False,
        evidence=evidence,
        created_at=now,
    )


def _extract_value(
    execution: NormalizedExecutionResult,
    output_path: FieldPath,
) -> tuple[bool, JsonValue]:
    if execution.output is None:
        return False, None
    try:
        return True, select_path(execution.output, output_path)
    except DatasetSchemaMismatch:
        return False, None


def _coerce_text(value: JsonValue) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True)
    return str(value)


def _extract_text_or_unavailable(
    *,
    sample: EvalSample,
    execution: NormalizedExecutionResult,
    grader: str,
    grader_type: str,
    output_path: FieldPath,
    now: datetime,
) -> str | GradeResult:
    extra: dict[str, Any] | None = None
    if execution.status is not ExecutionStatus.COMPLETED or execution.output is None:
        reason = "execution did not complete"
    else:
        found, raw_value = _extract_value(execution, output_path)
        if not found:
            reason = f"output path {list(output_path)!r} not found"
            extra = {"output_path": list(output_path)}
        else:
            text = _coerce_text(raw_value)
            if text is not None:
                return text
            reason = f"output path {list(output_path)!r} resolved to null"
            extra = {"output_path": list(output_path)}
    return _unavailable_result(
        sample=sample,
        grader=grader,
        grader_type=grader_type,
        reason=reason,
        now=now,
        extra=extra,
    )


def _resolve_target_pair(
    *,
    sample: EvalSample,
    execution: NormalizedExecutionResult,
    grader: str,
    grader_type: str,
    output_path: FieldPath,
    configured_target: str | None,
    case_sensitive: bool,
    now: datetime,
) -> tuple[str, str, str, str] | GradeResult:
    text = _extract_text_or_unavailable(
        sample=sample,
        execution=execution,
        grader=grader,
        grader_type=grader_type,
        output_path=output_path,
        now=now,
    )
    if isinstance(text, GradeResult):
        return text
    target = configured_target if configured_target is not None else sample.reference
    if not target:  # "" is in every string, so it would always pass
        return _abstain_result(
            sample=sample,
            grader=grader,
            grader_type=grader_type,
            reason="sample has no reference answer",
            now=now,
        )
    haystack = text if case_sensitive else text.casefold()
    needle = target if case_sensitive else target.casefold()
    return text, target, haystack, needle


def _extract_json_or_result(
    *,
    sample: EvalSample,
    execution: NormalizedExecutionResult,
    grader: str,
    grader_type: str,
    output_path: FieldPath,
    now: datetime,
    unavailable_reason: str | None = None,
) -> tuple[Any, GradeResult | None]:
    reason: str | None = None
    extra: dict[str, Any] | None = None
    raw_value: JsonValue = None
    if execution.status is not ExecutionStatus.COMPLETED or execution.output is None:
        reason = "execution did not complete"
    elif unavailable_reason is not None:
        reason = unavailable_reason
    else:
        found, raw_value = _extract_value(execution, output_path)
        if not found:
            reason = f"output path {list(output_path)!r} not found"
            extra = {"output_path": list(output_path)}
    if reason is not None:
        return None, _unavailable_result(
            sample=sample,
            grader=grader,
            grader_type=grader_type,
            reason=reason,
            now=now,
            extra=extra,
        )
    if isinstance(raw_value, str):
        try:
            return json.loads(raw_value), None
        except json.JSONDecodeError as error:
            return None, _pass_fail_result(
                sample=sample,
                grader=grader,
                grader_type=grader_type,
                passed=False,
                evidence={"reason": "invalid JSON", "error": str(error)},
                now=now,
            )
    return raw_value, None


class NormalizedExactAssertionGrader:
    """Path-aware normalized exact-match grader supporting static values or sample references."""

    def __init__(
        self,
        *,
        name: str,
        expected: str | None = None,
        case_fold: bool = False,
        output_path: FieldPath = _DEFAULT_OUTPUT_PATH,
    ) -> None:
        self._name = name
        self._expected = expected
        self._case_fold = case_fold
        self._output_path = output_path

    async def grade(self, sample: EvalSample, execution: NormalizedExecutionResult) -> GradeResult:
        now = datetime.now(UTC)
        text = _extract_text_or_unavailable(
            sample=sample,
            execution=execution,
            grader=self._name,
            grader_type="exact_match",
            output_path=self._output_path,
            now=now,
        )
        if isinstance(text, GradeResult):
            return text

        target = self._expected if self._expected is not None else sample.reference
        if target is None:
            return _abstain_result(
                sample=sample,
                grader=self._name,
                grader_type="exact_match",
                reason="sample has no reference answer",
                now=now,
            )

        canonical_extracted = _canonicalize(text, case_fold=self._case_fold)
        canonical_expected = _canonicalize(target, case_fold=self._case_fold)
        is_match = canonical_extracted == canonical_expected
        return _pass_fail_result(
            sample=sample,
            grader=self._name,
            grader_type="exact_match",
            passed=is_match,
            evidence={
                "extracted": text,
                "expected": target,
                "canonical_extracted": canonical_extracted,
                "canonical_expected": canonical_expected,
                "case_fold": self._case_fold,
            },
            now=now,
        )


class ContainsGrader:
    """Checks whether the extracted output contains a substring (or ``sample.reference``)."""

    def __init__(
        self,
        *,
        name: str,
        expected: str | None = None,
        case_sensitive: bool = True,
        output_path: FieldPath = _DEFAULT_OUTPUT_PATH,
    ) -> None:
        self._name = name
        self._expected = expected
        self._case_sensitive = case_sensitive
        self._output_path = output_path

    async def grade(self, sample: EvalSample, execution: NormalizedExecutionResult) -> GradeResult:
        now = datetime.now(UTC)
        resolved = _resolve_target_pair(
            sample=sample,
            execution=execution,
            grader=self._name,
            grader_type="contains",
            output_path=self._output_path,
            configured_target=self._expected,
            case_sensitive=self._case_sensitive,
            now=now,
        )
        if isinstance(resolved, GradeResult):
            return resolved
        text, target, haystack, needle = resolved
        matched = needle in haystack
        return _pass_fail_result(
            sample=sample,
            grader=self._name,
            grader_type="contains",
            passed=matched,
            evidence={
                "extracted": text,
                "expected": target,
                "case_sensitive": self._case_sensitive,
                "matched": matched,
            },
            now=now,
        )


class ContainsSetGrader:
    """Checks whether the extracted output contains all or any of a set of substrings."""

    def __init__(
        self,
        *,
        name: str,
        values: tuple[str, ...],
        mode: Literal["all", "any"],
        case_sensitive: bool = True,
        output_path: FieldPath = _DEFAULT_OUTPUT_PATH,
    ) -> None:
        if not values:
            raise ValueError("values must be non-empty")
        self._name = name
        self._values = values
        self._mode = mode
        self._grader_type = "contains_all" if mode == "all" else "contains_any"
        self._case_sensitive = case_sensitive
        self._output_path = output_path

    async def grade(self, sample: EvalSample, execution: NormalizedExecutionResult) -> GradeResult:
        now = datetime.now(UTC)
        text = _extract_text_or_unavailable(
            sample=sample,
            execution=execution,
            grader=self._name,
            grader_type=self._grader_type,
            output_path=self._output_path,
            now=now,
        )
        if isinstance(text, GradeResult):
            return text

        haystack = text if self._case_sensitive else text.casefold()
        matched_values: list[JsonValue] = []
        missing_values: list[JsonValue] = []
        for candidate in self._values:
            needle = candidate if self._case_sensitive else candidate.casefold()
            if needle in haystack:
                matched_values.append(candidate)
            else:
                missing_values.append(candidate)

        passed = not missing_values if self._mode == "all" else bool(matched_values)
        return _pass_fail_result(
            sample=sample,
            grader=self._name,
            grader_type=self._grader_type,
            passed=passed,
            evidence={
                "extracted": text,
                "mode": self._mode,
                "case_sensitive": self._case_sensitive,
                "matched_values": matched_values,
                "missing_values": missing_values,
            },
            now=now,
        )


class StartsWithGrader:
    """Checks whether the extracted output begins with a prefix (or ``sample.reference``)."""

    def __init__(
        self,
        *,
        name: str,
        prefix: str | None = None,
        case_sensitive: bool = True,
        output_path: FieldPath = _DEFAULT_OUTPUT_PATH,
    ) -> None:
        self._name = name
        self._prefix = prefix
        self._case_sensitive = case_sensitive
        self._output_path = output_path

    async def grade(self, sample: EvalSample, execution: NormalizedExecutionResult) -> GradeResult:
        now = datetime.now(UTC)
        resolved = _resolve_target_pair(
            sample=sample,
            execution=execution,
            grader=self._name,
            grader_type="starts_with",
            output_path=self._output_path,
            configured_target=self._prefix,
            case_sensitive=self._case_sensitive,
            now=now,
        )
        if isinstance(resolved, GradeResult):
            return resolved
        text, target, haystack, needle = resolved
        matched = haystack.startswith(needle)
        return _pass_fail_result(
            sample=sample,
            grader=self._name,
            grader_type="starts_with",
            passed=matched,
            evidence={
                "extracted": text,
                "expected_prefix": target,
                "case_sensitive": self._case_sensitive,
                "matched": matched,
            },
            now=now,
        )


def _error_result(
    *,
    sample: EvalSample,
    grader: str,
    grader_type: str,
    reason: str,
    now: datetime,
    extra: dict[str, Any] | None = None,
) -> GradeResult:
    evidence: dict[str, Any] = {"reason": reason}
    if extra:
        evidence.update(extra)
    return GradeResult(
        sample_id=sample.sample_id,
        grader=grader,
        grader_type=grader_type,
        status=GradeStatus.ERROR,
        score=None,
        hard_gate=False,
        evidence=evidence,
        created_at=now,
    )


def _translate_re_flags(flags: int) -> int:
    """Translate stdlib ``re`` flag bitmasks into ``regex`` flag bitmasks."""
    translated = flags
    if translated & int(re.ASCII):
        translated = (translated & ~int(re.ASCII)) | int(regex.ASCII)
    return translated


def _search_regex_with_timeout(
    compiled: regex.Pattern[str],
    text: str,
    timeout_seconds: float,
) -> regex.Match[str] | None:
    return compiled.search(text, timeout=timeout_seconds)


class RegexGrader:
    """Checks whether the extracted output matches a regex pattern (or ``sample.reference``).

    Pattern length, input text length, and matching execution time are bounded so
    catastrophic backtracking fails closed to :data:`GradeStatus.ERROR` without
    blocking the asyncio event loop.
    """

    def __init__(
        self,
        *,
        name: str,
        pattern: str | None = None,
        flags: int = 0,
        output_path: FieldPath = _DEFAULT_OUTPUT_PATH,
        max_pattern_length: int = DEFAULT_MAX_REGEX_PATTERN_LENGTH,
        max_input_length: int = DEFAULT_MAX_REGEX_INPUT_LENGTH,
        timeout_seconds: float = DEFAULT_REGEX_TIMEOUT_SECONDS,
    ) -> None:
        if max_pattern_length < 1:
            raise ValueError(f"max_pattern_length must be >= 1, got {max_pattern_length}")
        if max_input_length < 1:
            raise ValueError(f"max_input_length must be >= 1, got {max_input_length}")
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError(f"timeout_seconds must be finite and > 0, got {timeout_seconds!r}")
        if pattern is not None and len(pattern) > max_pattern_length:
            raise ValueError(
                f"regex pattern length {len(pattern)} exceeds maximum {max_pattern_length}"
            )
        self._name = name
        self._pattern = pattern
        self._flags = _translate_re_flags(flags)
        self._max_pattern_length = max_pattern_length
        self._max_input_length = max_input_length
        self._timeout_seconds = timeout_seconds
        self._compiled: regex.Pattern[str] | None = (
            regex.compile(pattern, self._flags) if pattern is not None else None
        )
        self._output_path = output_path

    async def grade(self, sample: EvalSample, execution: NormalizedExecutionResult) -> GradeResult:
        now = datetime.now(UTC)
        text = _extract_text_or_unavailable(
            sample=sample,
            execution=execution,
            grader=self._name,
            grader_type="regex",
            output_path=self._output_path,
            now=now,
        )
        if isinstance(text, GradeResult):
            return text

        if self._compiled is not None:
            compiled = self._compiled
            active_pattern = self._pattern or ""
        else:
            if sample.reference is None:
                return _abstain_result(
                    sample=sample,
                    grader=self._name,
                    grader_type="regex",
                    reason="sample has no reference regex pattern",
                    now=now,
                )
            active_pattern = sample.reference
            if len(active_pattern) > self._max_pattern_length:
                return _error_result(
                    sample=sample,
                    grader=self._name,
                    grader_type="regex",
                    reason=(
                        f"regex pattern length {len(active_pattern)} exceeds maximum "
                        f"{self._max_pattern_length}"
                    ),
                    now=now,
                    extra={
                        "pattern_length": len(active_pattern),
                        "max_pattern_length": self._max_pattern_length,
                    },
                )
            try:
                compiled = regex.compile(active_pattern, self._flags)
            except regex.error as error:
                return _error_result(
                    sample=sample,
                    grader=self._name,
                    grader_type="regex",
                    reason=f"invalid regex pattern: {error}",
                    now=now,
                    extra={"pattern": active_pattern},
                )

        if len(text) > self._max_input_length:
            return _error_result(
                sample=sample,
                grader=self._name,
                grader_type="regex",
                reason=(f"regex input length {len(text)} exceeds maximum {self._max_input_length}"),
                now=now,
                extra={
                    "pattern": active_pattern,
                    "input_length": len(text),
                    "max_input_length": self._max_input_length,
                },
            )

        try:
            match = await asyncio.to_thread(
                _search_regex_with_timeout,
                compiled,
                text,
                self._timeout_seconds,
            )
        except TimeoutError:
            return _error_result(
                sample=sample,
                grader=self._name,
                grader_type="regex",
                reason=f"regex matching timed out after {self._timeout_seconds}s",
                now=now,
                extra={
                    "pattern": active_pattern,
                    "timeout_seconds": self._timeout_seconds,
                },
            )

        return _pass_fail_result(
            sample=sample,
            grader=self._name,
            grader_type="regex",
            passed=match is not None,
            evidence={
                "extracted": text,
                "pattern": active_pattern,
                "matched": match is not None,
                "match": match.group(0) if match is not None else None,
            },
            now=now,
        )


class IsJsonGrader:
    """Checks whether the extracted output is valid JSON."""

    def __init__(
        self,
        *,
        name: str,
        output_path: FieldPath = _DEFAULT_OUTPUT_PATH,
    ) -> None:
        self._name = name
        self._output_path = output_path

    async def grade(self, sample: EvalSample, execution: NormalizedExecutionResult) -> GradeResult:
        now = datetime.now(UTC)
        parsed, early_result = _extract_json_or_result(
            sample=sample,
            execution=execution,
            grader=self._name,
            grader_type="is_json",
            output_path=self._output_path,
            now=now,
        )
        if early_result is not None:
            return early_result

        return _pass_fail_result(
            sample=sample,
            grader=self._name,
            grader_type="is_json",
            passed=True,
            evidence={"valid": True, "parsed_type": type(parsed).__name__},
            now=now,
        )


def _load_jsonschema_validator(schema: dict[str, JsonValue]) -> Any | None:
    """Build a Draft 2020-12 validator if ``jsonschema`` is installed, else ``None``.

    The empty registry matters: without one, ``jsonschema`` fetches a ``$ref``
    that names a URL, and a deterministic grader must never touch the network.
    """
    try:
        from jsonschema import Draft202012Validator
        from referencing import Registry
    except ImportError:
        return None
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema, registry=Registry())


class JsonSchemaGrader:
    """Validates extracted JSON output against a Draft 2020-12 JSON Schema."""

    def __init__(
        self,
        *,
        name: str,
        schema: dict[str, JsonValue],
        output_path: FieldPath = _DEFAULT_OUTPUT_PATH,
    ) -> None:
        self._name = name
        self._schema = schema
        self._output_path = output_path
        self._validator: Any = _load_jsonschema_validator(schema)

    async def grade(self, sample: EvalSample, execution: NormalizedExecutionResult) -> GradeResult:
        now = datetime.now(UTC)
        instance, early_result = _extract_json_or_result(
            sample=sample,
            execution=execution,
            grader=self._name,
            grader_type="json_schema",
            output_path=self._output_path,
            now=now,
            unavailable_reason=(
                "jsonschema package is not installed" if self._validator is None else None
            ),
        )
        if early_result is not None:
            return early_result

        errors = sorted(self._validator.iter_errors(instance), key=lambda err: list(err.path))
        evidence: dict[str, Any] = {"valid": not errors}
        if errors:
            evidence["errors"] = [
                {
                    "path": ".".join(str(part) for part in err.path) or "<root>",
                    "message": err.message,
                }
                for err in errors
            ]
        return _pass_fail_result(
            sample=sample,
            grader=self._name,
            grader_type="json_schema",
            passed=not errors,
            evidence=evidence,
            now=now,
        )


def _compile_single_assertion(
    assertion: AssertionConfig,
    *,
    index: int,
    default_output_path: FieldPath,
) -> WeightedGrader:
    child_name = assertion.name or f"{assertion.type}[{index}]"
    output_path = (
        assertion.output_path if assertion.output_path is not None else default_output_path
    )
    grader: Grader
    if isinstance(assertion, ExactAssertion):
        grader = NormalizedExactAssertionGrader(
            name=child_name,
            expected=assertion.value,
            case_fold=assertion.case_fold,
            output_path=output_path,
        )
    elif isinstance(assertion, IExactAssertion):
        grader = NormalizedExactAssertionGrader(
            name=child_name,
            expected=assertion.value,
            case_fold=True,
            output_path=output_path,
        )
    elif isinstance(assertion, ContainsAssertion):
        grader = ContainsGrader(
            name=child_name,
            expected=assertion.value,
            case_sensitive=assertion.case_sensitive,
            output_path=output_path,
        )
    elif isinstance(assertion, IContainsAssertion):
        grader = ContainsGrader(
            name=child_name,
            expected=assertion.value,
            case_sensitive=False,
            output_path=output_path,
        )
    elif isinstance(assertion, ContainsAllAssertion):
        grader = ContainsSetGrader(
            name=child_name,
            values=assertion.values,
            mode="all",
            case_sensitive=assertion.case_sensitive,
            output_path=output_path,
        )
    elif isinstance(assertion, ContainsAnyAssertion):
        grader = ContainsSetGrader(
            name=child_name,
            values=assertion.values,
            mode="any",
            case_sensitive=assertion.case_sensitive,
            output_path=output_path,
        )
    elif isinstance(assertion, StartsWithAssertion):
        grader = StartsWithGrader(
            name=child_name,
            prefix=assertion.value,
            case_sensitive=assertion.case_sensitive,
            output_path=output_path,
        )
    elif isinstance(assertion, RegexAssertion):
        grader = RegexGrader(
            name=child_name,
            pattern=assertion.pattern,
            flags=regex_flags_to_int(assertion.flags),
            output_path=output_path,
        )
    elif isinstance(assertion, IsJsonAssertion):
        grader = IsJsonGrader(
            name=child_name,
            output_path=output_path,
        )
    elif isinstance(assertion, JsonSchemaAssertion):
        grader = JsonSchemaGrader(
            name=child_name,
            schema=assertion.json_schema,
            output_path=output_path,
        )
    else:  # pragma: no cover - exhaustive over AssertionConfig union
        raise TypeError(f"unsupported assertion config: {type(assertion).__name__}")

    return WeightedGrader(
        grader,
        weight=assertion.weight,
        hard_gate=assertion.hard_gate,
    )


def compile_assertions_grader(
    config: AssertionsGraderConfig,
    *,
    name: str,
) -> CompositeGrader:
    """Compile a declarative :class:`AssertionsGraderConfig` into a :class:`CompositeGrader`."""
    weighted = tuple(
        _compile_single_assertion(
            assertion,
            index=index,
            default_output_path=config.output_path,
        )
        for index, assertion in enumerate(config.assertions)
    )
    return CompositeGrader(name=name, graders=weighted)
