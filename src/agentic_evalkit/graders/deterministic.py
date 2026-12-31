"""Built-in deterministic graders and compiler for declarative assertion suites."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal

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
    if execution.status is not ExecutionStatus.COMPLETED or execution.output is None:
        return _unavailable_result(
            sample=sample,
            grader=grader,
            grader_type=grader_type,
            reason="execution did not complete",
            now=now,
        )
    found, raw_value = _extract_value(execution, output_path)
    if not found:
        return _unavailable_result(
            sample=sample,
            grader=grader,
            grader_type=grader_type,
            reason=f"output path {list(output_path)!r} not found",
            now=now,
            extra={"output_path": list(output_path)},
        )
    text = _coerce_text(raw_value)
    if text is None:
        return _unavailable_result(
            sample=sample,
            grader=grader,
            grader_type=grader_type,
            reason=f"output path {list(output_path)!r} resolved to null",
            now=now,
            extra={"output_path": list(output_path)},
        )
    return text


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
        extracted = _extract_text_or_unavailable(
            sample=sample,
            execution=execution,
            grader=self._name,
            grader_type="exact_match",
            output_path=self._output_path,
            now=now,
        )
        if isinstance(extracted, GradeResult):
            return extracted
        text = extracted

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
        return GradeResult(
            sample_id=sample.sample_id,
            grader=self._name,
            grader_type="exact_match",
            status=GradeStatus.PASS if is_match else GradeStatus.FAIL,
            score=1.0 if is_match else 0.0,
            hard_gate=False,
            evidence={
                "extracted": text,
                "expected": target,
                "canonical_extracted": canonical_extracted,
                "canonical_expected": canonical_expected,
                "case_fold": self._case_fold,
            },
            created_at=now,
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
        extracted = _extract_text_or_unavailable(
            sample=sample,
            execution=execution,
            grader=self._name,
            grader_type="contains",
            output_path=self._output_path,
            now=now,
        )
        if isinstance(extracted, GradeResult):
            return extracted
        text = extracted

        target = self._expected if self._expected is not None else sample.reference
        if not target:  # "" is in every string, so it would always pass
            return _abstain_result(
                sample=sample,
                grader=self._name,
                grader_type="contains",
                reason="sample has no reference answer",
                now=now,
            )

        haystack = text if self._case_sensitive else text.casefold()
        needle = target if self._case_sensitive else target.casefold()
        matched = needle in haystack
        return GradeResult(
            sample_id=sample.sample_id,
            grader=self._name,
            grader_type="contains",
            status=GradeStatus.PASS if matched else GradeStatus.FAIL,
            score=1.0 if matched else 0.0,
            hard_gate=False,
            evidence={
                "extracted": text,
                "expected": target,
                "case_sensitive": self._case_sensitive,
                "matched": matched,
            },
            created_at=now,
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
        extracted = _extract_text_or_unavailable(
            sample=sample,
            execution=execution,
            grader=self._name,
            grader_type=self._grader_type,
            output_path=self._output_path,
            now=now,
        )
        if isinstance(extracted, GradeResult):
            return extracted
        text = extracted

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
        return GradeResult(
            sample_id=sample.sample_id,
            grader=self._name,
            grader_type=self._grader_type,
            status=GradeStatus.PASS if passed else GradeStatus.FAIL,
            score=1.0 if passed else 0.0,
            hard_gate=False,
            evidence={
                "extracted": text,
                "mode": self._mode,
                "case_sensitive": self._case_sensitive,
                "matched_values": matched_values,
                "missing_values": missing_values,
            },
            created_at=now,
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
        extracted = _extract_text_or_unavailable(
            sample=sample,
            execution=execution,
            grader=self._name,
            grader_type="starts_with",
            output_path=self._output_path,
            now=now,
        )
        if isinstance(extracted, GradeResult):
            return extracted
        text = extracted

        target = self._prefix if self._prefix is not None else sample.reference
        if not target:  # "" is in every string, so it would always pass
            return _abstain_result(
                sample=sample,
                grader=self._name,
                grader_type="starts_with",
                reason="sample has no reference answer",
                now=now,
            )

        haystack = text if self._case_sensitive else text.casefold()
        needle = target if self._case_sensitive else target.casefold()
        matched = haystack.startswith(needle)
        return GradeResult(
            sample_id=sample.sample_id,
            grader=self._name,
            grader_type="starts_with",
            status=GradeStatus.PASS if matched else GradeStatus.FAIL,
            score=1.0 if matched else 0.0,
            hard_gate=False,
            evidence={
                "extracted": text,
                "expected_prefix": target,
                "case_sensitive": self._case_sensitive,
                "matched": matched,
            },
            created_at=now,
        )


class RegexGrader:
    """Checks whether the extracted output matches a regex pattern (or ``sample.reference``)."""

    def __init__(
        self,
        *,
        name: str,
        pattern: str | None = None,
        flags: int = 0,
        output_path: FieldPath = _DEFAULT_OUTPUT_PATH,
    ) -> None:
        self._name = name
        self._pattern = pattern
        self._flags = flags
        self._compiled: re.Pattern[str] | None = (
            re.compile(pattern, flags) if pattern is not None else None
        )
        self._output_path = output_path

    async def grade(self, sample: EvalSample, execution: NormalizedExecutionResult) -> GradeResult:
        now = datetime.now(UTC)
        extracted = _extract_text_or_unavailable(
            sample=sample,
            execution=execution,
            grader=self._name,
            grader_type="regex",
            output_path=self._output_path,
            now=now,
        )
        if isinstance(extracted, GradeResult):
            return extracted
        text = extracted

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
            try:
                compiled = re.compile(active_pattern, self._flags)
            except re.error as error:
                return GradeResult(
                    sample_id=sample.sample_id,
                    grader=self._name,
                    grader_type="regex",
                    status=GradeStatus.ERROR,
                    score=None,
                    hard_gate=False,
                    evidence={
                        "reason": f"invalid regex pattern: {error}",
                        "pattern": active_pattern,
                    },
                    created_at=now,
                )

        match = compiled.search(text)
        return GradeResult(
            sample_id=sample.sample_id,
            grader=self._name,
            grader_type="regex",
            status=GradeStatus.PASS if match is not None else GradeStatus.FAIL,
            score=1.0 if match is not None else 0.0,
            hard_gate=False,
            evidence={
                "extracted": text,
                "pattern": active_pattern,
                "matched": match is not None,
                "match": match.group(0) if match is not None else None,
            },
            created_at=now,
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
        if execution.status is not ExecutionStatus.COMPLETED or execution.output is None:
            return _unavailable_result(
                sample=sample,
                grader=self._name,
                grader_type="is_json",
                reason="execution did not complete",
                now=now,
            )
        found, raw_value = _extract_value(execution, self._output_path)
        if not found:
            return _unavailable_result(
                sample=sample,
                grader=self._name,
                grader_type="is_json",
                reason=f"output path {list(self._output_path)!r} not found",
                now=now,
                extra={"output_path": list(self._output_path)},
            )

        if isinstance(raw_value, str):
            try:
                parsed: Any = json.loads(raw_value)
            except json.JSONDecodeError as error:
                return GradeResult(
                    sample_id=sample.sample_id,
                    grader=self._name,
                    grader_type="is_json",
                    status=GradeStatus.FAIL,
                    score=0.0,
                    hard_gate=False,
                    evidence={"reason": "invalid JSON", "error": str(error)},
                    created_at=now,
                )
            parsed_type = type(parsed).__name__
        else:
            parsed_type = type(raw_value).__name__

        return GradeResult(
            sample_id=sample.sample_id,
            grader=self._name,
            grader_type="is_json",
            status=GradeStatus.PASS,
            score=1.0,
            hard_gate=False,
            evidence={"valid": True, "parsed_type": parsed_type},
            created_at=now,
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
        self._validator: Any | None = _load_jsonschema_validator(schema)

    async def grade(self, sample: EvalSample, execution: NormalizedExecutionResult) -> GradeResult:
        now = datetime.now(UTC)
        if execution.status is not ExecutionStatus.COMPLETED or execution.output is None:
            return _unavailable_result(
                sample=sample,
                grader=self._name,
                grader_type="json_schema",
                reason="execution did not complete",
                now=now,
            )
        if self._validator is None:
            return _unavailable_result(
                sample=sample,
                grader=self._name,
                grader_type="json_schema",
                reason="jsonschema package is not installed",
                now=now,
            )
        found, raw_value = _extract_value(execution, self._output_path)
        if not found:
            return _unavailable_result(
                sample=sample,
                grader=self._name,
                grader_type="json_schema",
                reason=f"output path {list(self._output_path)!r} not found",
                now=now,
                extra={"output_path": list(self._output_path)},
            )

        instance: Any
        if isinstance(raw_value, str):
            try:
                instance = json.loads(raw_value)
            except json.JSONDecodeError as error:
                return GradeResult(
                    sample_id=sample.sample_id,
                    grader=self._name,
                    grader_type="json_schema",
                    status=GradeStatus.FAIL,
                    score=0.0,
                    hard_gate=False,
                    evidence={"reason": "invalid JSON", "error": str(error)},
                    created_at=now,
                )
        else:
            instance = raw_value

        errors = sorted(self._validator.iter_errors(instance), key=lambda err: list(err.path))
        if errors:
            return GradeResult(
                sample_id=sample.sample_id,
                grader=self._name,
                grader_type="json_schema",
                status=GradeStatus.FAIL,
                score=0.0,
                hard_gate=False,
                evidence={
                    "valid": False,
                    "errors": [
                        {
                            "path": ".".join(str(part) for part in err.path) or "<root>",
                            "message": err.message,
                        }
                        for err in errors
                    ],
                },
                created_at=now,
            )

        return GradeResult(
            sample_id=sample.sample_id,
            grader=self._name,
            grader_type="json_schema",
            status=GradeStatus.PASS,
            score=1.0,
            hard_gate=False,
            evidence={"valid": True},
            created_at=now,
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
