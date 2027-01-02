"""Unit tests for built-in deterministic graders and declarative assertion compilation."""

from __future__ import annotations

import asyncio
import re
import time
from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import ValidationError

from agentic_evalkit.graders import deterministic as deterministic_mod
from agentic_evalkit.graders.deterministic import (
    DEFAULT_MAX_REGEX_PATTERN_LENGTH,
    ContainsGrader,
    ContainsSetGrader,
    IsJsonGrader,
    JsonSchemaGrader,
    NormalizedExactAssertionGrader,
    RegexGrader,
    StartsWithGrader,
    compile_assertions_grader,
)
from agentic_evalkit.models import (
    AssertionsGraderConfig,
    ContainsAllAssertion,
    ContainsAnyAssertion,
    ContainsAssertion,
    EvalSample,
    ExactAssertion,
    ExecutionStatus,
    GradeStatus,
    IContainsAssertion,
    IExactAssertion,
    IsJsonAssertion,
    JsonSchemaAssertion,
    NormalizedExecutionResult,
    RegexAssertion,
    StartsWithAssertion,
)


def _sample(reference: str | None = "Paris") -> EvalSample:
    return EvalSample(
        sample_id="s1",
        input={"question": "Capital of France?"},
        reference=reference,
        source_digest="sha256:row",
        adapter="field-map@1",
    )


def _execution(
    output: dict[str, Any] | None = None,
    *,
    status: ExecutionStatus = ExecutionStatus.COMPLETED,
) -> NormalizedExecutionResult:
    now = datetime.now(UTC)
    return NormalizedExecutionResult(
        sample_id="s1",
        attempt=1,
        output=output,
        status=status,
        started_at=now,
        finished_at=now,
    )


@pytest.mark.asyncio
async def test_normalized_exact_assertion_grader_cases() -> None:
    strict = NormalizedExactAssertionGrader(name="exact", case_fold=False)
    res_fail = await strict.grade(_sample("Paris"), _execution({"answer": "paris"}))
    assert res_fail.status is GradeStatus.FAIL
    assert res_fail.score == 0.0

    ci = NormalizedExactAssertionGrader(name="iexact", case_fold=True)
    res_pass = await ci.grade(_sample("Paris"), _execution({"answer": "  paris  "}))
    assert res_pass.status is GradeStatus.PASS
    assert res_pass.score == 1.0

    static = NormalizedExactAssertionGrader(
        name="static", expected="42", output_path=("result", "value")
    )
    res_static = await static.grade(_sample(None), _execution({"result": {"value": 42.0}}))
    assert res_static.status is GradeStatus.PASS

    res_abstain = await strict.grade(_sample(None), _execution({"answer": "Paris"}))
    assert res_abstain.status is GradeStatus.ABSTAIN

    res_missing = await static.grade(_sample("42"), _execution({"other": "42"}))
    assert res_missing.status is GradeStatus.UNAVAILABLE

    res_null = await strict.grade(_sample("42"), _execution({"answer": None}))
    assert res_null.status is GradeStatus.UNAVAILABLE

    res_incomplete = await strict.grade(
        _sample("42"), _execution(None, status=ExecutionStatus.TIMEOUT)
    )
    assert res_incomplete.status is GradeStatus.UNAVAILABLE


@pytest.mark.asyncio
async def test_contains_and_icontains_graders() -> None:
    sensitive = ContainsGrader(name="contains@1", case_sensitive=True)
    assert (
        await sensitive.grade(_sample("Paris"), _execution({"answer": "In Paris."}))
    ).status is (GradeStatus.PASS)
    assert (
        await sensitive.grade(_sample("Paris"), _execution({"answer": "In paris."}))
    ).status is (GradeStatus.FAIL)

    insensitive = ContainsGrader(name="icontains@1", case_sensitive=False)
    res_ci = await insensitive.grade(_sample("Paris"), _execution({"answer": "In paris."}))
    assert res_ci.status is GradeStatus.PASS
    assert res_ci.grader_type == "contains"

    assert (await sensitive.grade(_sample(None), _execution({"answer": "text"}))).status is (
        GradeStatus.ABSTAIN
    )
    assert (await sensitive.grade(_sample("x"), _execution({"other": "x"}))).status is (
        GradeStatus.UNAVAILABLE
    )


@pytest.mark.asyncio
async def test_contains_set_grader_all_and_any() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        ContainsSetGrader(name="empty", values=(), mode="all")

    all_grader = ContainsSetGrader(
        name="all", values=("alpha", "beta"), mode="all", case_sensitive=False
    )
    pass_all = await all_grader.grade(_sample(), _execution({"answer": "ALPHA and Beta"}))
    assert pass_all.status is GradeStatus.PASS
    assert pass_all.grader_type == "contains_all"
    assert pass_all.evidence["missing_values"] == []

    fail_all = await all_grader.grade(_sample(), _execution({"answer": "ALPHA only"}))
    assert fail_all.status is GradeStatus.FAIL
    assert fail_all.evidence["missing_values"] == ["beta"]

    any_grader = ContainsSetGrader(
        name="any", values=("alpha", "beta"), mode="any", case_sensitive=True
    )
    pass_any = await any_grader.grade(_sample(), _execution({"answer": "beta only"}))
    assert pass_any.status is GradeStatus.PASS
    assert pass_any.grader_type == "contains_any"

    fail_any = await any_grader.grade(_sample(), _execution({"answer": "BETA only"}))
    assert fail_any.status is GradeStatus.FAIL

    missing = await any_grader.grade(_sample(), _execution({"other": "beta"}))
    assert missing.status is GradeStatus.UNAVAILABLE


@pytest.mark.asyncio
async def test_starts_with_grader() -> None:
    grader = StartsWithGrader(name="sw", prefix="Result:", case_sensitive=False)
    assert (await grader.grade(_sample(), _execution({"answer": "result: ok"}))).status is (
        GradeStatus.PASS
    )
    assert (await grader.grade(_sample(), _execution({"answer": "ok: result"}))).status is (
        GradeStatus.FAIL
    )

    ref_grader = StartsWithGrader(name="sw-ref")
    assert (await ref_grader.grade(_sample(None), _execution({"answer": "abc"}))).status is (
        GradeStatus.ABSTAIN
    )
    assert (await ref_grader.grade(_sample("ab"), _execution({"other": "abc"}))).status is (
        GradeStatus.UNAVAILABLE
    )


@pytest.mark.asyncio
async def test_regex_grader() -> None:
    static = RegexGrader(name="re", pattern=r"\b\d{3}\b")
    res_pass = await static.grade(_sample(), _execution({"answer": "code 404 found"}))
    assert res_pass.status is GradeStatus.PASS
    assert res_pass.evidence["match"] == "404"

    res_fail = await static.grade(_sample(), _execution({"answer": "no code"}))
    assert res_fail.status is GradeStatus.FAIL
    assert res_fail.evidence["match"] is None

    ref_regex = RegexGrader(name="regex@1")
    assert (await ref_regex.grade(_sample(r"^Paris$"), _execution({"answer": "Paris"}))).status is (
        GradeStatus.PASS
    )
    assert (await ref_regex.grade(_sample(None), _execution({"answer": "Paris"}))).status is (
        GradeStatus.ABSTAIN
    )
    bad_ref = await ref_regex.grade(_sample("[unclosed"), _execution({"answer": "Paris"}))
    assert bad_ref.status is GradeStatus.ERROR
    assert bad_ref.score is None

    missing = await static.grade(_sample(), _execution({"other": "404"}))
    assert missing.status is GradeStatus.UNAVAILABLE


@pytest.mark.asyncio
async def test_is_json_grader() -> None:
    grader = IsJsonGrader(name="is-json@1")
    assert (await grader.grade(_sample(), _execution({"answer": '{"ok": true}'}))).status is (
        GradeStatus.PASS
    )
    assert (await grader.grade(_sample(), _execution({"answer": {"ok": True}}))).status is (
        GradeStatus.PASS
    )
    bad = await grader.grade(_sample(), _execution({"answer": "{broken"}))
    assert bad.status is GradeStatus.FAIL
    assert bad.evidence["reason"] == "invalid JSON"

    missing = await grader.grade(_sample(), _execution({"other": "{}"}))
    assert missing.status is GradeStatus.UNAVAILABLE

    incomplete = await grader.grade(_sample(), _execution(None, status=ExecutionStatus.ERROR))
    assert incomplete.status is GradeStatus.UNAVAILABLE


@pytest.mark.asyncio
async def test_json_schema_grader_and_missing_dependency_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    schema: dict[str, Any] = {
        "type": "object",
        "properties": {"status": {"type": "string"}, "count": {"type": "integer"}},
        "required": ["status", "count"],
    }
    grader = JsonSchemaGrader(name="schema", schema=schema)

    ok_str = await grader.grade(_sample(), _execution({"answer": '{"status": "ok", "count": 2}'}))
    assert ok_str.status is GradeStatus.PASS

    ok_obj = await grader.grade(_sample(), _execution({"answer": {"status": "ok", "count": 2}}))
    assert ok_obj.status is GradeStatus.PASS

    bad_json = await grader.grade(_sample(), _execution({"answer": "not json"}))
    assert bad_json.status is GradeStatus.FAIL
    assert bad_json.evidence["reason"] == "invalid JSON"

    bad_schema = await grader.grade(_sample(), _execution({"answer": '{"status": "ok"}'}))
    assert bad_schema.status is GradeStatus.FAIL
    assert bad_schema.evidence["valid"] is False
    assert bad_schema.evidence["errors"]

    missing = await grader.grade(_sample(), _execution({"other": "{}"}))
    assert missing.status is GradeStatus.UNAVAILABLE

    incomplete = await grader.grade(_sample(), _execution(None, status=ExecutionStatus.TIMEOUT))
    assert incomplete.status is GradeStatus.UNAVAILABLE

    monkeypatch.setattr(deterministic_mod, "_load_jsonschema_validator", lambda _s: None)
    unavailable_grader = JsonSchemaGrader(name="no-jsonschema", schema=schema)
    res_unavail = await unavailable_grader.grade(_sample(), _execution({"answer": "{}"}))
    assert res_unavail.status is GradeStatus.UNAVAILABLE
    assert "jsonschema" in str(res_unavail.evidence["reason"])


@pytest.mark.asyncio
async def test_compile_assertions_grader_all_variants_and_hard_gate() -> None:
    config = AssertionsGraderConfig(
        output_path=("payload", "text"),
        assertions=(
            ExactAssertion(name="exact-check", value="hello world", case_fold=True, weight=1.0),
            IExactAssertion(value="HELLO WORLD", weight=1.0),
            ContainsAssertion(value="hello", case_sensitive=True, weight=1.0),
            IContainsAssertion(value="WORLD", weight=1.0),
            ContainsAllAssertion(values=("hello", "world"), weight=1.0),
            ContainsAnyAssertion(values=("missing", "world"), weight=1.0),
            StartsWithAssertion(value="hello", weight=1.0),
            RegexAssertion(pattern=r"^hello\s+world$", flags=("ignorecase",), weight=1.0),
            IsJsonAssertion(output_path=("payload", "meta"), weight=1.0, hard_gate=True),
            JsonSchemaAssertion(
                json_schema={"type": "object", "required": ["ok"]},
                output_path=("payload", "meta"),
                weight=2.0,
                hard_gate=True,
            ),
        ),
    )
    composite = compile_assertions_grader(config, name="assertions@1:test")
    passing = await composite.grade(
        _sample(),
        _execution({"payload": {"text": "hello world", "meta": {"ok": True}}}),
    )
    assert passing.status is GradeStatus.PASS
    assert passing.score == pytest.approx(1.0)
    children = passing.evidence["children"]
    assert isinstance(children, list)
    assert len(children) == 10
    assert children[0]["grader"] == "exact-check"
    assert children[8]["hard_gate"] is True

    # Failing hard-gated json_schema forces overall FAIL even though 9 other checks pass.
    hard_fail = await composite.grade(
        _sample(),
        _execution({"payload": {"text": "hello world", "meta": {"wrong": True}}}),
    )
    assert hard_fail.status is GradeStatus.FAIL
    assert hard_fail.hard_gate is True


@pytest.mark.asyncio
async def test_nested_list_index_and_dict_coercion_in_output_path() -> None:
    grader = ContainsGrader(
        name="nested",
        expected="Paris",
        output_path=("choices", 0, "message"),
    )
    res = await grader.grade(
        _sample(),
        _execution({"choices": [{"message": {"city": "Paris"}}]}),
    )
    assert res.status is GradeStatus.PASS


@pytest.mark.asyncio
async def test_json_schema_grader_never_fetches_a_remote_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fetched: list[Any] = []

    def _record(*args: Any, **_kwargs: Any) -> None:
        fetched.append(args)
        raise OSError("network access from a deterministic grader")

    monkeypatch.setattr("urllib.request.urlopen", _record)
    grader = JsonSchemaGrader(name="remote", schema={"$ref": "https://example.com/schema.json"})

    with pytest.raises(Exception, match=r"schema\.json"):
        await grader.grade(_sample(), _execution({"answer": {"status": "ok"}}))

    assert fetched == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "grader",
    [ContainsGrader(name="contains"), StartsWithGrader(name="starts")],
    ids=["contains", "starts_with"],
)
async def test_empty_reference_abstains_instead_of_always_passing(
    grader: ContainsGrader | StartsWithGrader,
) -> None:
    result = await grader.grade(_sample(""), _execution({"answer": "anything"}))

    assert result.status is GradeStatus.ABSTAIN


@pytest.mark.parametrize(
    "assertion",
    [
        {"type": "contains", "value": ""},
        {"type": "icontains", "value": ""},
        {"type": "starts_with", "value": ""},
        {"type": "contains_any", "values": ["yes", ""]},
        {"type": "contains_all", "values": [""]},
    ],
    ids=lambda assertion: str(assertion["type"]),
)
def test_config_rejects_a_substring_that_matches_everything(assertion: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        AssertionsGraderConfig.model_validate({"assertions": [assertion]})


@pytest.mark.asyncio
async def test_is_json_grader_accepts_json_null_without_coercing_to_unavailable() -> None:
    grader = IsJsonGrader(name="is-json-null")

    null_literal = await grader.grade(_sample(), _execution({"answer": None}))
    assert null_literal.status is GradeStatus.PASS
    assert null_literal.score == 1.0
    assert null_literal.evidence == {"valid": True, "parsed_type": "NoneType"}

    null_string = await grader.grade(_sample(), _execution({"answer": "null"}))
    assert null_string.status is GradeStatus.PASS
    assert null_string.score == 1.0
    assert null_string.evidence == {"valid": True, "parsed_type": "NoneType"}


@pytest.mark.asyncio
async def test_json_schema_grader_preserves_unavailable_check_precedence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(deterministic_mod, "_load_jsonschema_validator", lambda _s: None)
    grader = JsonSchemaGrader(name="schema-precedence", schema={"type": "object"})

    incomplete = await grader.grade(_sample(), _execution(None, status=ExecutionStatus.TIMEOUT))
    assert incomplete.status is GradeStatus.UNAVAILABLE
    assert incomplete.evidence["reason"] == "execution did not complete"

    missing_path = await grader.grade(_sample(), _execution({"other": "{}"}))
    assert missing_path.status is GradeStatus.UNAVAILABLE
    assert missing_path.evidence["reason"] == "jsonschema package is not installed"


@pytest.mark.asyncio
async def test_regex_grader_nested_quantifier_completes_quickly() -> None:
    grader = RegexGrader(name="regex@1", timeout_seconds=0.2)
    started = time.perf_counter()
    result = await grader.grade(_sample("(a+)+b"), _execution({"answer": ("a" * 24) + "!"}))
    elapsed = time.perf_counter() - started

    assert elapsed < 0.5
    assert result.status in {GradeStatus.FAIL, GradeStatus.ERROR}
    assert result.hard_gate is False


@pytest.mark.asyncio
async def test_regex_grader_backtracking_timeout_fails_closed_without_blocking_loop() -> None:
    grader = RegexGrader(name="regex@1", timeout_seconds=0.05)
    ticks = 0

    async def _ticker() -> None:
        nonlocal ticks
        for _ in range(5):
            await asyncio.sleep(0.01)
            ticks += 1

    started = time.perf_counter()
    result, _ = await asyncio.gather(
        grader.grade(_sample("(a|aa)+b"), _execution({"answer": ("a" * 30) + "!"})),
        _ticker(),
    )
    elapsed = time.perf_counter() - started

    assert elapsed < 0.5
    assert ticks == 5
    assert result.status is GradeStatus.ERROR
    assert result.score is None
    assert result.hard_gate is False
    assert "timed out" in str(result.evidence["reason"])
    assert result.evidence["pattern"] == "(a|aa)+b"
    assert result.evidence["timeout_seconds"] == 0.05


@pytest.mark.asyncio
async def test_regex_grader_and_assertion_enforce_length_caps() -> None:
    oversized_default_pattern = "a" * (DEFAULT_MAX_REGEX_PATTERN_LENGTH + 1)
    with pytest.raises(ValidationError, match="exceeds maximum"):
        RegexAssertion(pattern=oversized_default_pattern)

    with pytest.raises(ValueError, match="exceeds maximum"):
        RegexGrader(name="re-static", pattern="a" * 17, max_pattern_length=16)

    grader = RegexGrader(name="regex@1", max_pattern_length=16, max_input_length=16)

    oversized_ref = await grader.grade(_sample("a" * 17), _execution({"answer": "a"}))
    assert oversized_ref.status is GradeStatus.ERROR
    assert oversized_ref.score is None
    assert oversized_ref.hard_gate is False
    assert "exceeds maximum" in str(oversized_ref.evidence["reason"])
    assert oversized_ref.evidence["pattern_length"] == 17
    assert oversized_ref.evidence["max_pattern_length"] == 16

    oversized_input = await grader.grade(_sample("a+"), _execution({"answer": "a" * 17}))
    assert oversized_input.status is GradeStatus.ERROR
    assert oversized_input.score is None
    assert oversized_input.hard_gate is False
    assert "exceeds maximum" in str(oversized_input.evidence["reason"])
    assert oversized_input.evidence["input_length"] == 17
    assert oversized_input.evidence["max_input_length"] == 16


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_pattern_length": 0},
        {"max_input_length": 0},
        {"timeout_seconds": 0.0},
        {"timeout_seconds": -1.0},
        {"timeout_seconds": float("nan")},
        {"timeout_seconds": float("inf")},
    ],
)
def test_regex_grader_rejects_invalid_bound_configuration(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        RegexGrader(name="re-bad-config", **kwargs)


@pytest.mark.asyncio
async def test_regex_grader_translates_stdlib_re_ascii_flag() -> None:
    ascii_grader = RegexGrader(name="re-ascii", pattern=r"^\w+$", flags=re.ASCII)
    unicode_grader = RegexGrader(name="re-unicode", pattern=r"^\w+$")

    assert (await ascii_grader.grade(_sample(), _execution({"answer": "abc123"}))).status is (
        GradeStatus.PASS
    )
    assert (await ascii_grader.grade(_sample(), _execution({"answer": "café"}))).status is (
        GradeStatus.FAIL
    )
    assert (await unicode_grader.grade(_sample(), _execution({"answer": "café"}))).status is (
        GradeStatus.PASS
    )
