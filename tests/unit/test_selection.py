"""Unit tests for the deterministic, non-eval ``selection.filter`` parser."""

from __future__ import annotations

import pytest

from agentic_evalkit.errors import ManifestValidationError
from agentic_evalkit.models import DatasetSelection, EvalSample
from agentic_evalkit.selection import parse_filter, planned_total_samples, resolve_shuffle_seed


def _sample(
    sample_id: str = "gsm8k:42",
    *,
    tags: tuple[str, ...] = ("math", "grade-school"),
    metadata: dict[str, object] | None = None,
) -> EvalSample:
    return EvalSample(
        sample_id=sample_id,
        input={"question": "2+2?"},
        reference="4",
        tags=tags,
        metadata=metadata if metadata is not None else {},
        source_digest=f"sha256:{sample_id}",
        adapter="gsm8k@1",
    )


def test_equality_and_inequality_on_sample_id_tags_and_metadata() -> None:
    sample = _sample(
        "gsm8k:42",
        tags=("math", "algebra"),
        metadata={
            "difficulty": "hard",
            "level": 3,
            "score": 1.5,
            "verified": True,
            "note": None,
            "nested": {"topic": "linear"},
        },
    )

    assert parse_filter("sample_id=gsm8k:42").matches(sample)
    assert parse_filter("sample_id == 'gsm8k:42'").matches(sample)
    assert not parse_filter("sample_id!=gsm8k:42").matches(sample)
    assert parse_filter("sample_id!=gsm8k:99").matches(sample)

    assert parse_filter("tag=math").matches(sample)
    assert parse_filter("tags=algebra").matches(sample)
    assert not parse_filter("tag=science").matches(sample)
    assert parse_filter("tag!=science").matches(sample)
    assert not parse_filter("tags!=math").matches(sample)

    assert parse_filter("metadata.difficulty=hard").matches(sample)
    assert parse_filter('metadata.difficulty=="hard"').matches(sample)
    assert parse_filter("metadata.level=3").matches(sample)
    assert parse_filter("metadata.score=1.5").matches(sample)
    assert parse_filter("metadata.verified=true").matches(sample)
    assert not parse_filter("metadata.verified=false").matches(sample)
    assert not parse_filter("metadata.verified=1").matches(sample)
    assert not parse_filter("metadata.level=true").matches(sample)
    assert parse_filter("metadata.note=null").matches(sample)
    assert parse_filter("metadata.note=none").matches(sample)
    assert parse_filter("metadata.nested.topic=linear").matches(sample)

    # Missing metadata keys never match '=' (even '=null') and satisfy '!='.
    assert not parse_filter("metadata.missing=hard").matches(sample)
    assert not parse_filter("metadata.missing=null").matches(sample)
    assert not parse_filter("metadata.nested.missing=linear").matches(sample)
    assert not parse_filter("metadata.difficulty.sub=x").matches(sample)
    assert parse_filter("metadata.missing!=hard").matches(sample)


def test_membership_operators_in_both_directions() -> None:
    sample = _sample(
        "gsm8k:42",
        tags=("math", "algebra"),
        metadata={
            "difficulty": "hard",
            "topics": ["arithmetic", "fractions"],
            "title": "word-problem-42",
            "count": 5,
        },
    )

    assert parse_filter("sample_id in (gsm8k:1, gsm8k:42)").matches(sample)
    assert not parse_filter("sample_id in [gsm8k:1, gsm8k:2]").matches(sample)
    assert parse_filter("sample_id not in [gsm8k:1, gsm8k:2]").matches(sample)

    assert parse_filter("tag in (science, math)").matches(sample)
    assert parse_filter("tags in [algebra]").matches(sample)
    assert parse_filter("tag not in (science, history)").matches(sample)
    assert not parse_filter("tag not in (science, math)").matches(sample)

    assert parse_filter("metadata.difficulty in (medium, hard)").matches(sample)
    assert parse_filter("metadata.topics in (geometry, fractions)").matches(sample)
    assert not parse_filter("metadata.missing in (hard, easy)").matches(sample)
    assert parse_filter("metadata.missing not in (hard, easy)").matches(sample)

    # Reverse membership: <literal> [not] in <field>
    assert parse_filter("math in tags").matches(sample)
    assert parse_filter("'algebra' in tag").matches(sample)
    assert parse_filter("science not in tags").matches(sample)
    assert not parse_filter("math not in tags").matches(sample)
    assert parse_filter("fractions in metadata.topics").matches(sample)
    assert parse_filter("problem in metadata.title").matches(sample)
    assert not parse_filter("x in metadata.missing").matches(sample)
    assert parse_filter("x not in metadata.missing").matches(sample)
    assert not parse_filter("5 in metadata.count").matches(sample)


def test_boolean_logic_precedence_grouping_and_quoting() -> None:
    hard_math = _sample("s:1", tags=("math",), metadata={"difficulty": "hard", "note": 'a "b" c'})
    easy_math = _sample("s:2", tags=("math",), metadata={"difficulty": "easy"})
    hard_code = _sample("s:3", tags=("code",), metadata={"difficulty": "hard"})

    # `and` binds tighter than `or`
    expr = parse_filter("tag=code or tag=math and metadata.difficulty=hard")
    assert expr.matches(hard_math)
    assert not expr.matches(easy_math)
    assert expr.matches(hard_code)

    # Parentheses override precedence
    grouped = parse_filter("(tag=code or tag=math) and metadata.difficulty=hard")
    assert grouped.matches(hard_math)
    assert not grouped.matches(easy_math)
    assert grouped.matches(hard_code)

    # Unary `not` and case-insensitive keywords
    negated = parse_filter("NOT (tag=code OR metadata.difficulty=easy)")
    assert negated.matches(hard_math)
    assert not negated.matches(easy_math)
    assert not negated.matches(hard_code)

    # Escaped quotes in string literals
    escaped = parse_filter(r'metadata.note="a \"b\" c"')
    assert escaped.matches(hard_math)

    # Bare numeric literal compared against string field `sample_id`
    numeric_id = _sample("42")
    assert parse_filter("sample_id=42").matches(numeric_id)
    assert parse_filter("sample_id='42'").matches(numeric_id)


@pytest.mark.parametrize(
    "bad_expression",
    [
        "",
        "   ",
        "tag=",
        "tag= and metadata.difficulty=hard",
        "tag='unterminated",
        "tag!math",
        "tag=@math",
        "unknown_field=foo",
        "metadata=foo",
        "metadata.=foo",
        "metadata.a.=foo",
        "tag",
        "tag math",
        "tag in ()",
        "tag in []",
        "tag in (math",
        "tag in [math)",
        "(tag=math",
        "tag=math)",
        "tag=math extra",
        "and tag=math",
        "=math",
        "__import__('os').system('ls')",
        "eval('True')",
    ],
)
def test_invalid_filter_expressions_raise_manifest_validation_error(bad_expression: str) -> None:
    with pytest.raises(ManifestValidationError):
        parse_filter(bad_expression)


def test_planned_total_samples_estimates_selection_counts() -> None:
    assert planned_total_samples(DatasetSelection()) is None
    assert planned_total_samples(DatasetSelection(limit=5)) == 5
    assert planned_total_samples(DatasetSelection(sample_ids=("a", "b", "a"))) == 2
    assert planned_total_samples(DatasetSelection(sample_ids=("a", "b", "c"), offset=1)) == 2
    assert (
        planned_total_samples(DatasetSelection(sample_ids=("a", "b", "c"), offset=1, limit=1)) == 1
    )
    assert (
        planned_total_samples(DatasetSelection(sample_ids=("a", "b"), filter="tag=math", limit=5))
        == 5
    )
    assert planned_total_samples(DatasetSelection(sample_ids=("a", "b"), filter="tag=math")) is None


def test_resolve_shuffle_seed_precedence() -> None:
    assert (
        resolve_shuffle_seed(DatasetSelection(shuffle=True, shuffle_seed=9), sampling_seed=4) == 9
    )
    assert (
        resolve_shuffle_seed(DatasetSelection(shuffle=True, shuffle_seed=0), sampling_seed=4) == 0
    )
    assert resolve_shuffle_seed(DatasetSelection(shuffle=True), sampling_seed=4) == 4
    assert resolve_shuffle_seed(DatasetSelection(shuffle=True), sampling_seed=0) == 0
    assert resolve_shuffle_seed(DatasetSelection(shuffle=True), sampling_seed=None) == 0
