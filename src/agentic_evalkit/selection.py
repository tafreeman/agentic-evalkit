"""Deterministic, non-eval predicate parser for ``DatasetSelection.filter``.

Parses declarative filter expressions over :class:`~agentic_evalkit.models.EvalSample`
fields (``sample_id``, ``tag``/``tags``, and ``metadata.<key>``) using a small
hand-written lexer and recursive-descent parser. Python ``eval``/``exec`` are
never used.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from agentic_evalkit.errors import ManifestValidationError

if TYPE_CHECKING:
    from pydantic import JsonValue

    from agentic_evalkit.models.runs import DatasetSelection
    from agentic_evalkit.models.samples import EvalSample

__all__ = ["SampleFilter", "parse_filter", "planned_total_samples", "resolve_shuffle_seed"]

_MISSING: Final[object] = object()
_KEYWORDS: Final[frozenset[str]] = frozenset({"and", "or", "not", "in"})
_BARE_CHARS: Final[frozenset[str]] = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.:/-+"
)


@dataclass(frozen=True)
class _Token:
    kind: str  # "WORD", "STRING", "OP", "LPAREN", "RPAREN", "LBRACKET", "RBRACKET", "COMMA", "EOF"
    value: str
    position: int


@dataclass(frozen=True)
class _Literal:
    value: str | int | float | bool | None
    raw: str
    quoted: bool


def _fail(expression: str, message: str, *, position: int | None = None) -> ManifestValidationError:
    location = f" at position {position}" if position is not None else ""
    return ManifestValidationError(
        message=f"invalid selection.filter {expression!r}{location}: {message}",
        context={"filter": expression},
    )


def _tokenize(expression: str) -> list[_Token]:
    tokens: list[_Token] = []
    index = 0
    length = len(expression)

    while index < length:
        ch = expression[index]
        if ch.isspace():
            index += 1
            continue
        if ch == "(":
            tokens.append(_Token("LPAREN", ch, index))
            index += 1
        elif ch == ")":
            tokens.append(_Token("RPAREN", ch, index))
            index += 1
        elif ch == "[":
            tokens.append(_Token("LBRACKET", ch, index))
            index += 1
        elif ch == "]":
            tokens.append(_Token("RBRACKET", ch, index))
            index += 1
        elif ch == ",":
            tokens.append(_Token("COMMA", ch, index))
            index += 1
        elif ch == "=":
            if index + 1 < length and expression[index + 1] == "=":
                tokens.append(_Token("OP", "==", index))
                index += 2
            else:
                tokens.append(_Token("OP", "=", index))
                index += 1
        elif ch == "!":
            if index + 1 < length and expression[index + 1] == "=":
                tokens.append(_Token("OP", "!=", index))
                index += 2
            else:
                raise _fail(expression, "expected '!=' after '!'", position=index)
        elif ch in ("'", '"'):
            quote = ch
            start = index
            index += 1
            chars: list[str] = []
            closed = False
            while index < length:
                cur = expression[index]
                if cur == "\\" and index + 1 < length:
                    chars.append(expression[index + 1])
                    index += 2
                elif cur == quote:
                    index += 1
                    closed = True
                    break
                else:
                    chars.append(cur)
                    index += 1
            if not closed:
                raise _fail(expression, "unterminated string literal", position=start)
            tokens.append(_Token("STRING", "".join(chars), start))
        elif ch in _BARE_CHARS:
            start = index
            while index < length and expression[index] in _BARE_CHARS:
                index += 1
            tokens.append(_Token("WORD", expression[start:index], start))
        else:
            raise _fail(expression, f"unexpected character {ch!r}", position=index)

    tokens.append(_Token("EOF", "", length))
    return tokens


def _parse_bare_scalar(raw: str) -> str | int | float | bool | None:
    lowered = raw.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if lowered in ("null", "none"):
        return None
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        return raw


def _is_field_name(name: str) -> bool:
    if name in ("sample_id", "tag", "tags"):
        return True
    if name.startswith("metadata."):
        parts = name.split(".")[1:]
        return bool(parts) and all(bool(part) for part in parts)
    return False


def _values_equal(left: object, right: object) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    return bool(left == right)


def _matches_literal(actual: object, literal: _Literal, *, string_field: bool) -> bool:
    if string_field:
        target = literal.value if literal.quoted else literal.raw
        return isinstance(actual, str) and actual == target
    return _values_equal(actual, literal.value)


def _resolve_field(sample: EvalSample, field: str) -> object:
    if field == "sample_id":
        return sample.sample_id
    if field in ("tag", "tags"):
        return sample.tags
    current: JsonValue = sample.metadata
    for part in field.split(".")[1:]:
        if isinstance(current, dict) and part in current:
            current = current[part]
        else:
            return _MISSING
    return current


@dataclass(frozen=True)
class _ComparisonNode:
    field: str
    op: str  # "=", "!=", "in", "not in"
    literals: tuple[_Literal, ...]

    def matches(self, sample: EvalSample) -> bool:
        value = _resolve_field(sample, self.field)
        is_tag_field = self.field in ("tag", "tags")
        is_string_field = self.field == "sample_id" or is_tag_field

        if self.op in ("=", "!="):
            literal = self.literals[0]
            if value is _MISSING:
                matched = False
            elif is_tag_field and isinstance(value, tuple):
                matched = any(_matches_literal(tag, literal, string_field=True) for tag in value)
            else:
                matched = _matches_literal(value, literal, string_field=is_string_field)
            return matched if self.op == "=" else not matched

        # Membership: "in" or "not in"
        if value is _MISSING:
            matched = False
        elif isinstance(value, (tuple, list)):
            matched = any(
                _matches_literal(item, lit, string_field=is_tag_field)
                for item in value
                for lit in self.literals
            )
        else:
            matched = any(
                _matches_literal(value, lit, string_field=is_string_field) for lit in self.literals
            )
        return matched if self.op == "in" else not matched


@dataclass(frozen=True)
class _ContainsNode:
    literal: _Literal
    field: str
    negated: bool

    def matches(self, sample: EvalSample) -> bool:
        value = _resolve_field(sample, self.field)
        is_tag_field = self.field in ("tag", "tags")
        if value is _MISSING:
            matched = False
        elif isinstance(value, (tuple, list)):
            matched = any(
                _matches_literal(item, self.literal, string_field=is_tag_field) for item in value
            )
        elif isinstance(value, str):
            needle = str(self.literal.value) if self.literal.quoted else self.literal.raw
            matched = needle in value
        else:
            matched = False
        return not matched if self.negated else matched


@dataclass(frozen=True)
class _NotNode:
    operand: _ExprNode

    def matches(self, sample: EvalSample) -> bool:
        return not self.operand.matches(sample)


@dataclass(frozen=True)
class _LogicalNode:
    op: str  # "and" or "or"
    left: _ExprNode
    right: _ExprNode

    def matches(self, sample: EvalSample) -> bool:
        if self.op == "and":
            return self.left.matches(sample) and self.right.matches(sample)
        return self.left.matches(sample) or self.right.matches(sample)


_ExprNode = _ComparisonNode | _ContainsNode | _NotNode | _LogicalNode


class _Parser:
    def __init__(self, expression: str, tokens: list[_Token]) -> None:
        self._expression = expression
        self._tokens = tokens
        self._index = 0

    def _peek(self, offset: int = 0) -> _Token:
        pos = self._index + offset
        if pos >= len(self._tokens):
            return self._tokens[-1]
        return self._tokens[pos]

    def _advance(self) -> _Token:
        token = self._tokens[self._index]
        self._index += 1
        return token

    def _is_keyword(self, token: _Token, keyword: str) -> bool:
        return token.kind == "WORD" and token.value.lower() == keyword

    def parse(self) -> _ExprNode:
        node = self._parse_or()
        trailing = self._peek()
        if trailing.kind != "EOF":
            raise _fail(
                self._expression,
                f"unexpected token {trailing.value!r}",
                position=trailing.position,
            )
        return node

    def _parse_or(self) -> _ExprNode:
        node = self._parse_and()
        while self._is_keyword(self._peek(), "or"):
            self._advance()
            right = self._parse_and()
            node = _LogicalNode(op="or", left=node, right=right)
        return node

    def _parse_and(self) -> _ExprNode:
        node = self._parse_not()
        while self._is_keyword(self._peek(), "and"):
            self._advance()
            right = self._parse_not()
            node = _LogicalNode(op="and", left=node, right=right)
        return node

    def _parse_not(self) -> _ExprNode:
        if self._is_keyword(self._peek(), "not"):
            self._advance()
            return _NotNode(operand=self._parse_not())
        return self._parse_primary()

    def _parse_primary(self) -> _ExprNode:
        token = self._peek()
        if token.kind == "LPAREN":
            self._advance()
            inner = self._parse_or()
            closing = self._peek()
            if closing.kind != "RPAREN":
                raise _fail(
                    self._expression,
                    "expected ')' to close grouped expression",
                    position=closing.position,
                )
            self._advance()
            return inner
        return self._parse_comparison()

    def _parse_literal(self) -> _Literal:
        token = self._peek()
        if token.kind == "STRING":
            self._advance()
            return _Literal(value=token.value, raw=token.value, quoted=True)
        if token.kind == "WORD" and token.value.lower() not in _KEYWORDS:
            self._advance()
            return _Literal(value=_parse_bare_scalar(token.value), raw=token.value, quoted=False)
        raise _fail(
            self._expression,
            f"expected literal value, got {token.value or 'end of expression'!r}",
            position=token.position,
        )

    def _parse_literal_collection(self) -> tuple[_Literal, ...]:
        opener = self._advance()
        close_kind = "RPAREN" if opener.kind == "LPAREN" else "RBRACKET"
        close_char = ")" if close_kind == "RPAREN" else "]"
        if self._peek().kind == close_kind:
            raise _fail(
                self._expression,
                "membership list cannot be empty",
                position=opener.position,
            )
        items = [self._parse_literal()]
        while self._peek().kind == "COMMA":
            self._advance()
            items.append(self._parse_literal())
        closing = self._peek()
        if closing.kind != close_kind:
            raise _fail(
                self._expression,
                f"expected {close_char!r} to close membership list",
                position=closing.position,
            )
        self._advance()
        return tuple(items)

    def _parse_comparison(self) -> _ExprNode:
        lhs = self._peek()
        if lhs.kind not in ("WORD", "STRING"):
            raise _fail(
                self._expression,
                f"expected field name or literal, got {lhs.value or 'end of expression'!r}",
                position=lhs.position,
            )
        if lhs.kind == "WORD" and lhs.value.lower() in _KEYWORDS:
            raise _fail(
                self._expression,
                f"unexpected keyword {lhs.value!r}",
                position=lhs.position,
            )

        # Check for "<literal> [not] in <field>" vs "<field> <op> <rhs>".
        next_tok = self._peek(1)
        is_not_in = self._is_keyword(next_tok, "not") and self._is_keyword(self._peek(2), "in")
        is_in = self._is_keyword(next_tok, "in")

        if is_in or is_not_in:
            after_op = self._peek(3 if is_not_in else 2)
            if after_op.kind in ("LPAREN", "LBRACKET"):
                field = self._consume_field()
                op = self._consume_in_op(negated=is_not_in)
                literals = self._parse_literal_collection()
                return _ComparisonNode(field=field, op=op, literals=literals)
            literal = self._parse_literal()
            self._consume_in_op(negated=is_not_in)
            field = self._consume_field()
            return _ContainsNode(literal=literal, field=field, negated=is_not_in)

        field = self._consume_field()
        op_tok = self._peek()
        if op_tok.kind != "OP":
            raise _fail(
                self._expression,
                f"expected operator ('=', '==', '!=', 'in', 'not in') after {field!r}",
                position=op_tok.position,
            )
        self._advance()
        normalized_op = "=" if op_tok.value in ("=", "==") else "!="
        literal = self._parse_literal()
        return _ComparisonNode(field=field, op=normalized_op, literals=(literal,))

    def _consume_in_op(self, *, negated: bool) -> str:
        if negated:
            self._advance()  # not
            self._advance()  # in
            return "not in"
        self._advance()  # in
        return "in"

    def _consume_field(self) -> str:
        token = self._peek()
        if token.kind != "WORD" or not _is_field_name(token.value):
            raise _fail(
                self._expression,
                (
                    f"unknown filter field {token.value or 'end of expression'!r}; "
                    "expected sample_id, tag, tags, or metadata.<key>"
                ),
                position=token.position,
            )
        self._advance()
        return token.value


@dataclass(frozen=True)
class SampleFilter:
    """Compiled, deterministic predicate over :class:`EvalSample`."""

    expression: str
    _root: _ExprNode

    def matches(self, sample: EvalSample) -> bool:
        """Return whether ``sample`` satisfies this filter predicate."""
        return self._root.matches(sample)


def parse_filter(expression: str) -> SampleFilter:
    """Parse a declarative ``selection.filter`` expression without ``eval``.

    Raises:
        ManifestValidationError: If ``expression`` is empty or syntactically invalid.
    """
    if not expression.strip():
        raise _fail(expression, "filter expression cannot be empty")
    tokens = _tokenize(expression)
    root = _Parser(expression, tokens).parse()
    return SampleFilter(expression=expression, _root=root)


def resolve_shuffle_seed(selection: DatasetSelection, *, sampling_seed: int | None = None) -> int:
    """Resolve the deterministic RNG seed for a shuffled ``DatasetSelection``.

    Precedence: ``selection.shuffle_seed``, then ``sampling_seed``, then ``0``.
    """
    if selection.shuffle_seed is not None:
        return selection.shuffle_seed
    if sampling_seed is not None:
        return sampling_seed
    return 0


def planned_total_samples(selection: DatasetSelection) -> int | None:
    """Estimate the planned sample count for progress/event reporting.

    Returns an exact count when ``sample_ids`` is set without a ``filter``,
    otherwise returns ``selection.limit``.
    """
    if selection.sample_ids and selection.filter is None:
        unique_count = len(dict.fromkeys(selection.sample_ids))
        remaining = max(0, unique_count - max(0, selection.offset))
        if selection.limit is not None:
            return min(remaining, max(0, selection.limit))
        return remaining
    return selection.limit
