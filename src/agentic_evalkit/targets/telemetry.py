"""Build a target ``telemetry`` object from portable per-call records.

A target that runs an instrumented system in-process (for example a service
whose LLM calls flow through ExecutionKit's ``TraceCollector``) ends each
sample with a handful of per-call records. This module flattens those records
into the small ``telemetry`` object the target protocols carry — the same
field set :class:`~agentic_evalkit.targets.subprocess.SubprocessTarget`
validates on the wire — so every instrumented target speaks one envelope.

The records are *plain JSON-safe mappings*, not any producer's classes: this
module deliberately never imports ExecutionKit (or any other instrumented
library), so the mapping stays a documentation-level contract that any target
can honour. A record built by ``TraceCollector.to_jsonable()`` satisfies it
verbatim.

Two honesty rules, mirroring the study contract:

* **Missing stays missing.** A token or latency total is only emitted when
  *every* call reported it, and a model name only when every call was
  attributed to that one model; a partial total would silently undercount.
  Coverage counts always ride along under ``environment_metadata`` so a
  report can see how much of the work any total actually covers.
* **Malformed fails.** A record that violates the portable shape raises
  ``ValueError`` rather than being silently dropped — an uncounted call would
  make the envelope misleading in exactly the way the coverage counts exist
  to prevent.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from agentic_evalkit._numeric import finite_float

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = ["COVERAGE_KEY", "envelope_from_records"]

#: Key under which per-envelope coverage statistics are namespaced inside
#: ``environment_metadata`` (a caller-supplied key of the same name is
#: overwritten — coverage is authoritative here).
COVERAGE_KEY = "call_telemetry"


@dataclass(frozen=True, slots=True)
class _CallFacts:
    """Validated, fully-typed view of one portable per-call record."""

    call_id: str
    attempt_ids: tuple[str, ...]
    input_tokens: int | None
    output_tokens: int | None
    duration_ms: float | None
    model: str | None
    tool_call_names: tuple[str, ...]


def _optional_int(record: Mapping[str, Any], field: str) -> int | None:
    value = record.get(field)
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < 0
        or finite_float(value) is None
    ):
        raise ValueError(f"record {field} must be a nonnegative integer or None")
    # ``value`` stays ``Any`` after the disjunctive guard; ``int()`` is a
    # no-op at runtime and gives mypy the narrowed type.
    return int(value)


def _finite_nonnegative(value: object) -> float | None:
    """``value`` as a float, or ``None`` when it is not a finite nonnegative number.

    ``float()`` of an int beyond the float range raises ``OverflowError``;
    here that is a malformed value, not a crash.
    """
    numeric = finite_float(value)
    return numeric if numeric is not None and numeric >= 0 else None


def _finite_total(total: float, name: str) -> float:
    """Return ``total`` unchanged, or raise when the aggregate overflowed to ``inf``."""
    if finite_float(total) is None:
        raise ValueError(f"aggregate {name} is not a finite number")
    return total


def _optional_duration(record: Mapping[str, Any]) -> float | None:
    value = record.get("duration_ms")
    if value is None:
        return None
    duration = _finite_nonnegative(value)
    if duration is None:
        raise ValueError("record duration_ms must be a finite nonnegative number or None")
    return duration


def _optional_model(record: Mapping[str, Any], field: str) -> str | None:
    value = record.get(field)
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise ValueError(f"record {field} must be a nonempty string or None")
    return value


def _call_id(record: Mapping[str, Any]) -> str:
    value = record.get("call_id")
    if not isinstance(value, str) or not value:
        raise ValueError("record call_id must be a nonempty string")
    return str(value)


def _str_tuple(record: Mapping[str, Any], field: str) -> tuple[str, ...]:
    value = record.get(field, ())
    if not isinstance(value, (list, tuple)) or any(
        not isinstance(item, str) or not item for item in value
    ):
        raise ValueError(f"record {field} must be a list of nonempty strings")
    return tuple(value)


def _parse(record: Mapping[str, Any]) -> _CallFacts:
    # The served model is the fact; the requested one is the fallback
    # attribution when a provider does not report what it served.
    model = _optional_model(record, "served_model") or _optional_model(record, "requested_model")
    return _CallFacts(
        call_id=_call_id(record),
        attempt_ids=_str_tuple(record, "attempt_ids"),
        input_tokens=_optional_int(record, "input_tokens"),
        output_tokens=_optional_int(record, "output_tokens"),
        duration_ms=_optional_duration(record),
        model=model,
        tool_call_names=_str_tuple(record, "tool_call_names"),
    )


def _check_rates(input_rate: float | None, output_rate: float | None) -> None:
    if (input_rate is None) != (output_rate is None):
        raise ValueError("input_rate and output_rate must be supplied together or not at all")
    for name, rate in (("input_rate", input_rate), ("output_rate", output_rate)):
        if rate is not None and _finite_nonnegative(rate) is None:
            raise ValueError(f"{name} must be a finite nonnegative number")


def _totals(
    total: int, with_input: list[int], with_output: list[int], durations: list[float]
) -> dict[str, Any]:
    """Token and latency totals, each only when EVERY call reported it.

    A partial sum would read as the whole sample's consumption while
    silently omitting unmeasured calls.
    """
    totals: dict[str, Any] = {}
    if total and len(with_input) == total:
        totals["input_tokens"] = sum(with_input)
    if total and len(with_output) == total:
        totals["output_tokens"] = sum(with_output)
    if total and len(durations) == total:
        totals["latency_ms"] = _finite_total(sum(durations), "latency_ms")
    return totals


def _cost(
    total: int,
    with_input: list[int],
    with_output: list[int],
    input_rate: float | None,
    output_rate: float | None,
) -> float | None:
    """Token cost, only when rates are given and every call reported both token counts."""
    if (
        input_rate is None
        or output_rate is None
        or not total
        or len(with_input) != total
        or len(with_output) != total
    ):
        return None
    try:
        cost = sum(with_input) * input_rate + sum(with_output) * output_rate
    except OverflowError:
        cost = math.inf
    return _finite_total(cost, "cost_usd")


def _reported(calls: list[_CallFacts]) -> tuple[list[int], list[int], list[float]]:
    """The input tokens, output tokens and durations that calls reported."""
    with_input = [c.input_tokens for c in calls if c.input_tokens is not None]
    with_output = [c.output_tokens for c in calls if c.output_tokens is not None]
    durations = [c.duration_ms for c in calls if c.duration_ms is not None]
    return with_input, with_output, durations


def _models(calls: list[_CallFacts]) -> tuple[list[str], int]:
    """Distinct models in first-seen order, and how many calls had none."""
    models = list(dict.fromkeys(c.model for c in calls if c.model is not None))
    return models, sum(1 for c in calls if c.model is None)


def _model_name(models: list[str], unattributed: int) -> str | None:
    """The one model that served every call, or ``None``.

    A fallback chain that crossed models is reported under coverage instead
    of being flattened into a lie.
    """
    return models[0] if len(models) == 1 and not unattributed else None


def _trace_refs(calls: list[_CallFacts]) -> list[str]:
    refs = [f"call:{c.call_id}" for c in calls]
    refs.extend(f"attempt:{attempt_id}" for c in calls for attempt_id in c.attempt_ids)
    return refs


def envelope_from_records(
    records: list[Mapping[str, Any]],
    *,
    environment_metadata: Mapping[str, Any] | None = None,
    input_rate: float | None = None,
    output_rate: float | None = None,
) -> dict[str, Any]:
    """Flatten portable per-call records into one telemetry envelope.

    Args:
        records: Portable per-call records (JSON-safe mappings carrying
            ``call_id`` plus optional ``attempt_ids``, ``input_tokens`` /
            ``output_tokens``, ``duration_ms``, ``requested_model`` /
            ``served_model``, and ``tool_call_names``).
        environment_metadata: Extra JSON-safe metadata merged into the
            envelope (for example the target's build or deployment label).
        input_rate: Optional cost per input token.
        output_rate: Optional cost per output token.

    Returns:
        A dict using exactly the field set the target protocols carry
        (``input_tokens``, ``output_tokens``, ``cost_usd``, ``latency_ms``,
        ``model_name``, ``trace_refs``, ``tool_calls``,
        ``environment_metadata``). Fields with no honest value are omitted
        rather than zero-filled; ``environment_metadata`` is always present
        and carries per-envelope coverage counts under
        :data:`COVERAGE_KEY`.

    Raises:
        ValueError: If a record is malformed, if exactly one token rate is
            supplied, if a rate is not a finite nonnegative number, or if the
            summed latency or cost is not finite.
    """
    _check_rates(input_rate, output_rate)
    calls = [_parse(record) for record in records]
    total = len(calls)
    with_input, with_output, durations = _reported(calls)

    envelope: dict[str, Any] = _totals(total, with_input, with_output, durations)
    cost = _cost(total, with_input, with_output, input_rate, output_rate)
    if cost is not None:
        envelope["cost_usd"] = cost

    models, unattributed = _models(calls)
    model_name = _model_name(models, unattributed)
    if model_name is not None:
        envelope["model_name"] = model_name

    trace_refs = _trace_refs(calls)
    if trace_refs:
        envelope["trace_refs"] = trace_refs

    tool_calls = [{"name": name} for c in calls for name in c.tool_call_names]
    if tool_calls:
        envelope["tool_calls"] = tool_calls

    metadata = dict(environment_metadata or {})
    metadata[COVERAGE_KEY] = {
        "records": total,
        "with_input_tokens": len(with_input),
        "with_output_tokens": len(with_output),
        "with_duration_ms": len(durations),
        "models": models,
        "unattributed": unattributed,
    }
    envelope["environment_metadata"] = metadata
    return envelope
