"""Unit tests for RunLimits models, manifest limits block, events, and RunLimitController."""

from __future__ import annotations

import math
import typing
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

import pytest
from pydantic import ValidationError

from agentic_evalkit import events
from agentic_evalkit.errors import ManifestValidationError
from agentic_evalkit.events import ALL_EVENT_TYPES, RunEvent, RunLimitReached
from agentic_evalkit.manifest import (
    CallableTargetConfig,
    ManifestDocument,
    dump_manifest,
    load_manifest,
)
from agentic_evalkit.models import (
    DatasetRef,
    EvalRunManifest,
    EvalRunResult,
    EvalSample,
    ExecutionStatus,
    GradeResult,
    GradeStatus,
    NormalizedExecutionResult,
    ResolvedDataset,
    RunHaltReason,
    RunLimitKind,
    RunLimits,
    SampleResult,
)
from agentic_evalkit.runner import RunLimitController

if TYPE_CHECKING:
    from pathlib import Path

_T0 = datetime(2026, 8, 1, 12, 0, 0, tzinfo=UTC)


def _sample_result(
    sample_id: str,
    *,
    cost_usd: float | None = None,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    exec_status: ExecutionStatus = ExecutionStatus.COMPLETED,
    grade_status: GradeStatus | None = GradeStatus.PASS,
) -> SampleResult:
    sample = EvalSample(
        sample_id=sample_id,
        input={"question": sample_id},
        reference="ok",
        source_digest=f"sha256:{sample_id}",
        adapter="fixture@1",
    )
    execution = NormalizedExecutionResult(
        sample_id=sample_id,
        attempt=1,
        output={"answer": "ok"} if exec_status is ExecutionStatus.COMPLETED else None,
        cost_usd=cost_usd,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        status=exec_status,
        started_at=_T0,
        finished_at=_T0,
    )
    grade = (
        GradeResult(
            sample_id=sample_id,
            grader="fixture@1",
            status=grade_status,
            created_at=_T0,
        )
        if grade_status is not None
        else None
    )
    return SampleResult(sample=sample, execution=execution, grade=grade)


class TestRunLimitsModel:
    def test_defaults_are_inactive_and_frozen(self) -> None:
        limits = RunLimits()
        assert not limits.is_active
        with pytest.raises(ValidationError):
            limits.cost_limit_usd = 1.0  # type: ignore[misc]
        with pytest.raises(ValidationError):
            RunLimits(unknown_field=1)  # type: ignore[call-arg]

    def test_valid_limits_round_trip_json(self) -> None:
        limits = RunLimits(
            cost_limit_usd=5.0,
            token_limit=1000,
            time_limit_seconds=60.5,
            fail_on_error=3,
        )
        assert limits.is_active
        assert RunLimits.model_validate_json(limits.model_dump_json()) == limits

        rate_limits = RunLimits(fail_on_error=0.25)
        round_tripped = RunLimits.model_validate_json(rate_limits.model_dump_json())
        assert round_tripped == rate_limits
        assert isinstance(round_tripped.fail_on_error, float)

        full_rate = RunLimits(fail_on_error=1.0)
        rt_full = RunLimits.model_validate_json(full_rate.model_dump_json())
        assert rt_full == full_rate
        assert isinstance(rt_full.fail_on_error, float)

        single_count = RunLimits(fail_on_error=1)
        rt_count = RunLimits.model_validate_json(single_count.model_dump_json())
        assert rt_count == single_count
        assert isinstance(rt_count.fail_on_error, int)

    @pytest.mark.parametrize("bad_value", [0.0, -1.0, math.nan, math.inf, -math.inf, True, False])
    def test_rejects_invalid_cost_and_time_limits(self, bad_value: object) -> None:
        with pytest.raises(ValidationError):
            RunLimits(cost_limit_usd=bad_value)  # type: ignore[arg-type]
        with pytest.raises(ValidationError):
            RunLimits(time_limit_seconds=bad_value)  # type: ignore[arg-type]

    @pytest.mark.parametrize("bad_value", [0, -10, True, False])
    def test_rejects_invalid_token_limit(self, bad_value: object) -> None:
        with pytest.raises(ValidationError):
            RunLimits(token_limit=bad_value)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "bad_value",
        [0, -1, 0.0, -0.5, 1.01, 2.5, math.nan, math.inf, -math.inf, True, False],
    )
    def test_rejects_invalid_fail_on_error(self, bad_value: object) -> None:
        with pytest.raises(ValidationError):
            RunLimits(fail_on_error=bad_value)  # type: ignore[arg-type]

    def test_halt_reason_and_run_result_round_trip(self) -> None:
        halt = RunHaltReason(
            limit_kind=RunLimitKind.COST,
            threshold=5.0,
            observed=5.25,
            skipped_attempts=4,
        )
        run = EvalRunResult(
            run_id="run-1",
            manifest=EvalRunManifest(
                run_name="test",
                dataset_ref=DatasetRef(provider="local", dataset_id="d"),
                adapter="gsm8k@1",
                grader="normalized-exact@1",
                target_name="t",
            ),
            resolved_dataset=ResolvedDataset(dataset_id="d", revision="r1"),
            started_at=_T0,
            finished_at=_T0,
            halt_reason=halt,
        )
        assert EvalRunResult.model_validate_json(run.model_dump_json()) == run

    def test_limits_not_in_eval_run_manifest_or_provenance(self) -> None:
        manifest_fields = set(EvalRunManifest.model_fields)
        provenance = EvalRunManifest.provenance_field_names()
        for name in (
            "limits",
            "cost_limit_usd",
            "token_limit",
            "time_limit_seconds",
            "fail_on_error",
        ):
            assert name not in manifest_fields
            assert name not in provenance


class TestRunLimitEvents:
    def test_run_limit_reached_registered_in_union_and_all_event_types(self) -> None:
        assert RunLimitReached in ALL_EVENT_TYPES
        assert RunLimitReached in typing.get_args(RunEvent)
        assert set(ALL_EVENT_TYPES) == set(typing.get_args(RunEvent))
        assert "RunLimitReached" in events.__all__


class TestManifestLimits:
    def test_load_and_dump_manifest_with_limits(self, tmp_path: Path) -> None:
        manifest = EvalRunManifest(
            run_name="budgeted",
            dataset_ref=DatasetRef(provider="local", dataset_id="fixture.jsonl"),
            adapter="gsm8k@1",
            grader="normalized-exact@1",
            target_name="cli-target",
        )
        doc = ManifestDocument(
            manifest=manifest,
            target=CallableTargetConfig(import_string="agentic_evalkit.examples.zero_target:run"),
            limits=RunLimits(
                cost_limit_usd=2.5,
                token_limit=500,
                time_limit_seconds=30.0,
                fail_on_error=0.5,
            ),
        )
        path = tmp_path / "manifest.yaml"
        path.write_text(dump_manifest(doc), encoding="utf-8")

        loaded = load_manifest(path)
        assert loaded.limits == doc.limits
        assert loaded.manifest == doc.manifest

    def test_invalid_manifest_limits_raises_manifest_validation_error(self, tmp_path: Path) -> None:
        path = tmp_path / "bad_limits.yaml"
        path.write_text(
            "schema_version: '1'\n"
            "run_name: bad-limits\n"
            "dataset:\n"
            "  provider: local\n"
            "  dataset_id: fixture.jsonl\n"
            "adapter: gsm8k@1\n"
            "grader: normalized-exact@1\n"
            "target:\n"
            "  kind: callable\n"
            "  import_string: agentic_evalkit.examples.zero_target:run\n"
            "limits:\n"
            "  cost_limit_usd: -1.0\n",
            encoding="utf-8",
        )
        with pytest.raises(ManifestValidationError):
            load_manifest(path)


class TestRunLimitController:
    def test_missing_cost_and_tokens_warn_once(self) -> None:
        controller = RunLimitController(
            run_id="r1",
            limits=RunLimits(cost_limit_usd=10.0, token_limit=100),
            total_attempts=3,
            started_at=_T0,
            clock=lambda: _T0,
        )
        with pytest.warns(UserWarning) as record:
            assert controller.record_attempt(_sample_result("s1")) is None
            assert controller.record_attempt(_sample_result("s2")) is None
            assert controller.record_attempt(_sample_result("s3")) is None
        messages = [str(w.message) for w in record]
        assert len(messages) == 2
        assert any("cost_usd" in m for m in messages)
        assert any("input_tokens" in m for m in messages)
        assert controller.halt_reason() is None

    def test_cost_limit_trips_once_and_counts_skipped(self) -> None:
        now = _T0
        controller = RunLimitController(
            run_id="r1",
            limits=RunLimits(cost_limit_usd=5.0),
            total_attempts=4,
            started_at=_T0,
            clock=lambda: now,
        )
        assert controller.record_attempt(_sample_result("s1", cost_usd=2.5)) is None
        event = controller.record_attempt(_sample_result("s2", cost_usd=2.5))
        assert event is not None
        assert event.limit_kind is RunLimitKind.COST
        assert event.threshold == 5.0
        assert event.observed == 5.0
        assert controller.is_halted

        # Subsequent completions do not emit a second event.
        assert controller.record_attempt(_sample_result("s3", cost_usd=2.5)) is None
        halted, second_event = controller.check_before_start()
        assert halted is True
        assert second_event is None
        controller.note_skipped()
        reason = controller.halt_reason()
        assert reason == RunHaltReason(
            limit_kind=RunLimitKind.COST,
            threshold=5.0,
            observed=5.0,
            skipped_attempts=1,
        )

    def test_wall_time_checked_before_start(self) -> None:
        current = [_T0]
        controller = RunLimitController(
            run_id="r1",
            limits=RunLimits(time_limit_seconds=10.0),
            total_attempts=3,
            started_at=_T0,
            clock=lambda: current[0],
        )
        assert controller.check_before_start() == (False, None)
        current[0] = _T0 + timedelta(seconds=12.0)
        halted, event = controller.check_before_start()
        assert halted is True
        assert event is not None
        assert event.limit_kind is RunLimitKind.TIME
        assert event.threshold == 10.0
        assert event.observed == 12.0

    def test_task_failures_do_not_trigger_fail_on_error(self) -> None:
        controller = RunLimitController(
            run_id="r1",
            limits=RunLimits(fail_on_error=1),
            total_attempts=3,
            started_at=_T0,
            clock=lambda: _T0,
        )
        assert (
            controller.record_attempt(_sample_result("s1", grade_status=GradeStatus.FAIL)) is None
        )
        assert (
            controller.record_attempt(_sample_result("s2", grade_status=GradeStatus.ABSTAIN))
            is None
        )
        assert not controller.is_halted
        # Grader ERROR does count as an operational error.
        event = controller.record_attempt(_sample_result("s3", grade_status=GradeStatus.ERROR))
        assert event is not None
        assert event.limit_kind is RunLimitKind.ERROR_COUNT
        assert event.observed == 1
