"""The measurement half of the calibration gate (ADR-0024).

``tests/unit/graders/test_judge_calibration_floor.py`` pins down what a
calibration must clear before a judge may gate a release. This module pins
down the other half: that :func:`~agentic_evalkit.graders.measure.measure_calibration`
actually produces such a calibration, from a judge and a set of answers a
human has already labeled.

Every test here uses a stub ``JudgeClient`` -- the protocol is small enough
that one is a few lines -- so the whole path is exercised with no provider,
no network, and no API key, and stays in the default ``-m "not live"`` suite.
The stubs are the point, not a shortcut: a judge that abstains on demand or
raises on the third sample is exactly what a real provider does occasionally
and what the counting rules exist to handle, and a real model could not be
made to do it reliably.
"""

from __future__ import annotations

import asyncio
import time
from datetime import UTC, datetime, timedelta

import pytest

from agentic_evalkit.graders.calibration import (
    PROJECT_MAX_CALIBRATION_AGE_DAYS,
    AuthorityLevel,
    judge_authority,
)
from agentic_evalkit.graders.judge import (
    DEFAULT_MAX_CANDIDATE_OUTPUT_CHARS,
    JudgeGrader,
    JudgeRequest,
    JudgeResponse,
    JudgeResponseStatus,
    prepare_candidate_output_text,
)
from agentic_evalkit.graders.measure import (
    DEFAULT_CALIBRATION_CONCURRENCY,
    DEFAULT_PASS_SCORE_THRESHOLD,
    measure_calibration,
)
from agentic_evalkit.models import (
    CalibrationLabel,
    EvalSample,
    ExecutionStatus,
    GradeStatus,
    LabeledJudgeSample,
    NormalizedExecutionResult,
)
from agentic_evalkit.redaction import DEFAULT_REDACTION_POLICY, RedactionPolicy

_FINGERPRINT = "sha256:stub-judge-v1"
_NOW = datetime(2026, 8, 10, 12, 0, 0, tzinfo=UTC)

#: Enough negatives that a perfect true-negative rate clears its 95% Wilson
#: lower bound against the 0.95 project floor. At a point estimate of 1.0 the
#: bound is n/(n + z^2) with z = 1.96, so it takes 73 samples to reach 0.95 --
#: the 30-sample class minimum is nowhere near sufficient on its own, which is
#: exactly ADR-0020's point. 80 leaves room above the boundary.
_GATING_NEGATIVES = 80
#: The TPR floor of 0.85 needs only 22 by the same formula, so the 30-sample
#: class minimum binds here instead; 40 clears both.
_GATING_POSITIVES = 40


class _StubJudge:
    """A ``JudgeClient`` whose answer to each sample is scripted by ``sample_id``.

    Defaults to scoring 1.0 (a "good" verdict) for any sample it has no
    scripted response for, so a test only has to describe the samples it
    cares about.
    """

    def __init__(
        self,
        responses: dict[str, JudgeResponse] | None = None,
        *,
        fingerprint: str = _FINGERPRINT,
        raises_on: frozenset[str] = frozenset(),
    ) -> None:
        self.fingerprint = fingerprint
        self._responses = responses or {}
        self._raises_on = raises_on
        self.calls: list[JudgeRequest] = []

    async def judge(self, request: JudgeRequest) -> JudgeResponse:
        self.calls.append(request)
        if request.sample_id in self._raises_on:
            raise RuntimeError(f"provider exploded on {request.sample_id}")
        scripted = self._responses.get(request.sample_id)
        if scripted is not None:
            return scripted
        return _response(1.0)


def _response(
    score: float | None,
    *,
    status: JudgeResponseStatus = JudgeResponseStatus.OK,
    parse_ok: bool = True,
    abstained: bool = False,
    fingerprint: str = _FINGERPRINT,
) -> JudgeResponse:
    return JudgeResponse(
        fingerprint=fingerprint,
        verdict="pass" if score is not None and score >= 0.5 else "fail",
        score=score,
        parse_ok=parse_ok,
        abstained=abstained,
        status=status,
    )


def _labeled(sample_id: str, label: CalibrationLabel) -> LabeledJudgeSample:
    return LabeledJudgeSample(
        sample_id=sample_id,
        prompt="what is the answer?",
        candidate_output="the answer is 42",
        label=label,
        reference="42",
    )


def _labeled_set(*, positives: int, negatives: int) -> tuple[LabeledJudgeSample, ...]:
    return tuple(
        [_labeled(f"pos-{i}", CalibrationLabel.GOOD) for i in range(positives)]
        + [_labeled(f"neg-{i}", CalibrationLabel.BAD) for i in range(negatives)]
    )


def _perfect_judge() -> _StubJudge:
    """A judge that is right about every sample in a ``_labeled_set``."""
    return _StubJudge(
        {
            f"neg-{i}": _response(0.0)
            for i in range(max(_GATING_NEGATIVES, _MISCALIBRATED_NEGATIVES))
        }
    )


#: Sample counts for a judge that is measurably bad rather than merely
#: unmeasured: enough negatives to clear the class minimum, so a sub-floor
#: TNR counts as proof rather than noise.
_MISCALIBRATED_NEGATIVES = 100


# --- what the artifact records ---------------------------------------------


async def test_calibrated_at_is_always_set() -> None:
    """The whole reason this function exists rather than a hand-written artifact.

    ``calibrated_at`` is optional on the model, and an artifact without it can
    never gate. A measurement that just happened knows exactly when it
    happened, so it always says so.
    """
    artifact = await measure_calibration(
        _StubJudge(), _labeled_set(positives=1, negatives=0), calibration_id="cal-1"
    )

    assert artifact.calibrated_at is not None
    assert artifact.calibrated_at.tzinfo is not None
    assert artifact.age_failure_reason() is None


async def test_expires_at_is_derived_from_the_project_maximum_age() -> None:
    artifact = await measure_calibration(
        _StubJudge(), _labeled_set(positives=1, negatives=0), calibration_id="cal-1", now=_NOW
    )

    assert artifact.calibrated_at == _NOW
    assert artifact.expires_at == _NOW + timedelta(days=PROJECT_MAX_CALIBRATION_AGE_DAYS)


async def test_judge_fingerprint_is_taken_from_the_judge_not_the_caller() -> None:
    """No parameter exists for it, so an artifact cannot describe another judge."""
    judge = _StubJudge(fingerprint="sha256:some-other-judge")

    artifact = await measure_calibration(
        judge, _labeled_set(positives=1, negatives=0), calibration_id="cal-1"
    )

    assert artifact.judge_fingerprint == judge.fingerprint


async def test_total_labeled_records_the_whole_input_including_non_verdicts() -> None:
    samples = _labeled_set(positives=2, negatives=2)
    judge = _StubJudge({"pos-1": _response(None, abstained=True)}, raises_on=frozenset({"neg-1"}))

    artifact = await measure_calibration(judge, samples, calibration_id="cal-1")

    assert artifact.total_labeled == len(samples)
    assert artifact.abstained_count == 1
    assert artifact.error_count == 1
    # The two counted classes plus the two non-verdicts account for everything.
    assert artifact.positive_count + artifact.negative_count == len(samples) - 2


async def test_the_judge_is_called_once_per_sample() -> None:
    judge = _StubJudge()
    samples = _labeled_set(positives=3, negatives=2)

    await measure_calibration(judge, samples, calibration_id="cal-1")

    assert [call.sample_id for call in judge.calls] == [s.sample_id for s in samples]


async def test_the_judge_receives_the_prompt_output_and_reference() -> None:
    judge = _StubJudge()

    await measure_calibration(
        judge, (_labeled("pos-0", CalibrationLabel.GOOD),), calibration_id="cal-1"
    )

    request = judge.calls[0]
    assert request.prompt == "what is the answer?"
    assert request.candidate_output == "the answer is 42"
    assert request.reference == "42"


async def test_measurement_redacts_secrets_the_way_the_grader_does() -> None:
    """Authority must not be earned on raw text the live grader will rewrite."""
    secret = "sk-" + ("a" * 20)
    sample = LabeledJudgeSample(
        sample_id="pos-0",
        prompt="what is the answer?",
        candidate_output=f"token={secret}",
        label=CalibrationLabel.GOOD,
    )
    judge = _StubJudge()

    await measure_calibration(judge, (sample,), calibration_id="cal-1")

    expected = prepare_candidate_output_text(
        sample.candidate_output,
        redaction_policy=DEFAULT_REDACTION_POLICY,
        max_candidate_output_chars=DEFAULT_MAX_CANDIDATE_OUTPUT_CHARS,
    )
    assert judge.calls[0].candidate_output == expected
    assert secret not in judge.calls[0].candidate_output
    assert "[REDACTED]" in judge.calls[0].candidate_output


async def test_measurement_truncates_long_candidates_the_way_the_grader_does() -> None:
    long_output = "x" * (DEFAULT_MAX_CANDIDATE_OUTPUT_CHARS + 50)
    sample = LabeledJudgeSample(
        sample_id="pos-0",
        prompt="what is the answer?",
        candidate_output=long_output,
        label=CalibrationLabel.GOOD,
    )
    judge = _StubJudge()

    await measure_calibration(judge, (sample,), calibration_id="cal-1")

    expected = prepare_candidate_output_text(
        long_output,
        redaction_policy=DEFAULT_REDACTION_POLICY,
        max_candidate_output_chars=DEFAULT_MAX_CANDIDATE_OUTPUT_CHARS,
    )
    assert judge.calls[0].candidate_output == expected
    assert "truncated" in judge.calls[0].candidate_output


async def test_measurement_honors_an_explicit_redaction_opt_out() -> None:
    secret = "sk-" + ("b" * 20)
    sample = LabeledJudgeSample(
        sample_id="pos-0",
        prompt="q",
        candidate_output=secret,
        label=CalibrationLabel.GOOD,
    )
    judge = _StubJudge()

    await measure_calibration(
        judge,
        (sample,),
        calibration_id="cal-1",
        redaction_policy=RedactionPolicy(),
        max_candidate_output_chars=None,
    )

    assert judge.calls[0].candidate_output == secret


# --- the confusion matrix ---------------------------------------------------


async def test_each_verdict_lands_in_the_right_confusion_matrix_cell() -> None:
    samples = (
        _labeled("tp", CalibrationLabel.GOOD),
        _labeled("fn", CalibrationLabel.GOOD),
        _labeled("tn", CalibrationLabel.BAD),
        _labeled("fp", CalibrationLabel.BAD),
    )
    judge = _StubJudge(
        {
            "tp": _response(1.0),  # said good about a good answer
            "fn": _response(0.0),  # said bad about a good answer
            "tn": _response(0.0),  # said bad about a bad answer
            "fp": _response(1.0),  # said good about a bad answer
        }
    )

    artifact = await measure_calibration(judge, samples, calibration_id="cal-1")

    assert (artifact.true_positive, artifact.false_negative) == (1, 1)
    assert (artifact.true_negative, artifact.false_positive) == (1, 1)


async def test_the_score_threshold_matches_the_graders_pass_bar() -> None:
    """A calibration must measure the decision ``JudgeGrader`` will actually make.

    If the two defaults ever diverged, an artifact would faithfully describe
    a pass/fail rule nobody applies, which is worse than no artifact at all.
    """
    assert JudgeGrader(_StubJudge(), calibration=None, gate=False)._pass_score_threshold == (
        DEFAULT_PASS_SCORE_THRESHOLD
    )


async def test_a_score_exactly_at_the_threshold_counts_as_good() -> None:
    judge = _StubJudge({"pos-0": _response(DEFAULT_PASS_SCORE_THRESHOLD)})

    artifact = await measure_calibration(
        judge, (_labeled("pos-0", CalibrationLabel.GOOD),), calibration_id="cal-1"
    )

    assert artifact.true_positive == 1


async def test_a_custom_score_threshold_is_honored() -> None:
    judge = _StubJudge({"pos-0": _response(0.6)})

    artifact = await measure_calibration(
        judge,
        (_labeled("pos-0", CalibrationLabel.GOOD),),
        calibration_id="cal-1",
        pass_score_threshold=0.9,
    )

    assert (artifact.true_positive, artifact.false_negative) == (0, 1)


# --- non-verdicts stay out of the classes -----------------------------------


@pytest.mark.parametrize(
    ("response", "expected_counter"),
    [
        pytest.param(_response(None, abstained=True), "abstained", id="explicit-abstention"),
        pytest.param(
            _response(None, status=JudgeResponseStatus.REFUSED), "abstained", id="refused"
        ),
        pytest.param(_response(None, status=JudgeResponseStatus.TIMEOUT), "errored", id="timeout"),
        pytest.param(
            _response(None, status=JudgeResponseStatus.RATE_LIMITED), "errored", id="rate-limited"
        ),
        pytest.param(
            _response(None, status=JudgeResponseStatus.ERROR), "errored", id="judge-error"
        ),
        pytest.param(_response(0.9, parse_ok=False), "errored", id="unparseable"),
        pytest.param(_response(None), "errored", id="verdict-with-no-score"),
        pytest.param(
            _response(1.0, fingerprint="sha256:a-different-judge"),
            "errored",
            id="answered-by-another-judge",
        ),
    ],
)
async def test_a_non_verdict_is_counted_on_its_own_and_never_as_a_class(
    response: JudgeResponse, expected_counter: str
) -> None:
    """A judge must not be able to improve its measured accuracy by not answering.

    Every case here produced no usable verdict. Folding any of them into a
    class would either credit the judge for a question it dodged or blame it
    for one it never saw.
    """
    samples = (_labeled("s0", CalibrationLabel.GOOD),)

    artifact = await measure_calibration(
        _StubJudge({"s0": response}), samples, calibration_id="cal-1"
    )

    assert (artifact.abstained_count, artifact.error_count) == (
        (1, 0) if expected_counter == "abstained" else (0, 1)
    )
    assert artifact.positive_count == 0
    assert artifact.negative_count == 0


async def test_one_erroring_sample_does_not_abort_the_measurement() -> None:
    """Per-sample isolation, the same rule the runner and JudgeGrader follow."""
    samples = _labeled_set(positives=3, negatives=0)
    judge = _StubJudge(raises_on=frozenset({"pos-1"}))

    artifact = await measure_calibration(judge, samples, calibration_id="cal-1")

    assert artifact.error_count == 1
    assert artifact.true_positive == 2
    assert len(judge.calls) == 3


async def test_cancellation_is_not_swallowed() -> None:
    """``CancelledError`` is not an ``Exception``, so cancelling really cancels."""

    class _CancellingJudge:
        fingerprint = _FINGERPRINT

        async def judge(self, request: JudgeRequest) -> JudgeResponse:
            raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await measure_calibration(
            _CancellingJudge(),
            (_labeled("s0", CalibrationLabel.GOOD),),
            calibration_id="cal-1",
        )


async def test_an_empty_labeled_set_produces_an_artifact_rather_than_an_error() -> None:
    """Emit, do not refuse (ADR-0024) -- the artifact then reports its own emptiness."""
    artifact = await measure_calibration(_StubJudge(), (), calibration_id="cal-1")

    assert artifact.total_labeled == 0
    assert judge_authority(artifact).level is AuthorityLevel.ADVISORY


# --- what the resulting artifact entitles the judge to ----------------------


async def test_a_thin_labeled_set_is_advisory_and_names_the_shortfall() -> None:
    artifact = await measure_calibration(
        _perfect_judge(), _labeled_set(positives=12, negatives=12), calibration_id="cal-thin"
    )

    authority = judge_authority(artifact, judge_fingerprint=_FINGERPRINT)

    assert authority.level is AuthorityLevel.ADVISORY
    assert authority.reason is not None
    assert "12 held-out positive samples" in authority.reason
    assert "minimum of 30" in authority.reason


async def test_a_measurably_bad_judge_is_unavailable_not_advisory() -> None:
    """Proof of a bad judge and absence of proof are different facts (D-1).

    This judge answered plenty of questions -- well past the class minimum,
    so the numbers are not noise -- and got a lot of them wrong. That is
    evidence, and it says the judge is unreliable.
    """
    samples = _labeled_set(positives=40, negatives=_MISCALIBRATED_NEGATIVES)
    # Right about every good answer, but calls a third of the bad ones good:
    # a TNR near 0.67, far below the 0.95 floor.
    judge = _StubJudge(
        {f"neg-{i}": _response(0.0 if i % 3 else 1.0) for i in range(_MISCALIBRATED_NEGATIVES)}
    )

    artifact = await measure_calibration(judge, samples, calibration_id="cal-bad")
    authority = judge_authority(artifact, judge_fingerprint=_FINGERPRINT)

    assert authority.level is AuthorityLevel.UNAVAILABLE
    assert authority.reason is not None
    assert "below the project minimum" in authority.reason


async def test_a_fully_measured_judge_earns_gating_authority() -> None:
    artifact = await measure_calibration(
        _perfect_judge(),
        _labeled_set(positives=_GATING_POSITIVES, negatives=_GATING_NEGATIVES),
        calibration_id="cal-good",
    )

    authority = judge_authority(artifact, judge_fingerprint=_FINGERPRINT)

    assert authority.level is AuthorityLevel.GATING
    assert authority.reason is None
    assert artifact.usability_failure_reason() is None
    assert artifact.abstained_count == 0
    assert artifact.error_count == 0


async def test_selective_non_verdicts_cannot_earn_gating_authority() -> None:
    """A judge that only answers the easy rows must not clear the gate.

    Pad a floor-clearing answered set with enough abstentions that the
    non-verdict rate exceeds the project maximum; the matrix on the answered
    rows stays perfect, and the coverage check is what blocks GATING.
    """
    answered = _labeled_set(positives=_GATING_POSITIVES, negatives=_GATING_NEGATIVES)
    # 120 answered + 20 abstentions => ~14% non-verdict, above the 5% max.
    abstaining = tuple(_labeled(f"hard-{i}", CalibrationLabel.BAD) for i in range(20))
    samples = answered + abstaining
    responses = {f"neg-{i}": _response(0.0) for i in range(_GATING_NEGATIVES)} | {
        f"hard-{i}": _response(None, abstained=True) for i in range(20)
    }
    judge = _StubJudge(responses)

    artifact = await measure_calibration(judge, samples, calibration_id="cal-selective")
    authority = judge_authority(artifact, judge_fingerprint=_FINGERPRINT)

    assert artifact.true_positive == _GATING_POSITIVES
    assert artifact.true_negative == _GATING_NEGATIVES
    assert artifact.abstained_count == 20
    assert authority.level is AuthorityLevel.ADVISORY
    assert authority.reason is not None
    assert "non-verdict rate" in authority.reason


async def test_a_measured_artifact_lets_a_judge_actually_hold_hard_gate() -> None:
    """The end of the whole chain, and the thing no input could produce before.

    Everything above tests the measurement; this tests that what it measured
    is accepted by the gate it was measured for -- the artifact goes straight
    into ``JudgeGrader`` and a passing sample comes back able to block a
    release.
    """
    artifact = await measure_calibration(
        _perfect_judge(),
        _labeled_set(positives=_GATING_POSITIVES, negatives=_GATING_NEGATIVES),
        calibration_id="cal-good",
    )
    grader = JudgeGrader(_StubJudge(), calibration=artifact, gate=True)
    sample = EvalSample(
        sample_id="s1",
        input={"question": "what is the answer?"},
        reference="42",
        source_digest="sha256:abc",
        adapter="manual@1",
    )
    execution = NormalizedExecutionResult(
        sample_id="s1",
        attempt=1,
        output={"answer": "the answer is 42"},
        status=ExecutionStatus.COMPLETED,
        started_at=_NOW,
        finished_at=_NOW,
    )

    result = await grader.grade(sample, execution)

    assert result.status is GradeStatus.PASS
    assert result.hard_gate is True
    assert result.judge_calibration_ref == "cal-good"


async def test_a_measured_artifact_cannot_gate_a_different_judge() -> None:
    """The fingerprint is recorded from the judge, so swapping judges is caught."""
    artifact = await measure_calibration(
        _perfect_judge(),
        _labeled_set(positives=_GATING_POSITIVES, negatives=_GATING_NEGATIVES),
        calibration_id="cal-good",
    )

    authority = judge_authority(artifact, judge_fingerprint="sha256:a-different-judge")

    assert authority.level is AuthorityLevel.ADVISORY
    assert authority.reason is not None
    assert "does not match live judge fingerprint" in authority.reason


# --- bounded concurrency ----------------------------------------------------


@pytest.mark.parametrize("bad_concurrency", [0, -1, -10])
async def test_measure_calibration_rejects_non_positive_concurrency(bad_concurrency: int) -> None:
    with pytest.raises(ValueError, match="concurrency must be >= 1"):
        await measure_calibration(
            _StubJudge(),
            _labeled_set(positives=1, negatives=0),
            calibration_id="cal-bad-concurrency",
            concurrency=bad_concurrency,
        )


async def test_measure_calibration_rejects_non_positive_concurrency_on_empty_samples() -> None:
    with pytest.raises(ValueError, match="concurrency must be >= 1"):
        await measure_calibration(
            _StubJudge(),
            (),
            calibration_id="cal-empty-bad-concurrency",
            concurrency=0,
        )


async def test_concurrency_caps_active_in_flight_judge_calls() -> None:
    """In-flight calls must stay at or below ``concurrency`` while still overlapping."""
    in_flight = 0
    max_in_flight = 0
    limit = 3

    class _TrackingJudge:
        fingerprint = _FINGERPRINT

        async def judge(self, request: JudgeRequest) -> JudgeResponse:
            nonlocal in_flight, max_in_flight
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            try:
                await asyncio.sleep(0.01)
                return _response(1.0)
            finally:
                in_flight -= 1

    samples = _labeled_set(positives=12, negatives=0)
    artifact = await measure_calibration(
        _TrackingJudge(),
        samples,
        calibration_id="cal-bounded",
        concurrency=limit,
    )

    assert artifact.true_positive == 12
    assert 1 < max_in_flight <= limit


async def test_out_of_order_completion_matches_sequential_counts() -> None:
    """Finishing later samples before earlier ones must yield identical counts."""
    samples = (
        _labeled("tp-0", CalibrationLabel.GOOD),
        _labeled("fn-0", CalibrationLabel.GOOD),
        _labeled("tn-0", CalibrationLabel.BAD),
        _labeled("fp-0", CalibrationLabel.BAD),
        _labeled("abs-0", CalibrationLabel.GOOD),
        _labeled("err-0", CalibrationLabel.BAD),
        _labeled("tp-1", CalibrationLabel.GOOD),
        _labeled("tn-1", CalibrationLabel.BAD),
    )
    delays = {sample.sample_id: 0.005 * (len(samples) - i) for i, sample in enumerate(samples)}
    responses = {
        "tp-0": _response(1.0),
        "fn-0": _response(0.0),
        "tn-0": _response(0.0),
        "fp-0": _response(1.0),
        "abs-0": _response(None, abstained=True),
        "tp-1": _response(0.9),
        "tn-1": _response(0.1),
    }

    class _OutOfOrderJudge:
        fingerprint = _FINGERPRINT

        async def judge(self, request: JudgeRequest) -> JudgeResponse:
            await asyncio.sleep(delays[request.sample_id])
            if request.sample_id == "err-0":
                raise RuntimeError("transient error")
            return responses[request.sample_id]

    sequential = await measure_calibration(
        _OutOfOrderJudge(), samples, calibration_id="cal-order", now=_NOW, concurrency=1
    )
    concurrent = await measure_calibration(
        _OutOfOrderJudge(), samples, calibration_id="cal-order", now=_NOW, concurrency=4
    )

    assert concurrent == sequential
    assert (concurrent.true_positive, concurrent.false_negative) == (2, 1)
    assert (concurrent.true_negative, concurrent.false_positive) == (2, 1)
    assert (concurrent.abstained_count, concurrent.error_count) == (1, 1)


async def test_child_cancellation_cancels_unfinished_siblings_cleanly() -> None:
    """When one judge call raises ``CancelledError``, sibling tasks are cancelled and awaited."""
    sibling_started = asyncio.Event()
    sibling_cancelled = False

    class _SiblingCancellingJudge:
        fingerprint = _FINGERPRINT

        async def judge(self, request: JudgeRequest) -> JudgeResponse:
            nonlocal sibling_cancelled
            if request.sample_id == "pos-0":
                sibling_started.set()
                try:
                    await asyncio.Future()
                except asyncio.CancelledError:
                    sibling_cancelled = True
                    raise
            await sibling_started.wait()
            raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await measure_calibration(
            _SiblingCancellingJudge(),
            _labeled_set(positives=3, negatives=0),
            calibration_id="cal-cancel-sibling",
            concurrency=3,
        )

    assert sibling_cancelled is True


async def test_external_cancellation_cancels_in_flight_judge_tasks() -> None:
    """Cancelling the outer measurement task cancels all in-flight judge calls."""
    started = 0
    cancelled = 0
    all_started = asyncio.Event()

    class _BlockingJudge:
        fingerprint = _FINGERPRINT

        async def judge(self, request: JudgeRequest) -> JudgeResponse:
            nonlocal started, cancelled
            started += 1
            if started == 3:
                all_started.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                cancelled += 1
                raise

    task = asyncio.create_task(
        measure_calibration(
            _BlockingJudge(),
            _labeled_set(positives=5, negatives=0),
            calibration_id="cal-cancel-external",
            concurrency=3,
        )
    )
    await all_started.wait()
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert cancelled == 3


async def test_concurrent_calibration_is_faster_than_sequential() -> None:
    """Timing regression: ``concurrency=8`` must finish faster than ``concurrency=1``."""
    delay_seconds = 0.02
    samples = _labeled_set(positives=16, negatives=0)

    class _DelayedJudge:
        fingerprint = _FINGERPRINT

        async def judge(self, request: JudgeRequest) -> JudgeResponse:
            await asyncio.sleep(delay_seconds)
            return _response(1.0)

    start_seq = time.perf_counter()
    seq_artifact = await measure_calibration(
        _DelayedJudge(), samples, calibration_id="cal-seq", concurrency=1
    )
    seq_elapsed = time.perf_counter() - start_seq

    start_conc = time.perf_counter()
    conc_artifact = await measure_calibration(
        _DelayedJudge(),
        samples,
        calibration_id="cal-conc",
        concurrency=DEFAULT_CALIBRATION_CONCURRENCY,
    )
    conc_elapsed = time.perf_counter() - start_conc

    assert seq_artifact.true_positive == len(samples)
    assert conc_artifact.true_positive == len(samples)
    assert conc_elapsed < seq_elapsed / 2
