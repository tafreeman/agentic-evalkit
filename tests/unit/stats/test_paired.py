"""Known-answer and large-study tests for the shared paired statistics."""

from __future__ import annotations

import pytest

from agentic_evalkit.stats.paired import bootstrap_interval, mcnemar_exact_p


@pytest.mark.parametrize(
    ("left_only", "right_only", "expected"),
    [
        # 2 * (C(9,0) + C(9,1)) / 2**9 = 20/512
        (1, 8, 0.0390625),
        (8, 1, 0.0390625),
        # 2 * C(5,0) / 2**5: every discordant pair favors one side
        (0, 5, 0.0625),
        # Twice the tail exceeds 1 for an even split, so it is capped
        (5, 5, 1.0),
        (0, 0, 1.0),
    ],
)
def test_mcnemar_matches_hand_computed_p_values(
    left_only: int, right_only: int, expected: float
) -> None:
    # Every expected value is a dyadic rational, so exact equality is safe.
    assert mcnemar_exact_p(left_only, right_only) == expected


def test_bootstrap_interval_matches_exact_binomial_quantiles() -> None:
    # With 30 ones in 100 deltas, a resample's sum is Binomial(100, 0.3), so
    # the true 2.5% and 97.5% points of the resampled mean are 0.21 and 0.39,
    # worked out from the binomial CDF rather than from this code. The CDF
    # clears both cut-offs by over 0.0035, about seven standard errors at this
    # iteration count, so the result does not depend on the seed.
    deltas = [1.0] * 30 + [0.0] * 70
    assert bootstrap_interval(deltas, seed=7, iterations=100_000) == [0.21, 0.39]


@pytest.mark.parametrize(("left_only", "right_only"), [(600, 600), (500, 700)])
def test_mcnemar_handles_more_than_1023_discordant_pairs(left_only: int, right_only: int) -> None:
    # The study comparison used float powers of two and raised OverflowError
    # once a study had 1023 or more discordant instances.
    p_value = mcnemar_exact_p(left_only, right_only)
    assert 0.0 < p_value <= 1.0
