"""The shared McNemar p-value stays finite for large studies."""

from __future__ import annotations

import pytest

from agentic_evalkit.stats.paired import mcnemar_exact_p


@pytest.mark.parametrize(("left_only", "right_only"), [(600, 600), (500, 700)])
def test_mcnemar_handles_more_than_1023_discordant_pairs(left_only: int, right_only: int) -> None:
    # The study comparison used float powers of two and raised OverflowError
    # once a study had 1023 or more discordant instances.
    p_value = mcnemar_exact_p(left_only, right_only)
    assert 0.0 < p_value <= 1.0
