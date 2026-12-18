"""Paired-comparison machinery shared by experiment and study comparisons.

``stats.experiment.compare_experiment_arms`` and
``stats.study_compare.compare_study_runs`` both pair two runs instance by
instance and report an exact McNemar p-value and a seeded bootstrap interval
(ADR-0008). They differ in what counts as a good outcome and in what they
report, so only the pairing and the statistics live here.
"""

from __future__ import annotations

import math
import random
from typing import TYPE_CHECKING

from agentic_evalkit.errors import IncompatibleRuns

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from agentic_evalkit.models.runs import EvalRunResult, SampleResult

__all__ = [
    "ARM_IDENTITY_FIELDS",
    "bootstrap_interval",
    "index_run",
    "manifests_match",
    "mcnemar_exact_p",
    "paired_attempts",
]

#: Manifest fields two arms may differ in: the target's label and fingerprint
#: and the run's display name. Everything else must match.
ARM_IDENTITY_FIELDS: frozenset[str] = frozenset({"run_name", "target_name", "target_fingerprint"})

AttemptPair = tuple["SampleResult | None", "SampleResult | None"]


def mcnemar_exact_p(left_only: int, right_only: int) -> float:
    """Exact two-sided McNemar p-value on discordant paired outcomes.

    Integer arithmetic keeps the tail exact for any number of discordant
    pairs; with none, the p-value is 1.0.
    """
    discordant = left_only + right_only
    tail = sum(math.comb(discordant, k) for k in range(min(left_only, right_only) + 1))
    return min(1.0, float(2 * tail / 2**discordant))


def bootstrap_interval(deltas: Sequence[float], *, seed: int, iterations: int) -> list[float]:
    """Seeded paired-bootstrap 95% interval for the mean of ``deltas``.

    The draw order and the percentile indexes are fixed, so a given seed
    and input always give the same interval.
    """
    rng = random.Random(seed)  # noqa: S311 - reproducible statistical resampling
    n = len(deltas)
    boot = sorted(sum(rng.choices(deltas, k=n)) / n for _ in range(iterations))
    return [boot[max(0, int(0.025 * iterations) - 1)], boot[int(0.975 * iterations) - 1]]


def index_run(run: EvalRunResult) -> dict[tuple[str, int], SampleResult]:
    """Index a run by ``(sample_id, attempt)``; duplicates are never comparable."""
    index = {(row.sample.sample_id, row.execution.attempt): row for row in run.samples}
    if len(index) != len(run.samples):
        raise IncompatibleRuns(message="duplicate sample-attempt pairs within one arm")
    return index


def manifests_match(left: EvalRunResult, right: EvalRunResult) -> bool:
    """Whether two runs' manifests agree on everything but the arm identity."""
    excluded = set(ARM_IDENTITY_FIELDS)
    return left.manifest.model_dump(exclude=excluded) == right.manifest.model_dump(exclude=excluded)


def paired_attempts(
    left: dict[tuple[str, int], SampleResult],
    right: dict[tuple[str, int], SampleResult],
    attempts: int,
) -> Iterator[tuple[str, list[AttemptPair]]]:
    """Yield each sample id with its attempts paired across the two indexes.

    Sample ids come in sorted order. A missing attempt on either side is
    ``None``, so the caller decides whether the instance is excluded.
    """
    for identifier in sorted({key[0] for key in left} | {key[0] for key in right}):
        yield (
            identifier,
            [
                (left.get((identifier, attempt)), right.get((identifier, attempt)))
                for attempt in range(1, attempts + 1)
            ],
        )
