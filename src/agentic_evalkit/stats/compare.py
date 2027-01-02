"""Checking whether two runs are safe to compare, and comparing them with a
paired bootstrap (design §10, ADR-0008, ADR-0015).

"Provenance" here means all the facts about exactly what was run and how:
which dataset revision and split, which adapter, which grader, which
target (system under test) and which exact build ("fingerprint") of it,
what sampling settings were used, and so on. Two runs are only safe to
compare if all of that matches -- otherwise you might be comparing, say, a
harder dataset split against an easier one, and mistaking the difference
in difficulty for a real improvement. So if any of that provenance
doesn't line up, the comparison must fail loudly with an explanation,
rather than silently reporting a difference ("delta") that's actually
misleading (design §10).

``compare_runs`` checks every provenance field listed in Task 12 Step 6
(dataset ID/revision/config/split, adapter, grader, target policy, target
fingerprint, sampling temperature/seed policy, attempt count), plus the
environment and code fingerprints that :mod:`agentic_evalkit.provenance`
computes (ADR-0015) -- a "fingerprint" here is just a hash or identifier
that uniquely marks one exact version of something (e.g. one exact build
of the code, or one exact version of the target system). If anything
doesn't match, it raises :class:`~agentic_evalkit.errors.IncompatibleRuns`
listing *every* mismatch it finds, not just the first one it happens to
hit. A target identified by name but with no pinned/recorded fingerprint
(``None``) is never treated as if it matches a pinned fingerprint on the
other run -- "we don't know what exact version this was" must never
silently pass as "these two match."

A caller who knowingly compares runs captured under different Python
interpreters, operating systems, or ``agentic-evalkit`` builds may pass
``allow_cross_environment=True`` to waive *only* a mismatch in
``environment_fingerprint`` and/or ``code_fingerprint`` -- and even then,
which field(s) got waived is recorded on
:attr:`ComparisonResult.waived_provenance_fields` rather than silently
swept under the rug (ADR-0015). No other provenance field can ever be
waived through this flag.

Once two runs are confirmed compatible, this "pairs up" their individual
results by matching ``(sample_id, attempt)`` -- i.e. it lines up each run's
result for "question 5, attempt 2" with the other run's result for that
same question and attempt, and compares only those matched pairs. If one
side is missing an attempt the other has, that pair is simply left out of
the comparison rather than counted as a failure. When a question has several
paired attempts (``attempts > 1``) those attempts are correlated, so the
bootstrap resamples whole ``sample_id``s and recomputes the pooled mean
(drawn deltas over drawn attempts) for each draw -- a cluster bootstrap on
the same estimand as ``estimate`` (ADR-0016 addendum). With one attempt per
question it resamples the individual deltas exactly as before. With only one
question (several attempts) there is no between-question variation to
resample, so it falls back to the attempt-level bootstrap, which understates
the uncertainty; treat that interval as optimistic. If there turn out to be
*zero* matching pairs at all, there's nothing to compute a difference
from, so ``compare_runs`` raises
:class:`~agentic_evalkit.errors.IncompatibleRuns` rather than reporting a
confident-looking "zero difference."

Otherwise, it computes the observed difference in paired success rates
(the "delta") and then estimates a 95% confidence interval around that
delta using a technique called "bootstrapping": we repeatedly draw random
samples, *with replacement*, from the paired results we already have, and
recompute the delta each time. Doing this many times shows us how much the
delta would plausibly wobble if we'd happened to run a slightly different
-- but similarly sized -- set of paired comparisons, and that spread
becomes our confidence interval. This uses a local ``random.Random(seed)``
instance (not shared global randomness), so that using the same seed
always reproduces the exact same sequence of random draws and therefore
the exact same result (ADR-0008: the bootstrap is seeded and
deterministic, i.e. reproducible).
"""

from __future__ import annotations

import random
from enum import StrEnum
from typing import TYPE_CHECKING

from agentic_evalkit.errors import IncompatibleRuns
from agentic_evalkit.models.base import FrozenModel
from agentic_evalkit.models.grades import GradeStatus

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from agentic_evalkit.models.datasets import ResolvedDataset
    from agentic_evalkit.models.runs import EvalRunManifest, EvalRunResult, SampleResult

__all__ = [
    "DATASET_IDENTITY_FIELDS_CHECKED",
    "PROVENANCE_FIELDS_CHECKED",
    "WAIVABLE_SNAPSHOT_KEYS",
    "ComparisonResult",
    "DiffTransition",
    "RunDiffSummary",
    "SampleDiffEntry",
    "build_sample_diffs",
    "comparability_snapshot",
    "compare_runs",
]

#: The manifest provenance checks that ``_describe_mismatches`` actually
#: performs, one row per field, as ``(declared field name, human-readable
#: label, function to read the value off a manifest, whether it's
#: waivable)``.
#:
#: This table is the single source of truth: :data:`PROVENANCE_FIELDS_CHECKED`
#: and :data:`_WAIVABLE_UNDER_CROSS_ENVIRONMENT` below are both computed
#: from these rows, rather than being separately hand-maintained lists that
#: could quietly drift out of sync with what the checks actually do. A test
#: (``tests/contract/test_provenance_drift.py``) compares this table
#: against :meth:`EvalRunManifest.provenance_field_names` and against the
#: set of fields ADR-0015 actually approved as waivable -- so if a field
#: gets added as provenance but someone forgets to add a row here (or the
#: reverse), or a row here is marked waivable beyond what ADR-0015 allows,
#: that test fails CI (tracked as R-004 P0).
_PROVENANCE_CHECKS: tuple[tuple[str, str, Callable[[EvalRunManifest], object], bool], ...] = (
    ("adapter", "adapter", lambda m: m.adapter, False),
    ("grader", "grader", lambda m: m.grader, False),
    ("target_name", "target name", lambda m: m.target_name, False),
    (
        "target_fingerprint_policy",
        "target fingerprint policy",
        lambda m: m.target_fingerprint_policy,
        False,
    ),
    ("target_fingerprint", "target fingerprint", lambda m: m.target_fingerprint, False),
    ("sampling.temperature", "sampling temperature", lambda m: m.sampling.temperature, False),
    ("sampling.seed", "sampling seed", lambda m: m.sampling.seed, False),
    ("attempts", "attempt count", lambda m: m.attempts, False),
    (
        "environment_fingerprint",
        "environment fingerprint",
        lambda m: m.environment_fingerprint,
        True,
    ),
    ("code_fingerprint", "code fingerprint", lambda m: m.code_fingerprint, True),
)

#: Derived from :data:`_PROVENANCE_CHECKS` row names -- see the table's note.
PROVENANCE_FIELDS_CHECKED: frozenset[str] = frozenset(name for name, _, _, _ in _PROVENANCE_CHECKS)

#: The *resolved* dataset identity checks ``_describe_mismatches`` performs,
#: in the same ``(declared field name, human-readable label, reader)`` shape
#: as :data:`_PROVENANCE_CHECKS` above -- minus the waivable column, because
#: none of these is waivable under any flag. These four sit apart from the
#: manifest table for a real reason: they are read off
#: :class:`~agentic_evalkit.models.datasets.ResolvedDataset` (the dataset a
#: run actually drew from) rather than off the manifest, so they can never
#: join :meth:`EvalRunManifest.provenance_field_names`, whose contract is
#: specifically about manifest fields (``tests/contract/test_provenance_drift.py``
#: pins that set exactly). Keeping them in a table anyway means
#: :func:`comparability_snapshot` can export every value ``compare_runs``
#: compares without a second hand-maintained list drifting away from the
#: comparisons that actually run.
_DATASET_CHECKS: tuple[tuple[str, str, Callable[[ResolvedDataset], object]], ...] = (
    ("dataset_id", "dataset id", lambda d: d.dataset_id),
    ("revision", "dataset revision", lambda d: d.revision),
    ("config", "dataset config", lambda d: d.config),
    ("split", "dataset split", lambda d: d.split),
)

#: Derived from :data:`_DATASET_CHECKS` row names, mirroring how
#: :data:`PROVENANCE_FIELDS_CHECKED` is derived from its own table.
DATASET_IDENTITY_FIELDS_CHECKED: frozenset[str] = frozenset(name for name, _, _ in _DATASET_CHECKS)

#: The waivable field names as :func:`comparability_snapshot` keys them, so a
#: consumer of that snapshot can tell which entries ``compare_runs`` would
#: forgive under ``allow_cross_environment``. Derived from the same table as
#: everything else here: an exporter or a pre-check that hardcoded these two
#: names would silently stop matching the day ADR-0015's waiver set changed.
WAIVABLE_SNAPSHOT_KEYS: frozenset[str] = frozenset(
    f"manifest.{name}" for name, _, _, waivable in _PROVENANCE_CHECKS if waivable
)

#: The only provenance fields that ``compare_runs(...,
#: allow_cross_environment=True)`` is allowed to waive on a mismatch
#: (ADR-0015). This is computed from the table's "waivable" column above,
#: so it's automatically a subset of :data:`PROVENANCE_FIELDS_CHECKED`.
#: These are the exact declared field names (matching
#: :data:`_PROVENANCE_CHECKS` rows), never the human-readable labels, so
#: that :attr:`ComparisonResult.waived_provenance_fields` can reuse them
#: as-is. ``tests/contract/test_provenance_drift.py`` locks this set down
#: to exactly the two fields ADR-0015 approved.
_WAIVABLE_UNDER_CROSS_ENVIRONMENT: frozenset[str] = frozenset(
    name for name, _, _, waivable in _PROVENANCE_CHECKS if waivable
)

_MIN_BOOTSTRAP_SAMPLES = 100
_MAX_BOOTSTRAP_SAMPLES = 10_000
_DEFAULT_BOOTSTRAP_SAMPLES = 1000
_LOWER_PERCENTILE = 2.5
_UPPER_PERCENTILE = 97.5


class ComparisonResult(FrozenModel):
    """The result of comparing two compatible runs: the observed difference
    in their paired success rates, plus a bootstrap confidence interval
    around it.

    ``estimate`` is the observed difference in success rate between the
    two runs (``right_pass_rate - left_pass_rate``), computed only over
    the paired subset of matching observations.
    ``lower_percentile``/``upper_percentile`` are the 2.5th and 97.5th
    percentiles of the bootstrap's resampled distribution of that
    difference -- together they form the 95% confidence interval: the
    range the true difference plausibly falls within, given the limited
    data we have (see the module docstring above for what "bootstrap"
    means here).
    """

    estimate: float
    lower_percentile: float
    upper_percentile: float
    paired_count: int
    """How many paired ``(sample_id, attempt)`` observations the difference
    and the bootstrap were computed over. When ``attempts > 1`` (each
    question attempted more than once), this can be larger than
    ``sample_count``, since one distinct sample can contribute up to one
    paired observation per attempt."""
    sample_count: int
    """How many *distinct* ``sample_id`` values are represented in
    ``paired_count``, regardless of how many attempts each one
    contributed. Unlike ``paired_count``, this is never multiplied up by
    the attempt count."""
    seed: int
    left_only_count: int = 0
    """How many ``(sample_id, attempt)`` observations exist only in the left
    run and were left out of the comparison because the right run has no
    match for them. Nonzero means the estimate covers a subset of the left
    run, which the caller should know before trusting it. Additive and
    optional, like ``waived_provenance_fields``."""
    right_only_count: int = 0
    """The same count for observations that exist only in the right run."""
    waived_provenance_fields: tuple[str, ...] = ()
    """Which provenance field names, if any, were waived because the
    caller passed ``allow_cross_environment=True`` (e.g.
    ``("environment_fingerprint",)``), listed in :data:`_PROVENANCE_CHECKS`
    order. Empty when nothing actually differed, or when the flag was
    never set. This field is additive and optional, keeping the wire
    format at ``schema_version = "1"`` (ADR-0002); see ADR-0015 for the
    policy that allows waiving these two fields."""


class DiffTransition(StrEnum):
    """Per-sample pass/fail transition classification between a baseline and candidate run."""

    REGRESSION = "regression"
    IMPROVEMENT = "improvement"
    UNCHANGED = "unchanged"
    LEFT_ONLY = "left_only"
    RIGHT_ONLY = "right_only"


class SampleDiffEntry(FrozenModel):
    """Per-``(sample_id, attempt)`` comparison summary between baseline and candidate runs."""

    sample_id: str
    attempt: int
    transition: DiffTransition
    left_outcome: str | None = None
    right_outcome: str | None = None
    left_score: float | None = None
    right_score: float | None = None
    score_delta: float | None = None
    latency_delta_ms: float | None = None
    cost_delta_usd: float | None = None


class RunDiffSummary(FrozenModel):
    """Per-sample diff breakdown paired by ``(sample_id, attempt)`` across two runs."""

    entries: tuple[SampleDiffEntry, ...]
    regressions: int
    improvements: int
    unchanged: int
    left_only: int
    right_only: int

    @property
    def unpaired(self) -> int:
        """Total observations present in only one of the two runs."""
        return self.left_only + self.right_only


def _describe_mismatches(
    left: EvalRunResult, right: EvalRunResult, *, allow_cross_environment: bool = False
) -> tuple[list[str], list[str]]:
    """Return a pair: (mismatch descriptions that still block the
    comparison, names of fields that were waived instead).

    This compares the *resolved* dataset identity -- i.e. the actual,
    already-looked-up dataset each run drew from (design §10: "dataset
    revision, split, adapter, harness, grader, target policy, and sampling
    policy") -- rather than the original request that asked for a dataset
    (a ``DatasetRef``), since it's the resolved, actual dataset that's
    immutable and comparable, not the request that produced it. ``adapter``
    also stands in for what the design doc calls the "harness" (design
    §7): there's no separate ``harness`` field on ``EvalRunManifest``, so
    ``adapter`` is used for that identity too.

    "Target policy" covers two things together: the declared
    ``target_fingerprint_policy`` (the *rule* for how the target's version
    should be pinned down) and the actual ``target_fingerprint`` each run
    recorded (the *specific version* that rule resolved to). Two runs can
    share the same ``target_name`` and the same policy, and still have
    provably run against different underlying targets -- so the
    fingerprints themselves have to match too, not just the name and
    policy. And if one run has no recorded fingerprint at all (``None``)
    while the other has a specific one pinned down, that counts as a
    mismatch, not something to silently let pass -- "we don't know what
    version this was" must never be treated as equal to "we've verified
    exactly what version this was."

    ``allow_cross_environment`` (ADR-0015) narrows which mismatches are
    allowed to block the comparison: when it's set, a field listed in
    :data:`_WAIVABLE_UNDER_CROSS_ENVIRONMENT` that differs gets added to
    the returned ``waived`` list instead of ``mismatches`` -- using its
    declared field name, not the human-readable label. Every other field
    -- both the dataset-identity checks above and the other eight rows in
    :data:`_PROVENANCE_CHECKS` -- always blocks the comparison regardless
    of this flag.
    """
    mismatches: list[str] = []
    waived: list[str] = []
    left_dataset, right_dataset = left.resolved_dataset, right.resolved_dataset
    left_manifest, right_manifest = left.manifest, right.manifest

    # The resolved-dataset identity checks loop over _DATASET_CHECKS for the
    # same reason the manifest checks below loop over _PROVENANCE_CHECKS: so
    # the set of comparisons that actually run is the only place the field
    # list lives. The message wording ("dataset id differs: ...") is
    # unchanged from when these four were written out one by one.
    for _name, label, read_dataset in _DATASET_CHECKS:
        left_value, right_value = read_dataset(left_dataset), read_dataset(right_dataset)
        if left_value != right_value:
            mismatches.append(f"{label} differs: {left_value!r} != {right_value!r}")
    # The manifest-provenance fields are compared by looping over the
    # checks table below, so the set of "fields we checked" is always
    # derived from the comparisons that actually ran (see
    # _PROVENANCE_CHECKS) -- the R-004 drift-detecting test depends on
    # this being true.
    for name, label, get_value, waivable in _PROVENANCE_CHECKS:
        left_value, right_value = get_value(left_manifest), get_value(right_manifest)
        if left_value == right_value:
            continue
        if allow_cross_environment and waivable:
            waived.append(name)
        else:
            mismatches.append(f"{label} differs: {left_value!r} != {right_value!r}")
    return mismatches, waived


def comparability_snapshot(run: EvalRunResult) -> dict[str, str]:
    """Every value ``compare_runs`` compares, rendered as text for export elsewhere.

    Returned keys are ``"dataset.<field>"`` for the resolved-dataset identity
    checks and ``"manifest.<field>"`` for the manifest provenance checks --
    both read straight off :data:`_DATASET_CHECKS` and
    :data:`_PROVENANCE_CHECKS`, the same two tables ``_describe_mismatches``
    loops over. That derivation is the whole point: an exporter that wrote
    its own list of provenance fields would be a third copy, free to fall
    behind the comparisons that actually decide comparability, and the run it
    exported would then advertise provenance it was never checked against.

    Values are rendered with :func:`str`, not :func:`repr`, because the
    intended consumers are host-platform tag stores where these become
    searchable facets a human reads and filters on (``manifest.adapter =
    'gsm8k@1'``). That rendering is lossy in one direction only: a field
    holding the string ``"None"`` renders identically to one holding ``None``.
    Two *differing* runs can therefore look equal here, but two *equal* runs
    can never look different -- so a caller comparing snapshots may miss a
    mismatch, and can never invent one. That asymmetry is why
    :func:`~agentic_evalkit.integrations.mlflow.compare_mlflow_runs` treats a
    snapshot comparison strictly as a fast pre-check and still runs the real
    :func:`compare_runs` over the exported run bodies before reporting any
    number.

    Args:
        run: The run to describe.

    Returns:
        A flat ``{key: rendered value}`` mapping, safe to write into a tag or
        label store. Never contains sample outputs, grades, or evidence --
        only the identity and policy fields that decide comparability.
    """
    snapshot = {
        f"dataset.{name}": str(read_dataset(run.resolved_dataset))
        for name, _, read_dataset in _DATASET_CHECKS
    }
    snapshot.update(
        {
            f"manifest.{name}": str(read_manifest(run.manifest))
            for name, _, read_manifest, _ in _PROVENANCE_CHECKS
        }
    )
    return snapshot


def _is_pass(sample: SampleResult) -> bool:
    return sample.grade is not None and sample.grade.status is GradeStatus.PASS


def _index_by_sample_and_attempt(run: EvalRunResult) -> dict[tuple[str, int], bool]:
    return {
        (result.sample.sample_id, result.execution.attempt): _is_pass(result)
        for result in run.samples
    }


def _sample_outcome(sample: SampleResult) -> str:
    if sample.grade is not None:
        return str(sample.grade.status.value)
    return str(sample.execution.status.value)


def _optional_delta(left_value: float | None, right_value: float | None) -> float | None:
    if left_value is None or right_value is None:
        return None
    return right_value - left_value


def build_sample_diffs(left: EvalRunResult, right: EvalRunResult) -> RunDiffSummary:
    """Classify every ``(sample_id, attempt)`` across ``left`` and ``right``.

    Paired observations are classified as:
    - ``regression``: passed in ``left``, non-pass in ``right``.
    - ``improvement``: non-pass in ``left``, passed in ``right``.
    - ``unchanged``: both passed or both non-pass.

    Observations present in only one run are classified as ``left_only`` or
    ``right_only``. Entries are returned in deterministic ``(sample_id, attempt)``
    order.
    """
    left_map: dict[tuple[str, int], SampleResult] = {
        (item.sample.sample_id, item.execution.attempt): item for item in left.samples
    }
    right_map: dict[tuple[str, int], SampleResult] = {
        (item.sample.sample_id, item.execution.attempt): item for item in right.samples
    }

    entries: list[SampleDiffEntry] = []
    regressions = 0
    improvements = 0
    unchanged = 0
    left_only = 0
    right_only = 0

    for key in sorted(set(left_map) | set(right_map)):
        sample_id, attempt = key
        left_item = left_map.get(key)
        right_item = right_map.get(key)

        if left_item is not None and right_item is not None:
            left_pass = _is_pass(left_item)
            right_pass = _is_pass(right_item)
            if left_pass and not right_pass:
                transition = DiffTransition.REGRESSION
                regressions += 1
            elif not left_pass and right_pass:
                transition = DiffTransition.IMPROVEMENT
                improvements += 1
            else:
                transition = DiffTransition.UNCHANGED
                unchanged += 1
            left_score = left_item.grade.score if left_item.grade is not None else None
            right_score = right_item.grade.score if right_item.grade is not None else None
            entries.append(
                SampleDiffEntry(
                    sample_id=sample_id,
                    attempt=attempt,
                    transition=transition,
                    left_outcome=_sample_outcome(left_item),
                    right_outcome=_sample_outcome(right_item),
                    left_score=left_score,
                    right_score=right_score,
                    score_delta=_optional_delta(left_score, right_score),
                    latency_delta_ms=_optional_delta(
                        left_item.execution.latency_ms, right_item.execution.latency_ms
                    ),
                    cost_delta_usd=_optional_delta(
                        left_item.execution.cost_usd, right_item.execution.cost_usd
                    ),
                )
            )
        elif left_item is not None:
            left_only += 1
            entries.append(
                SampleDiffEntry(
                    sample_id=sample_id,
                    attempt=attempt,
                    transition=DiffTransition.LEFT_ONLY,
                    left_outcome=_sample_outcome(left_item),
                    left_score=left_item.grade.score if left_item.grade is not None else None,
                )
            )
        else:
            right_only_item = right_map[key]
            right_only += 1
            entries.append(
                SampleDiffEntry(
                    sample_id=sample_id,
                    attempt=attempt,
                    transition=DiffTransition.RIGHT_ONLY,
                    right_outcome=_sample_outcome(right_only_item),
                    right_score=(
                        right_only_item.grade.score if right_only_item.grade is not None else None
                    ),
                )
            )

    return RunDiffSummary(
        entries=tuple(entries),
        regressions=regressions,
        improvements=improvements,
        unchanged=unchanged,
        left_only=left_only,
        right_only=right_only,
    )


def compare_runs(
    left: EvalRunResult,
    right: EvalRunResult,
    *,
    bootstrap_samples: int = _DEFAULT_BOOTSTRAP_SAMPLES,
    seed: int,
    allow_cross_environment: bool = False,
) -> ComparisonResult:
    """Compare two runs' paired success rates, with a 95% confidence
    interval built by seeded bootstrap resampling.

    Args:
        left: The baseline run.
        right: The candidate run being compared against ``left``.
        bootstrap_samples: Number of bootstrap resamples to draw (i.e. how
            many times to redraw and recompute -- see the module
            docstring for what this means). Must be in the inclusive
            range ``[100, 10000]``; defaults to 1000.
        seed: Seed for a local ``random.Random`` instance, so the same
            seed always reproduces the exact same sequence of random
            draws and therefore the exact same result. Required
            (keyword-only, no default) precisely so that a comparison is
            never silently different from one run of the code to the
            next.
        allow_cross_environment: When ``True`` (ADR-0015), a mismatch on
            *only* ``environment_fingerprint`` and/or ``code_fingerprint``
            is waived (allowed through) rather than raised as an error,
            and whichever field(s) got waived are recorded on the
            returned result's ``waived_provenance_fields``. The other
            eight provenance fields can never be waived through this
            flag. Defaults to ``False``, so comparisons reject any
            undisclosed difference in environment or code build unless a
            caller explicitly opts in to allowing it.

    Returns:
        A :class:`ComparisonResult` containing: the observed paired
        difference in pass rate (``right``'s pass rate minus ``left``'s,
        over the paired subset); its bootstrap-derived 2.5th/97.5th
        percentile bounds (the 95% confidence interval); the paired
        ``(sample_id, attempt)`` count and the distinct-sample count; the
        seed that was used; and any fields waived under
        ``allow_cross_environment``.

    Raises:
        ValueError: If ``bootstrap_samples`` is outside ``[100, 10000]``.
        IncompatibleRuns: If the two runs' resolved dataset identity,
            adapter, grader, target policy (including target fingerprint),
            sampling policy, or attempt count differ -- or if their
            environment/code fingerprint differs and that wasn't waived
            via ``allow_cross_environment``. Also raised if the two runs
            share zero paired ``(sample_id, attempt)`` observations, since
            you can't compute a meaningful difference from nothing to
            compare. The error message lists every mismatched field, or
            names both run IDs when the problem is zero overlap instead.
    """
    if not (_MIN_BOOTSTRAP_SAMPLES <= bootstrap_samples <= _MAX_BOOTSTRAP_SAMPLES):
        raise ValueError(
            "bootstrap_samples must satisfy "
            f"{_MIN_BOOTSTRAP_SAMPLES} <= bootstrap_samples <= {_MAX_BOOTSTRAP_SAMPLES} "
            f"(got {bootstrap_samples})"
        )

    mismatches, waived = _describe_mismatches(
        left, right, allow_cross_environment=allow_cross_environment
    )
    if mismatches:
        raise IncompatibleRuns(
            message=(
                f"runs {left.run_id!r} and {right.run_id!r} are not comparable: "
                + "; ".join(mismatches)
            ),
            context={"left_run_id": left.run_id, "right_run_id": right.run_id},
        )

    left_index = _index_by_sample_and_attempt(left)
    right_index = _index_by_sample_and_attempt(right)
    paired_keys = sorted(set(left_index) & set(right_index))
    left_only_count = len(set(left_index) - set(right_index))
    right_only_count = len(set(right_index) - set(left_index))

    if not paired_keys:
        raise IncompatibleRuns(
            message=(
                f"runs {left.run_id!r} and {right.run_id!r} are not comparable: "
                "they share zero paired (sample_id, attempt) observations"
            ),
            context={"left_run_id": left.run_id, "right_run_id": right.run_id},
        )

    # (right_pass - left_pass) per paired observation: +1 if only right
    # passed, -1 if only left passed, 0 if both agreed.
    deltas = [int(right_index[key]) - int(left_index[key]) for key in paired_keys]
    paired_count = len(deltas)
    estimate = sum(deltas) / paired_count
    sample_count = len({sample_id for sample_id, _attempt in paired_keys})

    clusters = _clusters(paired_keys, deltas)
    if len(clusters) == len(deltas) or len(clusters) < 2:
        # One paired observation per sample: resample the deltas directly, so
        # single-attempt results stay byte-identical. One sample with several
        # attempts: there is no between-sample variation to resample, so fall
        # back to the attempt-level bootstrap (anti-conservative; see the
        # module docstring) rather than report a zero-width interval.
        lower, upper = _bootstrap_percentiles(
            deltas, bootstrap_samples=bootstrap_samples, seed=seed
        )
    else:
        lower, upper = _cluster_bootstrap_percentiles(
            clusters, bootstrap_samples=bootstrap_samples, seed=seed
        )

    return ComparisonResult(
        estimate=estimate,
        lower_percentile=lower,
        upper_percentile=upper,
        paired_count=paired_count,
        sample_count=sample_count,
        seed=seed,
        left_only_count=left_only_count,
        right_only_count=right_only_count,
        waived_provenance_fields=tuple(waived),
    )


def _clusters(paired_keys: list[tuple[str, int]], deltas: list[int]) -> list[tuple[int, int]]:
    """Group paired deltas by ``sample_id`` as ``(sum, count)`` pairs.

    ``paired_keys`` is sorted, so cluster order is deterministic and the seeded
    draw sequence is reproducible.
    """
    totals: dict[str, list[int]] = {}
    for (sample_id, _attempt), delta in zip(paired_keys, deltas, strict=True):
        entry = totals.setdefault(sample_id, [0, 0])
        entry[0] += delta
        entry[1] += 1
    return [(total, count) for total, count in totals.values()]


def _cluster_bootstrap_percentiles(
    clusters: Sequence[tuple[int, int]], *, bootstrap_samples: int, seed: int
) -> tuple[float, float]:
    """2.5th/97.5th percentiles of the pooled mean, resampling whole samples.

    When a sample has several paired attempts those attempts are correlated,
    so resampling them independently understates the uncertainty
    (pseudo-replication). This draws whole clusters (``sample_id``s) with
    replacement and, for each draw, recomputes the same quantity
    ``compare_runs`` reports as ``estimate``: the total of the drawn deltas
    divided by the number of drawn attempts. Weighting by attempt count keeps
    the interval and the estimate on one estimand even when samples have
    different numbers of paired attempts (ADR-0016 addendum). With equal
    cluster sizes this equals the mean of the drawn cluster means.
    """
    rng = random.Random(seed)  # noqa: S311 -- seeded so this gives the same result every run, not random
    k = len(clusters)
    common_count = clusters[0][1]
    if all(count == common_count for _, count in clusters):
        cluster_totals = [total for total, _ in clusters]
        total_attempts = k * common_count
        resample_means = [
            sum(rng.choices(cluster_totals, k=k)) / total_attempts for _ in range(bootstrap_samples)
        ]
    else:
        resample_means = []
        for _ in range(bootstrap_samples):
            total = 0
            count = 0
            for cluster_total, cluster_count in rng.choices(clusters, k=k):
                total += cluster_total
                count += cluster_count
            resample_means.append(total / count)
    resample_means.sort()
    return (
        _percentile(resample_means, _LOWER_PERCENTILE),
        _percentile(resample_means, _UPPER_PERCENTILE),
    )


def _percentile(sorted_values: list[float], percentile: float) -> float:
    """Return the given percentile from an already-sorted, non-empty list,
    using linear interpolation.

    Unlike the "nearest rank" method used elsewhere in this codebase (see
    :func:`agentic_evalkit.stats.aggregate._percentile`), which always
    returns a value that was actually observed in the data, this version
    can return a value in between two observed data points: it looks at
    the two nearest sorted values and computes a proportional in-between
    point for the exact percentile requested.
    """
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (percentile / 100.0) * (len(sorted_values) - 1)
    lower_index = int(rank)
    upper_index = min(lower_index + 1, len(sorted_values) - 1)
    fraction = rank - lower_index
    return sorted_values[lower_index] + fraction * (
        sorted_values[upper_index] - sorted_values[lower_index]
    )


def _bootstrap_percentiles(
    deltas: list[int], *, bootstrap_samples: int, seed: int
) -> tuple[float, float]:
    """Estimate the 2.5th/97.5th percentiles of the mean paired difference,
    using bootstrap resampling.

    "Resampling with replacement" means: repeatedly build a new list the
    same size as ``deltas`` by randomly picking values out of ``deltas``
    (the same original value can be picked more than once, and some might
    not get picked at all), and compute the mean of each such new list.
    Doing this ``bootstrap_samples`` times gives us a whole distribution of
    "what the mean might have been," which tells us how much it would
    plausibly vary -- and the 2.5th/97.5th percentiles of that
    distribution become our 95% confidence interval.

    This uses a local ``random.Random(seed)`` instance -- never the
    shared, module-level ``random`` state -- so that running a comparison
    never has side effects on unrelated code elsewhere, and the result is
    fully reproducible from the seed alone (run it twice with the same
    seed, get the exact same answer both times).

    ``compare_runs`` never actually calls this function with an empty
    ``deltas`` list: it raises
    :class:`~agentic_evalkit.errors.IncompatibleRuns` earlier, before
    reaching here, whenever the two runs share zero paired observations --
    rather than let a meaningless "estimate from nothing" masquerade as a
    real result. The empty-list guard below exists only as a defensive
    fallback, in case some future caller invokes this function directly
    and skips that check -- it avoids a ``ZeroDivisionError`` in the
    resample-mean computation below, and should never be read as
    something that normally happens in practice.
    """
    if not deltas:
        return (0.0, 0.0)

    rng = random.Random(seed)  # noqa: S311 -- seeded so this gives the same result every run, not random
    n = len(deltas)
    resample_means = [sum(rng.choices(deltas, k=n)) / n for _ in range(bootstrap_samples)]

    resample_means.sort()
    lower = _percentile(resample_means, _LOWER_PERCENTILE)
    upper = _percentile(resample_means, _UPPER_PERCENTILE)
    return (lower, upper)
