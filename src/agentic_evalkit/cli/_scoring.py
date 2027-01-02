"""Shared target-free grader registry and calibration quality-gate helpers for CLI commands.

Kept separate from :mod:`agentic_evalkit.cli.runs` so offline commands like
``agentic-evalkit score`` can resolve built-in graders and evaluate ADR-0007
calibration quality gates without ever importing any ``ExecutionTarget``.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import TYPE_CHECKING, Final

from pydantic import ValidationError

from agentic_evalkit.benchmarks.swebench_docker import (
    SweBenchDockerHarnessExecutor,
    swebench_prediction,
)
from agentic_evalkit.checkpoints import digest
from agentic_evalkit.errors import ManifestValidationError
from agentic_evalkit.examples.reference_judge import ReferenceJudgeClient
from agentic_evalkit.graders.calibration import CalibrationArtifact
from agentic_evalkit.graders.composite import CompositeGrader, WeightedGrader
from agentic_evalkit.graders.deterministic import (
    ContainsGrader,
    IsJsonGrader,
    RegexGrader,
    compile_assertions_grader,
)
from agentic_evalkit.graders.exact import ExactMatchGrader
from agentic_evalkit.graders.grounding import build_grounded_citation_grader
from agentic_evalkit.graders.harness import HarnessGrader
from agentic_evalkit.graders.http_judge import HttpLlmJudgeClient
from agentic_evalkit.graders.judge import JudgeGrader
from agentic_evalkit.models.assertions import AssertionsGraderConfig
from agentic_evalkit.stats import aggregate_run

if TYPE_CHECKING:
    import httpx

    from agentic_evalkit.models import EvalRunResult, GradeResult
    from agentic_evalkit.models.llm_judge import LlmJudgeGraderConfig
    from agentic_evalkit.ports.graders import Grader

_OBJECTIVE_GRADER_TYPES: frozenset[str] = frozenset(
    {
        "exact_match",
        "schema",
        "grounded_citation",
        "harness",
        "integrity",
        "contains",
        "contains_all",
        "contains_any",
        "starts_with",
        "regex",
        "is_json",
        "json_schema",
    }
)


def extract_answer(output: object) -> str:
    """Extract the ``answer`` string from a dict execution output."""
    if isinstance(output, dict):
        value = output.get("answer")
        if value is not None:
            return str(value)
    return ""


def build_known_graders() -> dict[str, Grader]:
    """Construct every built-in grader name the CLI can resolve."""
    exact_match = ExactMatchGrader(name="normalized-exact@1", extractor=extract_answer)
    exact_match_ci = ExactMatchGrader(
        name="normalized-exact-ci@1", extractor=extract_answer, case_fold=True
    )
    contains = ContainsGrader(name="contains@1", case_sensitive=True)
    icontains = ContainsGrader(name="icontains@1", case_sensitive=False)
    regex = RegexGrader(name="regex@1")
    is_json = IsJsonGrader(name="is-json@1")
    # calibration=None means nobody has verified this judge is accurate
    # enough to trust (there's no track record proving it against
    # known-correct/incorrect examples). Because of that, JudgeGrader.grade
    # always forces hard_gate=False -- "never let this result block a
    # release" -- no matter what gate=True below might otherwise suggest
    # (design §9). So choosing this grader can never make a run's pass/fail
    # outcome depend on an unproven judge's opinion.
    judge_reference = JudgeGrader(
        ReferenceJudgeClient(), calibration=None, gate=True, name="judge-reference@1"
    )
    composite_reference = CompositeGrader(
        name="composite-reference@1",
        graders=(
            # The exact-match check (a deterministic, rule-based grader) is
            # the one allowed to hard-gate this composite -- i.e. it alone
            # can fail the run (design §9's rule: "a model judge is never the
            # first check for anything an objective, rule-based grader can
            # decide"). The judge grader alongside it only ever contributes
            # an advisory score: it adds to the overall number but can never
            # by itself fail the run.
            WeightedGrader(exact_match, weight=0.7, hard_gate=True),
            WeightedGrader(
                JudgeGrader(
                    ReferenceJudgeClient(), calibration=None, gate=False, name="judge-reference@1"
                ),
                weight=0.3,
                hard_gate=False,
            ),
        ),
    )
    # A composite check for the "grounded citation" task, where the
    # rule-based (deterministic) part does almost all the work (ADR-0012).
    # It has two components: a deterministic grader that checks the basic
    # mechanics of citation grounding, and an LLM-judge component (here, the
    # packaged reference client) that would separately judge citation
    # "sufficiency." The judge component is permanently uncalibrated here --
    # nobody has proven it's accurate -- so it is wired at weight 0.0: it
    # still runs and its verdict gets recorded, but it can never move the
    # score or block a run. The deterministic component is the only one
    # allowed to hard-gate (i.e. actually fail the run).
    grounded_citation = build_grounded_citation_grader(judge_client=ReferenceJudgeClient())
    # Real (not a placeholder/reference) grader for the SWE-bench benchmark
    # (ADR-0014) -- it actually checks whether a code patch fixes the issue,
    # using a Docker-based test harness. The module that defines the executor
    # can be imported even on a plain install (no extra packages needed), but
    # at run time it reports status UNAVAILABLE unless both the optional
    # ``agentic-evalkit[swebench]`` extra packages and a running Docker
    # daemon are actually present. So just registering this grader here
    # never forces someone who installed the base package (without the
    # SWE-bench extras) to have docker/swebench importable.
    swebench_harness = HarnessGrader(
        executor=SweBenchDockerHarnessExecutor(),
        predictor=swebench_prediction,
        benchmark="swebench-verified@1",
        name="swebench-harness@1",
    )
    return {
        "normalized-exact@1": exact_match,
        "normalized-exact-ci@1": exact_match_ci,
        "contains@1": contains,
        "icontains@1": icontains,
        "regex@1": regex,
        "is-json@1": is_json,
        "judge-reference@1": judge_reference,
        "composite-reference@1": composite_reference,
        "grounded-citation@1": grounded_citation,
        "swebench-harness@1": swebench_harness,
    }


KNOWN_GRADERS: dict[str, Grader] = build_known_graders()


def assertions_grader(config: AssertionsGraderConfig) -> tuple[str, Grader]:
    """Build a manifest's ``assertions@1`` grader under a name that pins its config."""
    name = f"assertions@1:{digest(config.model_dump(mode='json'))}"
    return name, compile_assertions_grader(config, name=name)


def _load_calibration_artifact(
    calibration_path: str,
    *,
    allowed_roots: tuple[Path, ...] | None = None,
) -> CalibrationArtifact:
    """Read and validate a calibration JSON artifact confined to the working tree."""
    roots = tuple(root.resolve() for root in (allowed_roots or (Path.cwd(),)))
    candidate = Path(calibration_path)
    resolved = (
        candidate.resolve() if candidate.is_absolute() else (Path.cwd() / candidate).resolve()
    )
    if not any(resolved.is_relative_to(root) for root in roots) or not resolved.is_file():
        raise ManifestValidationError(
            message=(
                f"calibration_path {calibration_path!r} could not be read "
                "(must be an existing file within the working directory)"
            ),
            context={
                "errors": (
                    {
                        "path": "grader_config.calibration_path",
                        "message": "must be an existing file within the working directory",
                    },
                )
            },
        )
    try:
        raw_text = resolved.read_text(encoding="utf-8")
    except OSError as error:
        raise ManifestValidationError(
            message=f"could not read calibration_path {calibration_path!r}: {error}",
            context={
                "errors": ({"path": "grader_config.calibration_path", "message": str(error)},)
            },
        ) from error
    try:
        return CalibrationArtifact.model_validate_json(raw_text)
    except ValidationError as error:
        raise ManifestValidationError(
            message=f"calibration_path {calibration_path!r} is not a valid CalibrationArtifact",
            context={
                "errors": (
                    {
                        "path": "grader_config.calibration_path",
                        "message": error.errors()[0]["msg"],
                    },
                )
            },
        ) from error


ALLOWED_JUDGE_CREDENTIAL_HOOK_PREFIXES: Final[tuple[str, ...]] = ("EVALKIT_JUDGE_",)
ALLOWED_JUDGE_CREDENTIAL_HOOKS: Final[frozenset[str]] = frozenset(
    {
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "OPENROUTER_API_KEY",
        "AZURE_OPENAI_API_KEY",
    }
)


def is_allowed_judge_credential_hook(name: str) -> bool:
    """Return True if ``name`` is an allowlisted ``llm-judge@1`` credential hook."""
    return name in ALLOWED_JUDGE_CREDENTIAL_HOOKS or any(
        name.startswith(prefix) and len(name) > len(prefix)
        for prefix in ALLOWED_JUDGE_CREDENTIAL_HOOK_PREFIXES
    )


def build_llm_judge_client(
    config: LlmJudgeGraderConfig,
    *,
    client: httpx.AsyncClient | None = None,
    allow_private_urls: bool = False,
    allow_custom_credential_hook: bool = False,
) -> HttpLlmJudgeClient:
    """Construct an :class:`HttpLlmJudgeClient` from a manifest ``llm-judge@1`` config.

    Credentials are resolved only through ``credential_hook`` environment
    variable lookup at runtime, restricted by default to allowlisted judge API
    key names (``EVALKIT_JUDGE_*`` and standard LLM provider API key variables).
    """
    headers = None
    if config.credential_hook:
        if not allow_custom_credential_hook and not is_allowed_judge_credential_hook(
            config.credential_hook
        ):
            allowed_summary = ", ".join(
                [
                    *(f"{prefix}*" for prefix in ALLOWED_JUDGE_CREDENTIAL_HOOK_PREFIXES),
                    *sorted(ALLOWED_JUDGE_CREDENTIAL_HOOKS),
                ]
            )
            raise ManifestValidationError(
                message=(
                    f"credential_hook {config.credential_hook!r} is not in the default judge "
                    f"allowlist ({allowed_summary}); rename the variable or pass "
                    "--allow-custom-credential-hook"
                ),
                context={
                    "errors": (
                        {
                            "path": "grader_config.credential_hook",
                            "message": (
                                f"environment variable {config.credential_hook!r} is not in the "
                                "default judge credential allowlist"
                            ),
                        },
                    )
                },
            )
        token = os.environ.get(config.credential_hook)
        if token:

            def _headers() -> dict[str, str]:
                return {"Authorization": f"Bearer {token}"}

            headers = _headers
    try:
        return HttpLlmJudgeClient(
            base_url=config.base_url,
            model=config.model,
            rubric=config.rubric,
            client=client,
            headers=headers,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            seed=config.seed,
            timeout_seconds=config.timeout_seconds,
            allow_private_urls=allow_private_urls,
        )
    except ValueError as error:
        raise ManifestValidationError(
            message=f"invalid llm-judge@1 base_url: {error}",
            context={
                "errors": ({"path": "grader_config.base_url", "message": str(error)},),
            },
        ) from error


def llm_judge_grader(
    config: LlmJudgeGraderConfig,
    *,
    client: httpx.AsyncClient | None = None,
    allowed_roots: tuple[Path, ...] | None = None,
    allow_private_urls: bool = False,
    allow_custom_credential_hook: bool = False,
) -> tuple[str, JudgeGrader]:
    """Build a manifest's ``llm-judge@1`` grader under a config-pinned identity."""
    name = f"llm-judge@1:{digest(config.model_dump(mode='json'))}"
    calibration = (
        _load_calibration_artifact(config.calibration_path, allowed_roots=allowed_roots)
        if config.calibration_path is not None
        else None
    )
    judge_client = build_llm_judge_client(
        config,
        client=client,
        allow_private_urls=allow_private_urls,
        allow_custom_credential_hook=allow_custom_credential_hook,
    )
    return name, JudgeGrader(
        judge_client,
        calibration=calibration,
        gate=config.gate,
        pass_score_threshold=config.pass_score_threshold,
        name=name,
    )


def declarative_grader(
    config: AssertionsGraderConfig | LlmJudgeGraderConfig,
    *,
    allow_private_urls: bool = False,
    allow_custom_credential_hook: bool = False,
) -> tuple[str, Grader]:
    """Dispatch a manifest's ``grader_config`` to its concrete grader builder."""
    if isinstance(config, AssertionsGraderConfig):
        return assertions_grader(config)
    return llm_judge_grader(
        config,
        allow_private_urls=allow_private_urls,
        allow_custom_credential_hook=allow_custom_credential_hook,
    )


def validate_run_gates(*, min_pass_rate: float | None, max_failures: int | None) -> None:
    """Validate quality gate CLI options upfront."""
    if min_pass_rate is not None and (
        math.isnan(min_pass_rate) or math.isinf(min_pass_rate) or not (0.0 <= min_pass_rate <= 1.0)
    ):
        raise ManifestValidationError(
            message=f"--min-pass-rate must be a finite float in [0.0, 1.0], got {min_pass_rate}",
            context={
                "errors": (
                    {"path": "min_pass_rate", "message": "must be a finite float in [0.0, 1.0]"},
                )
            },
        )
    if max_failures is not None and max_failures < 0:
        raise ManifestValidationError(
            message=f"--max-failures must be a non-negative integer, got {max_failures}",
            context={"errors": ({"path": "max_failures", "message": "must be >= 0"},)},
        )


def is_gating_grade(grade: GradeResult) -> bool:
    """Return whether ``grade`` is eligible to hard-gate a release under ADR-0007."""
    if grade.hard_gate:
        return True
    if grade.grader_type in _OBJECTIVE_GRADER_TYPES:
        return True
    if grade.grader_type == "composite":
        children = grade.evidence.get("children")
        if isinstance(children, list):
            return any(
                isinstance(child, dict) and child.get("hard_gate") is True for child in children
            )
    return False


def enforce_calibration_gating(result: EvalRunResult, *, allow_advisory_gate: bool) -> None:
    """Refuse hard gating when a run has only non-gating grades (ADR-0007)."""
    if allow_advisory_gate:
        return
    graded = [sample.grade for sample in result.samples if sample.grade is not None]
    if graded and not any(is_gating_grade(grade) for grade in graded):
        raise ManifestValidationError(
            message=(
                "refusing quality gate on advisory-only grades (hard_gate=False, ADR-0007); "
                "use a calibrated or objective grader, or pass --allow-advisory-gate"
            ),
            context={
                "errors": (
                    {
                        "path": "allow_advisory_gate",
                        "message": "run contains only non-gating (hard_gate=False) grades",
                    },
                )
            },
        )


def evaluate_run_gates(
    result: EvalRunResult,
    *,
    min_pass_rate: float | None,
    max_failures: int | None,
) -> tuple[bool, list[str]]:
    """Evaluate active quality gates from definitive graded outcomes only."""
    stats = aggregate_run(result)
    definitive_total = stats.passed + stats.failed + stats.partial
    all_passed = True
    verdicts: list[str] = []

    if min_pass_rate is not None:
        if definitive_total > 0:
            observed_rate = stats.passed / definitive_total
            passed = observed_rate >= min_pass_rate
            observed_text = f"{observed_rate:.4f} ({stats.passed}/{definitive_total} definitive)"
        else:
            passed = False
            observed_text = "n/a (0/0 definitive)"
        all_passed = all_passed and passed
        status_label = "PASS" if passed else "FAIL"
        verdicts.append(
            f"gate: {status_label} (metric=pass_rate observed={observed_text} "
            f"threshold>={min_pass_rate:.4f})"
        )

    if max_failures is not None:
        passed = stats.failed <= max_failures
        all_passed = all_passed and passed
        status_label = "PASS" if passed else "FAIL"
        verdicts.append(
            f"gate: {status_label} (metric=failures observed={stats.failed} "
            f"threshold<={max_failures})"
        )

    return (all_passed, verdicts)


__all__ = [
    "ALLOWED_JUDGE_CREDENTIAL_HOOKS",
    "ALLOWED_JUDGE_CREDENTIAL_HOOK_PREFIXES",
    "KNOWN_GRADERS",
    "assertions_grader",
    "build_known_graders",
    "build_llm_judge_client",
    "declarative_grader",
    "enforce_calibration_gating",
    "evaluate_run_gates",
    "extract_answer",
    "is_allowed_judge_credential_hook",
    "is_gating_grade",
    "llm_judge_grader",
    "validate_run_gates",
]
