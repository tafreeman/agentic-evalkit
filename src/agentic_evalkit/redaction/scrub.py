"""Applying a :class:`~agentic_evalkit.redaction.RedactionPolicy`: to one string, or to a whole run.

Secret-scrubbing ("redaction") of a finished run happens exactly once,
producing a fresh copy of the data rather than editing it in place, before
any reporter or exporter sees it -- so every output format (JSON, HTML, an
MLflow or Langfuse export) starts from the same already-cleaned data and none
of them can accidentally leak something that should have been hidden (see
design doc section 12). :func:`apply_redaction` is that single pass.

:func:`redact_text` applies the same patterns to one free-standing string,
for the places where text leaves the process without a run around it: a
judge prompt, a spilled artifact, a runner error message, an integrity flag,
a host-platform feedback rationale. Every such place calls it rather than
re-implementing the substitution loop, so the marker and the matching rules
cannot drift between call sites (ADR-0029).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from agentic_evalkit.models.execution import (
    OUTPUT_REF_KEY,
    OUTPUT_SPILL_ERROR_KEY,
    OUTPUT_SPILL_FAILED_CODE,
    is_output_spill_error_record,
)

if TYPE_CHECKING:
    from pydantic import JsonValue

    from agentic_evalkit.models import (
        EvalRunManifest,
        EvalRunResult,
        EvalSample,
        GradeResult,
        ResolvedDataset,
        SampleResult,
    )
    from agentic_evalkit.models.execution import NormalizedExecutionResult
    from agentic_evalkit.redaction.policy import RedactionPolicy

_REDACTED = "[REDACTED]"

#: Exactly the shape ``ArtifactStore`` mints (``artifacts._digest_of``): the
#: literal ``sha256:`` followed by a 64-character lowercase hex digest. The
#: redaction sweep exempts ``artifacts["output_ref"]`` from rewriting, and
#: that exemption is only safe for a value this harness actually produced --
#: ``artifacts`` is target-controlled, so anything else found under that key
#: is free-form text that must be swept like the rest of the dict.
_OUTPUT_REF_DIGEST_RE = re.compile(r"sha256:[0-9a-f]{64}\Z")


def _redact_string(value: str, patterns: tuple[re.Pattern[str], ...]) -> str:
    redacted = value
    for pattern in patterns:
        redacted = pattern.sub(_REDACTED, redacted)
    return redacted


def _redact_json_value(value: JsonValue, patterns: tuple[re.Pattern[str], ...]) -> JsonValue:
    if isinstance(value, str):
        return _redact_string(value, patterns)
    if isinstance(value, dict):
        return {key: _redact_json_value(item, patterns) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_redact_json_value(item, patterns) for item in value]
    return value


def _redact_evidence(
    evidence: dict[str, JsonValue],
    *,
    evidence_keys: frozenset[str],
    patterns: tuple[re.Pattern[str], ...],
) -> dict[str, JsonValue]:
    return {
        key: _redact_json_value(value, patterns)
        for key, value in evidence.items()
        if key not in evidence_keys
    }


def _redact_grade(
    grade: GradeResult,
    *,
    evidence_keys: frozenset[str],
    patterns: tuple[re.Pattern[str], ...],
) -> GradeResult:
    """Scrub both free-form dicts a grade carries.

    ``oracle_provenance`` is swept alongside ``evidence`` because it records
    how an authoritative external checker was invoked -- which harness ran,
    and how. That routinely means a command line, an image reference, or a
    registry URL, and any of those can carry a credential. Only
    ``evidence_keys`` drops whole keys; ``oracle_provenance`` gets the
    pattern sweep, since its keys are a machine-readable evidence trail
    rather than free prose to be discarded.

    ``artifact_refs`` is swept too. It reads like a list of harness-minted
    identifiers, but it is typed as free strings and documented as "pointers
    (IDs or paths)" -- a grader that stores its working output in object
    storage records a presigned URL there, signature and all.
    """
    updates: dict[str, object] = {}
    if grade.evidence:
        redacted_evidence = _redact_evidence(
            grade.evidence, evidence_keys=evidence_keys, patterns=patterns
        )
        if redacted_evidence != grade.evidence:
            updates["evidence"] = redacted_evidence
    if grade.oracle_provenance and patterns:
        redacted_oracle = _redact_json_value(grade.oracle_provenance, patterns)
        if redacted_oracle != grade.oracle_provenance:
            updates["oracle_provenance"] = redacted_oracle
    if grade.artifact_refs and patterns:
        redacted_refs = tuple(_redact_string(ref, patterns) for ref in grade.artifact_refs)
        if redacted_refs != grade.artifact_refs:
            updates["artifact_refs"] = redacted_refs
    if not updates:
        return grade
    return grade.model_copy(update=updates)


def _redact_eval_sample(sample: EvalSample, *, patterns: tuple[re.Pattern[str], ...]) -> EvalSample:
    """Scrub the sample itself, not just what the system under test did with it.

    This was the gap that made the sweep incomplete for a long time. Every
    other redaction here works on the *output* side -- what the target
    produced, what the grader concluded -- on the assumption that the input
    side is benign dataset content. It is not always. ``input`` is the
    prompt, and a prompt routinely contains the credential the agent is
    supposed to use, an authorization header to replay, or customer data
    from a production trace turned into a regression case. ``metadata`` and
    ``expected_artifacts`` are adapter-authored and can carry the same.

    ``allowed_execution_policy`` is swept for the same reason and is easy to
    overlook because it reads like harness configuration: it is a free-form
    ``dict[str, JsonValue]`` the adapter fills in, and a policy describing
    which tools a target may reach is exactly where an allowlist token or a
    signed endpoint URL ends up.

    ``grader.parameters`` is swept because its own contract is to be "passed
    through as-is to whatever grader ``name`` refers to" -- so a sample
    declaring an external oracle carries that oracle's connection settings,
    credentials included. The rest of the ``GraderSpec`` (``name``,
    ``grader_type``, ``hard_gate``) is a declaration, not payload, and is
    left alone.

    ``tags`` is deliberately left alone: it holds short structural labels an
    adapter assigns for filtering, never free-form payload, and rewriting a
    label would break selection without protecting anything.
    """
    if not patterns:
        return sample
    updates: dict[str, object] = {}
    for field_name in ("input", "metadata", "expected_artifacts", "allowed_execution_policy"):
        value = getattr(sample, field_name)
        if not value:
            continue
        redacted_value = _redact_json_value(value, patterns)
        if redacted_value != value:
            updates[field_name] = redacted_value
    if sample.reference is not None:
        redacted_reference = _redact_string(sample.reference, patterns)
        if redacted_reference != sample.reference:
            updates["reference"] = redacted_reference
    if sample.grader is not None and sample.grader.parameters:
        redacted_parameters = _redact_json_value(sample.grader.parameters, patterns)
        if redacted_parameters != sample.grader.parameters:
            updates["grader"] = sample.grader.model_copy(update={"parameters": redacted_parameters})
    if not updates:
        return sample
    return sample.model_copy(update=updates)


#: The caller-declared policy dictionaries a manifest carries "as a record of
#: what was requested". None of them is a provenance field
#: (``EvalRunManifest.provenance_field_names``), so scrubbing one can never
#: change whether two runs count as comparable.
_MANIFEST_POLICY_FIELDS: tuple[str, ...] = (
    "artifact_policy",
    "redaction_policy",
    "baseline_compatibility_rules",
)


def _redact_manifest(
    manifest: EvalRunManifest, *, patterns: tuple[re.Pattern[str], ...]
) -> EvalRunManifest:
    """Scrub what the caller declared about the run, not only what ran inside it.

    For a long time the sweep stopped at ``run.samples``, and the manifest
    rode into every report and export untouched. Its three policy
    dictionaries are free-form ``dict[str, JsonValue]`` written by whoever
    configured the run, so they hold what configuration usually holds: an
    object-store URL with its signature in ``artifact_policy``, a
    tracking-server token in ``baseline_compatibility_rules``. The least
    obvious case is ``redaction_policy`` itself: a caller who knows one
    specific key leaked lists that literal key as a pattern to scrub, and
    without this the manifest copied it verbatim into every report.

    ``dataset_ref.data_files`` is swept for the reason ``artifact_refs`` is:
    typed as free strings, and a data file given by URL can be a signed one.
    The ``contamination`` block is left alone. Its only free-form field,
    ``canary_ids``, holds marker strings that are published on purpose, and
    the exact value is the evidence a leak check matches on.
    """
    if not patterns:
        return manifest
    updates: dict[str, object] = {}
    for field_name in _MANIFEST_POLICY_FIELDS:
        value = getattr(manifest, field_name)
        if not value:
            continue
        redacted_value = _redact_json_value(value, patterns)
        if redacted_value != value:
            updates[field_name] = redacted_value
    data_files = manifest.dataset_ref.data_files
    if data_files:
        redacted_files = tuple(_redact_string(path, patterns) for path in data_files)
        if redacted_files != data_files:
            updates["dataset_ref"] = manifest.dataset_ref.model_copy(
                update={"data_files": redacted_files}
            )
    if not updates:
        return manifest
    return manifest.model_copy(update=updates)


def _redact_resolved_dataset(
    dataset: ResolvedDataset, *, patterns: tuple[re.Pattern[str], ...]
) -> ResolvedDataset:
    """Scrub the provider-reported description of the dataset a run used.

    ``card_metadata`` is the dataset card captured as-is from the provider
    (for Hugging Face, the card's own front matter), which is third-party
    text this harness never checked. ``schema_metadata`` is the provider's
    column description, and ``selected_files`` lists files that can be
    signed URLs. All three are swept.

    Nothing that identifies the dataset is touched: ``dataset_id``,
    ``revision``, ``config`` and ``split`` are what ``compare_runs`` checks,
    and the digest maps (``provider_response_digests``, ``checksums``) are
    hashes this harness computed, which carry no caller text and must stay
    byte-exact to prove anything. ``contamination`` is left alone for the
    reason given on :func:`_redact_manifest`.
    """
    if not patterns:
        return dataset
    updates: dict[str, object] = {}
    for field_name in ("card_metadata", "schema_metadata"):
        value = getattr(dataset, field_name)
        if not value:
            continue
        redacted_value = _redact_json_value(value, patterns)
        if redacted_value != value:
            updates[field_name] = redacted_value
    if dataset.selected_files:
        redacted_files = tuple(_redact_string(path, patterns) for path in dataset.selected_files)
        if redacted_files != dataset.selected_files:
            updates["selected_files"] = redacted_files
    if not updates:
        return dataset
    return dataset.model_copy(update=updates)


def _is_artifact_digest(value: JsonValue | None) -> bool:
    """Is ``value`` a reference ``ArtifactStore`` minted, rather than target text?

    Only a value of this exact shape earns the ``output_ref`` exemption from
    the redaction sweep (see ``_redact_execution``). ``artifacts`` is
    target-controlled, so the key name alone proves nothing -- exempting
    whatever happens to sit under it would let a target hand a live
    credential through the sweep untouched.
    """
    return isinstance(value, str) and _OUTPUT_REF_DIGEST_RE.match(value) is not None


def _restore_machine_readable_artifacts(
    execution: NormalizedExecutionResult, redacted: dict[str, JsonValue]
) -> dict[str, JsonValue]:
    """Put back the two values in ``artifacts`` that are identifiers, not prose.

    Everything in ``artifacts`` is swept (see ``_redact_execution``), but two
    values there are machine-readable contracts rather than free-form text,
    and rewriting either breaks a consumer rather than protecting anyone:

    * ``output_ref`` -- the only pointer back to bytes already on disk.
      Rewriting one character orphans the artifact permanently.
    * the ``code`` inside an ``output_spill_error`` record -- what every
      consumer matches on via ``is_output_spill_error_record`` to tell a
      genuine spill failure from target-authored data. Redact it and
      ``HarnessGrader`` re-grading that report falls back to the
      "produced no output" ``UNAVAILABLE`` this whole change exists to
      eliminate, and the CLI's dropped-output warning stops firing.

    Neither restoration can smuggle anything, because neither is
    target-supplied text being handed back. The digest is exempt only when it
    matches what ``ArtifactStore`` mints, and the code is not restored from
    the record at all -- it is rewritten to the fixed ``OUTPUT_SPILL_FAILED_CODE``
    literal, and only for a record that already carried it before the sweep.
    Every other key and every other value in both, including the record's
    ``message`` and ``type``, stays redacted.

    The default policy matches neither value, so this changes nothing for the
    shipped CLI. It matters because ``apply_redaction`` is public and takes
    whatever policy a caller hands it: a "long hex string looks like a key"
    rule matches the digest, and a broad identifier rule matches
    ``output_spill_failed``.
    """
    restored = redacted
    if _is_artifact_digest(execution.artifacts.get(OUTPUT_REF_KEY)):
        restored = {**restored, OUTPUT_REF_KEY: execution.artifacts[OUTPUT_REF_KEY]}
    if is_output_spill_error_record(execution.artifacts.get(OUTPUT_SPILL_ERROR_KEY)):
        record = restored.get(OUTPUT_SPILL_ERROR_KEY)
        if isinstance(record, dict):
            restored = {
                **restored,
                OUTPUT_SPILL_ERROR_KEY: {**record, "code": OUTPUT_SPILL_FAILED_CODE},
            }
    return restored


def _redact_execution(
    execution: NormalizedExecutionResult, *, patterns: tuple[re.Pattern[str], ...]
) -> NormalizedExecutionResult:
    """Scrub secret-looking text out of the raw output produced by the system being evaluated.

    Grade evidence (see ``_redact_grade`` above) is data our own harness
    generates, so we can define a fixed list of keys to strip out entirely
    (``evidence_keys``). The ``output``, ``structured_output``, ``error``,
    and ``artifacts`` fields handled here are different: they're free-form
    text written by whatever system is under test, not by us, so there's no
    fixed set of keys to drop -- all we can do is scan the text for
    secret-shaped patterns and blank out any matches.

    ``artifacts`` is swept for the same reason as the rest, even though it
    mostly holds harness-authored values like the ``output_ref`` digest: a
    failed spill records the artifact store's own exception message there
    (``output_spill_error``), and a store that talks to something remote is
    free to echo a URL, a header, or a credential into that text. So the
    whole field goes through rather than a hand-picked list of keys that
    would need extending every time the dict grows -- except for the two
    values in it that are identifiers rather than prose, which
    ``_restore_machine_readable_artifacts`` puts back afterwards. The first is
    below; the second is the ``code`` inside a spill-failure record, which is
    what every consumer matches on to recognise that record at all.

    ``output_ref`` is restored verbatim afterwards -- but only when it holds
    a digest this harness actually minted. It is the *only* pointer back to a
    payload that has already been written to the artifact store, so a pattern
    that rewrites even one character of it orphans those bytes permanently:
    the report then references an artifact nobody can look up, which is a
    worse outcome than the one redaction is guarding against. The default
    policy's patterns cannot match a hex digest, but ``apply_redaction`` is
    public and takes any policy a caller supplies, and a generic "long hex
    string looks like a key" rule is an entirely reasonable thing for someone
    to add.

    The exemption is gated on the value's *shape* rather than on the key
    name, because the key name is not ours to trust. ``artifacts`` is
    target-controlled -- the same premise that makes
    ``is_output_spill_error_record`` necessary one field over -- so a target
    is perfectly free to return ``artifacts={"output_ref": "hf_…"}`` and, if
    the key alone bought the exemption, walk a live credential straight
    through this sweep and into the canonical report under the *default*
    policy the CLI writes every report with. Only a value matching what
    ``ArtifactStore`` mints (``_OUTPUT_REF_DIGEST_RE``) is a real reference;
    anything else is free-form target text and gets swept with everything
    else. A genuine digest is harness-authored and structurally incapable of
    carrying a secret, so exempting *that* gives up nothing.

    This function matters even though very large outputs get special
    handling elsewhere: an output too big to keep inline gets written out to
    its own separate file instead (see ``EvalRunner._spill_large_output``),
    and that separate step does its own redaction of the bytes it moves out.
    But an ordinary, small output that's never moved out that way would
    otherwise reach the final report exactly as the tested system produced
    it, secrets and all -- this function is what redacts those
    normal-sized outputs before they're written.
    """
    if not patterns:
        return execution
    updates: dict[str, object] = {}
    for field_name in ("output", "structured_output", "error", "artifacts", "environment_metadata"):
        value = getattr(execution, field_name)
        if value is None:
            continue
        redacted_value = _redact_json_value(value, patterns)
        if field_name == "artifacts":
            redacted_value = _restore_machine_readable_artifacts(
                execution, cast("dict[str, JsonValue]", redacted_value)
            )
        if redacted_value != value:
            updates[field_name] = redacted_value
    # tool_calls needs its own pass because it is a tuple of dicts, and
    # _redact_json_value turns every sequence into a list -- assigning that
    # back would change the field's type on a frozen model whose collections
    # are tuples by contract (ADR-0002). It is swept rather than trusted
    # because a tool call records the arguments the target sent to a tool,
    # which is exactly where an API key travels.
    if execution.tool_calls:
        redacted_calls = tuple(
            cast("dict[str, JsonValue]", _redact_json_value(call, patterns))
            for call in execution.tool_calls
        )
        if redacted_calls != execution.tool_calls:
            updates["tool_calls"] = redacted_calls
    # trace_refs needs its own pass for the same tuple-typing reason as
    # tool_calls. It holds IDs or URLs pointing at an external tracing
    # system, and a URL is a place a credential travels: a signed trace link
    # carries its signature in the query string, which is precisely the
    # shape DEFAULT_REDACTION_POLICY exists to catch. Being a tuple of bare
    # strings, each element is scrubbed directly rather than walked.
    if execution.trace_refs:
        redacted_refs = tuple(_redact_string(ref, patterns) for ref in execution.trace_refs)
        if redacted_refs != execution.trace_refs:
            updates["trace_refs"] = redacted_refs
    if not updates:
        return execution
    return execution.model_copy(update=updates)


def _redact_sample(
    sample: SampleResult,
    *,
    evidence_keys: frozenset[str],
    patterns: tuple[re.Pattern[str], ...],
) -> SampleResult:
    updates: dict[str, object] = {}
    redacted_sample = _redact_eval_sample(sample.sample, patterns=patterns)
    if redacted_sample is not sample.sample:
        updates["sample"] = redacted_sample
    redacted_execution = _redact_execution(sample.execution, patterns=patterns)
    if redacted_execution is not sample.execution:
        updates["execution"] = redacted_execution
    if sample.grade is not None:
        redacted_grade = _redact_grade(sample.grade, evidence_keys=evidence_keys, patterns=patterns)
        if redacted_grade is not sample.grade:
            updates["grade"] = redacted_grade
    if not updates:
        return sample
    return sample.model_copy(update=updates)


@dataclass(frozen=True, slots=True)
class CompiledRedactionPolicy:
    """Precompiled representation of a :class:`RedactionPolicy`.

    Compiling regex patterns once per session (for example, once per
    :class:`~agentic_evalkit.checkpoints.RunCheckpoint` session) avoids
    recompiling every secret pattern on every sample while guaranteeing the
    exact same matching semantics as :func:`apply_redaction`.
    """

    evidence_keys: frozenset[str]
    patterns: tuple[re.Pattern[str], ...]

    @classmethod
    def from_policy(cls, policy: RedactionPolicy) -> CompiledRedactionPolicy:
        return cls(
            evidence_keys=frozenset(policy.evidence_keys),
            patterns=tuple(re.compile(pattern) for pattern in policy.secret_patterns),
        )


def redact_sample(
    sample: SampleResult,
    policy: RedactionPolicy | CompiledRedactionPolicy,
) -> SampleResult:
    """Return a redacted copy of one :class:`SampleResult` without a run envelope.

    Matches the per-sample behavior of :func:`apply_redaction` exactly,
    accepting either a :class:`RedactionPolicy` or a precompiled
    :class:`CompiledRedactionPolicy`.
    """
    compiled = (
        policy
        if isinstance(policy, CompiledRedactionPolicy)
        else CompiledRedactionPolicy.from_policy(policy)
    )
    if not compiled.evidence_keys and not compiled.patterns:
        return sample.model_copy(deep=True)
    return _redact_sample(
        sample,
        evidence_keys=compiled.evidence_keys,
        patterns=compiled.patterns,
    )


class CompiledRedactor:
    """Pre-compiled redaction rules for repeated per-sample scrubbing.

    Compiles ``policy.secret_patterns`` once so incremental writers such as
    :class:`~agentic_evalkit.checkpoints.RunCheckpoint` can scrub the run
    header (manifest and resolved dataset) once at startup and scrub each
    :class:`~agentic_evalkit.models.SampleResult` individually on save
    without constructing a full :class:`~agentic_evalkit.models.EvalRunResult`
    envelope or recompiling regular expressions per attempt.
    """

    def __init__(self, policy: RedactionPolicy) -> None:
        self._compiled = CompiledRedactionPolicy.from_policy(policy)

    def redact_manifest(self, manifest: EvalRunManifest) -> EvalRunManifest:
        return _redact_manifest(manifest, patterns=self._compiled.patterns)

    def redact_resolved_dataset(self, dataset: ResolvedDataset) -> ResolvedDataset:
        return _redact_resolved_dataset(dataset, patterns=self._compiled.patterns)

    def redact_sample(self, sample: SampleResult) -> SampleResult:
        return redact_sample(sample, self._compiled)


def redact_text(value: str, policy: RedactionPolicy) -> str:
    """Apply ``policy``'s secret patterns to one free-standing string.

    :func:`apply_redaction` is the right entry point whenever there is a
    whole :class:`~agentic_evalkit.models.EvalRunResult` to scrub, and it
    remains the only one the reporters use. This exists for the narrower
    case where a single caller-visible string is about to leave the process
    without any run around it -- the rationale
    ``agentic_evalkit.integrations.mlflow.as_mlflow_scorer`` attaches to a
    host-platform feedback object, for example, which is synthesized from a
    grade's evidence rather than copied out of a run.

    ``policy.evidence_keys`` is not consulted, because a bare string has no
    keys to drop; only ``secret_patterns`` applies. Passing a policy with no
    patterns returns ``value`` unchanged, which is the same opt-out
    :class:`RedactionPolicy` gives everywhere else.
    """
    if not policy.secret_patterns:
        return value
    return _redact_string(value, tuple(re.compile(p) for p in policy.secret_patterns))


def apply_redaction(run: EvalRunResult, policy: RedactionPolicy) -> EvalRunResult:
    """Return a new, redacted copy of ``run`` with ``policy`` applied.

    Two kinds of data get cleaned, for the two reasons explained on
    ``_redact_grade`` and ``_redact_execution`` above: the harness's own
    grade evidence (where whole keys can be dropped via ``evidence_keys``,
    plus pattern-based scrubbing), and each sample's raw
    ``output``/``structured_output``/``error`` fields -- the tested
    system's own words, which only get pattern-based scrubbing since
    there's no fixed list of keys to drop from free-form text.

    The run-level records get pattern-based scrubbing too: the manifest's
    caller-declared policy dictionaries and the provider-reported dataset
    card (see ``_redact_manifest`` and ``_redact_resolved_dataset``). The
    fields that decide whether two runs are comparable are never rewritten.

    ``run`` itself is left completely untouched (per ADR-0002, which
    requires every model in this codebase to be treated as read-only once
    created, never modified in place). This function always returns a
    brand-new object built with ``model_copy``, even in the edge case where
    the policy doesn't actually redact anything.
    """
    compiled = CompiledRedactionPolicy.from_policy(policy)
    if not compiled.evidence_keys and not compiled.patterns:
        return run.model_copy(deep=True)
    redacted_samples = tuple(
        _redact_sample(
            sample,
            evidence_keys=compiled.evidence_keys,
            patterns=compiled.patterns,
        )
        for sample in run.samples
    )
    return run.model_copy(
        update={
            "manifest": _redact_manifest(run.manifest, patterns=compiled.patterns),
            "resolved_dataset": _redact_resolved_dataset(
                run.resolved_dataset, patterns=compiled.patterns
            ),
            "samples": redacted_samples,
        }
    )


__all__ = [
    "CompiledRedactionPolicy",
    "apply_redaction",
    "redact_sample",
    "redact_text",
]
