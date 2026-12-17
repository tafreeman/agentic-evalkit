# ADR-0029: Redaction Package Boundary

## Status

Accepted

## Context

Redaction decides what leaves the process: the canonical report and every
format rendered from it (design §12), a checkpoint row, the candidate output a
judge is shown (ADR-0018), the bytes the runner spills to the artifact store
(ADR-0017), an integrity flag (ADR-0027), and a run exported to a tracking
server (ADR-0022). Until 0.5.0 all of it lived in
`agentic_evalkit/reporters/base.py`, next to the `Reporter` protocol, because
the report boundary was the first place it was needed.

By 0.4.1 that placement had inverted the dependency graph. Twelve modules
outside the reporters package imported redaction from it: `runner`,
`checkpoints`, `helm`, `graders.judge`, `graders.measure`, `integrity.flags`,
the three `integrations` modules, and `cli.experiments`, `cli.reports` and
`cli.runs`. A static analysis of `3c7f9a1` found the reporters package
reachable from 12 of the other 16 module groups in the repository (75%), most
of which never write a report. Two of the importers, `runner` and
`graders.judge`, imported the private `_resolve_redaction_policy`.

The placement also bred copies. The string-level substitution lived in the
report writers, privately as `_redact_string` and, from ADR-0022 on, publicly
as `redact_text`, so a module that was not a reporter had to depend on the
reporters to reuse it. Four modules re-implemented it instead:
`EvalRunner._redact`, the loop inside
`graders.judge.prepare_candidate_output_text`, `cli.experiments._error_text`
and the per-line loop in `helm.run_helm`. ADR-0018 recorded the precedent
explicitly (its Decision, item 1, and its first Alternative): import the
public policy, re-implement the substitution locally, never import the
private helper. Five copies of the rule that decides what a secret looks like
is four places for the marker or the matching to drift. One copy had already
drifted in order: `_error_text` truncated before redacting, the order
ADR-0018 forbids because a cut can split a secret and let its remainder
through.

## Decision

- Redaction is its own package, `agentic_evalkit.redaction`, with two
  modules:
  - `redaction.policy` declares what a secret is: `RedactionPolicy`,
    `DEFAULT_REDACTION_POLICY`, and `resolve_redaction_policy`, the shared
    normalizer for the deprecated `redaction_policy=None` spelling (renamed
    from the private `_resolve_redaction_policy`, since two packages call it).
  - `redaction.scrub` applies a policy: `apply_redaction` to a whole
    `EvalRunResult`, `redact_text` to one free-standing string. The per-field
    sweep helpers moved verbatim and stay private.
- The package's public surface is `RedactionPolicy`,
  `DEFAULT_REDACTION_POLICY`, `apply_redaction` and `redact_text`, exported
  from `agentic_evalkit.redaction`. `resolve_redaction_policy` is importable
  from `redaction.policy` but not re-exported: it exists for the `None`
  deprecation window and is removed with it. Both were removed in 0.5.0.
- The package imports only the standard library, pydantic,
  `agentic_evalkit.models` and itself. It is a leaf anything may depend on.
- Every module outside the reporters package that needs redaction imports
  it from `agentic_evalkit.redaction`. Within `src/agentic_evalkit`, only the
  CLI, which writes report files, imports `agentic_evalkit.reporters`.
- Every string-level redaction in the package calls `redact_text`. The four
  local copies of the substitution loop are deleted, and
  `cli.experiments._error_text` now redacts before it truncates. This
  replaces the implementation note in ADR-0018's Decision (item 1) and its
  first Alternative. ADR-0018's decisions about which judge request fields
  are redacted, the truncation bound and its unit, and the marker format are
  unchanged.
- The four public names stay importable from `agentic_evalkit.reporters` and
  `agentic_evalkit.reporters.base` as re-exports of the same objects, so code
  written against 0.4.x keeps working. The private helpers that moved are not
  aliased.
- The report-boundary invariant does not move. Every persisted report format
  goes through `apply_redaction` exactly once, and `REPORTER_FORMATS` and the
  hand-maintained `REDACTION_ROUTED_FORMATS` stay side by side in
  `agentic_evalkit.reporters`, where a new format is registered.

## Alternatives

1. **A single `agentic_evalkit/redaction.py` at the package root.** Rejected:
   the root package already holds the runner and is the most connected
   node in the module graph. Grouping redaction with it would hide the
   decoupling this change exists to make, and the one file would mix the
   policy declaration that constructors need with the run sweep only
   exporters need.
2. **Leave redaction in `reporters.base` and only drop the underscore from
   the shared helper.** Rejected: it fixes the private import and nothing
   else. The runner, graders, integrity audit and exporters would still
   depend on the report writers to scrub a string.
3. **Move the policy into `agentic_evalkit.models`.** Rejected: the models
   package is the immutable wire-contract kernel (ADR-0002). A regex sweep
   with a deprecation warning is behaviour, not a contract, and a
   `RedactionPolicy` is a caller setting, not a record that crosses a
   boundary.
4. **Deprecate the reporters import paths with a warning.** Rejected for
   now: the reporters package is a legitimate consumer of redaction, and a
   re-export of the same object costs nothing. A later release may deprecate
   the paths if they start to mislead.

## Consequences

- Behaviour is unchanged apart from one hardening: an experiment arm's error
  text is redacted before it is cut to 4000 characters, so a secret that
  straddles the cut is redacted whole instead of leaving a fragment.
- The reporters package is a dependency of the CLI and of nothing else in
  `src/`. The runner, graders, checkpoints, integrity audit and exporters
  depend on a leaf package that depends only on the model kernel.
- There is one implementation of the substitution and one copy of the
  `"[REDACTED]"` marker. A change to either now happens in one place.
- A new egress path imports `redact_text` or `apply_redaction` from
  `agentic_evalkit.redaction`. A module outside the CLI that imports the
  reporters package fails CI, and the fix is to import from the redaction
  package.
- `RedactionPolicy.__module__` is now `agentic_evalkit.redaction.policy`.
  Nothing in this package serializes class paths. Pickles that reference the
  old path still load, through the re-export.

## Validation

- `tests/contract/test_redaction_boundary.py::test_redaction_imports_only_the_standard_library_pydantic_and_models`
  -- an AST scan of `src/agentic_evalkit/redaction/` that fails on any import
  outside the standard library, pydantic, the model kernel and the package
  itself.
- `tests/contract/test_redaction_boundary.py::test_only_the_cli_imports_the_reporters_package`
  -- an AST scan of `src/agentic_evalkit/` that fails when a module outside
  `reporters/` and `cli/` imports the reporters package in any spelling.
- `tests/contract/test_redaction_boundary.py::test_the_scan_sees_each_import_form`
  -- proves the scan resolves absolute, relative and `from package import
  module` spellings, so it cannot pass by going blind.
- `tests/contract/test_redaction_boundary.py::test_the_old_import_paths_still_resolve_to_the_same_objects`
  -- every public name is the same object at `agentic_evalkit.redaction`,
  `agentic_evalkit.reporters` and `agentic_evalkit.reporters.base`.
- `tests/contract/test_redaction_enumeration.py` and
  `tests/contract/test_integration_redaction.py` pass unchanged in substance:
  every report format and every external sink still routes through the one
  redaction pass.
- `tests/unit/reporters/test_redaction_policy.py`,
  `tests/unit/test_spill_redaction.py` and `tests/unit/graders/test_judge.py`
  pass against the moved code and the shared `redact_text`.
- `tests/unit/cli/test_experiments_error_text.py` -- a secret that straddles
  the 4000-character cut in an arm's error text is redacted whole.

## Supersession

A change to what the redaction package may import, to its public names, or
to which packages may import the reporters package must supersede this ADR
with a new one. Removing the `redaction_policy=None` spelling removes
`resolve_redaction_policy` with it and needs no new ADR. ADR-0018 keeps its
standing decisions on judge redaction scope, bound and marker; only its note
on re-implementing the substitution locally is replaced here.
