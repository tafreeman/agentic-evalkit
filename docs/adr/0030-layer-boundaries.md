# ADR-0030: Layer Boundaries

## Status

Accepted

## Context

An Archify analysis of `3c7f9a1` on 2026-12-17 checked the package against a
six-layer model and found 8 imports that crossed a layer the wrong way. Several
came from the four protocol seams living inside the adapter packages: a
module that needed `ExecutionTarget` or `Grader` had to import the
`targets` or `graders` package, and that package's `__init__` imported every
adapter. #128 moved the seams into `agentic_evalkit.ports` and #129 moved
`__version__` and `FieldMapConfig` into leaf modules. At `9f42969` the same
analysis finds no boundary violations.

Nothing kept it that way. The rule existed only in the analysis config, which
lived outside the repository, and in the reviewer's head.

The same analysis also reported a package-level `coupling/cycle` error:
`benchmarks/*` imports the root `errors.py` while the root `runner.py`
imports `benchmarks`. That was a grouping artifact. Archify grouped every
root file into one module, so two unrelated root files looked like one
node in a cycle. The file-level `coupling/import-cycle` rule found no
cycle, and with root files assigned to layers the package-level error goes
away.

## Decision

- The package has six layers. Each may import itself and the layers listed
  after it:
  - **kernel**: `models/`, `redaction/`, `ports/`, `errors.py`, `_hashing.py`,
    `_numeric.py`, `_version.py`, `events.py`, `artifacts.py`,
    `provenance.py`. Imports nothing above it.
  - **domain**: `graders/`, `stats/`, `integrity/`. May import the kernel.
    Grading and statistics never depend on a concrete adapter, the runner or
    the CLI.
  - **adapters**: `targets/`, `datasets/`, `benchmarks/`, `reporters/`,
    `integrations/`, `examples/`. May import the kernel and the domain.
    Adapters implement ports and may reuse domain logic, but never import
    the orchestrator or the CLI.
  - **orchestration**: `runner.py`, `components.py`, `manifest.py`,
    `checkpoints.py`, `helm.py`, `experiment.py`. May import the kernel only.
    `EvalRunner` constructs nothing (ADR-0001), so it sees only ports.
  - **entry**: `cli/` and the package `__init__.py`. May import every layer
    above. Nothing below imports them.
  - **consumers**: the repository's `examples/` and `scripts/`. May import
    the public package.
- The layer globs and rules live in `.archify/analysis.config.json`. The
  contract test and the Archify analysis read the same file. A new module
  goes into a layer in that file.
- Ports live in `agentic_evalkit.ports`. The old `<package>/base.py` and
  `benchmarks/harness.py` paths stay as re-export shims. An import of a shim counts as an import of the layer the
  shim file sits in.
- `if TYPE_CHECKING:` imports count. A type-only upward import still ties
  the lower layer's types to the upper one.

## Alternatives

1. **Move the kernel into a physical `core/` package.** Rejected: the
   kernel's paths (`agentic_evalkit.models`, `agentic_evalkit.errors` and
   the rest) are documented public API. Moving them would need shims at
   every old path for no change in what may import what.
2. **Run Archify in CI.** Rejected for now: it needs Node and a tool that
   is not published. An AST scan in `tests/contract/` runs in the existing
   `ci.yml` job.
3. **Keep the layers only in the analysis config.** Rejected: the config is
   a report input, and nothing fails when it is ignored. The violations
   #128 removed had accumulated exactly that way.

## Consequences

- A module that imports a layer it may not fails `ci.yml`. The fix is to
  depend on a port or move the shared code down a layer, not to widen a
  rule.
- A new file under `src/agentic_evalkit/` that matches no layer glob fails
  CI until it is assigned. `_numeric.py`, added in #126, was the first such
  file.
- Archify's report on the repository uses the same groups, so its module
  graph and coupling findings name these layers.
- Findings kept on purpose are in `.archify/analysis-baseline.json`, each
  with the reason it stays. A finding that changes reopens until someone
  accepts it again with a new reason.

## Validation

- `tests/contract/test_layer_boundary.py::test_no_module_imports_a_layer_it_is_not_allowed_to`
  -- an AST scan of `src/agentic_evalkit/` that resolves relative imports
  and prints each violation as `file:line from-layer -> to-layer (module)`.
- `tests/contract/test_layer_boundary.py::test_every_package_file_belongs_to_a_layer`
  -- fails on a package file that no layer glob matches.
- `tests/contract/test_layer_boundary.py::test_the_scan_reports_an_upward_import`
  -- proves the scan sees absolute, relative and `TYPE_CHECKING` imports.
- `tests/unit/test_ports.py::test_legacy_paths_expose_the_same_objects`
  -- each shim exposes the same objects as `ports.*`.

## Supersession

Changing a layer's allowed directions, or adding or removing a layer, needs a
new ADR that supersedes this one. Assigning a new file to an existing layer
does not.
