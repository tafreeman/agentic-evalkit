"""Checks that every ADR has the required shape, and that ADRs agree with
each other (plan Task 15 Step 1, design section 16).

An ADR ("Architecture Decision Record") is a short markdown document under
`docs/adr/` that records one architectural decision: the context that
prompted it, what was decided, what alternatives were rejected, and how the
decision was validated. This module *verifies* the ADR log already
committed under `docs/adr/` (``REQUIRED_ADR_PREFIXES`` below names each
accepted ADR, and a completeness check below confirms that tuple matches
the files actually committed); it never edits ADR content itself. Every
ADR must follow the same required seven-heading template (Status, Context,
Decision, Alternatives, Consequences, Validation, Supersession) and have
its Status set to `Accepted` -- the project's plan required every ADR to be
written and committed before the production code it governs, so by the
time that code ships, its ADR should already exist and already be
accepted. If any check here fails, that means a real ADR is malformed or
inconsistent -- don't weaken this test to make the failure go away; go fix
the ADR instead.
"""

import re
from pathlib import Path

import pytest

ADR_DIR = Path("docs/adr")

#: Every accepted ADR this suite enforces, in filename-prefix order: the
#: nine ADRs design section 16 and the plan's ADR/task table require (Task
#: 1-10 committed them with these exact numeric prefixes), plus 0010
#: (offline dataset contract -- makes the CLI's --offline flag actually
#: guarantee no network calls, everywhere it is accepted), 0011 (offline
#: resolution cache -- lets --offline mode reuse a dataset previously
#: fetched online instead of failing), 0012 (grounded-citation probe --
#: checks whether an answer's citations are real, complete, and not
#: overreaching), 0013 (contamination metadata and canaries -- tracking
#: and detecting whether benchmark data may have leaked into a model's
#: training data), 0014 (SWE-bench Docker harness executor -- runs the
#: SWE-bench coding benchmark inside Docker containers), 0015
#: (environment/code fingerprints gate comparability -- checksums
#: identifying the exact environment and code version decide whether two
#: runs may be fairly compared), 0016 (cluster-robust intervals for
#: repeated attempts -- statistically correct confidence intervals when
#: the same sample is attempted more than once), 0017 (grade before
#: spilling large outputs -- grading must see the full output before an
#: oversized one gets swapped out for a stored reference), 0018 (redact
#: and bound judge candidate output -- strip secrets from, and cap the
#: size of, the system-under-test's output before it is sent to an LLM
#: judge), 0019 (retract unshipped entry-point plugin discovery --
#: formally remove a plugin-loading feature that was built but never
#: actually wired up to anything), 0020 (Wilson lower-bound judge
#: floor, response envelope, and gating-scoped probe -- a stricter
#: statistical bar before a judge may gate a release, a structured way for
#: a judge to report refusal/error instead of just failing outright, and
#: skipping an expensive bias-check probe when its result would not
#: actually be used), 0021 (MCP stdio execution target -- a fourth
#: built-in adapter that evaluates a tool behind any MCP stdio server by
#: spawning the server fresh for every sample and making exactly one
#: tools/call), 0022 (host-platform integration boundary -- the rules
#: for exporting a run into somebody else's system, principally that
#: redaction is applied exactly once on the way out and that no host
#: library is ever a required dependency), and 0023 (MCP handshake-era
#: protocol revision -- the MCP client proposes the newest protocol
#: revision that still uses the `initialize` handshake, and deliberately
#: stops short of the later handshake-free revisions it does not
#: implement, because advertising an unimplemented protocol version
#: misinforms every peer that negotiates with it), and 0024 (judge
#: calibration measurement -- the package measures a judge against
#: hand-labeled answers and writes the calibration artifact itself, so a
#: judge can earn gating authority instead of the gate being able only to
#: reject one nobody had any way to prove; also records that a calibration
#: too thin to gate is still written out rather than refused, and moves
#: `judge_authority` into `graders` so a CLI command can reach it without
#: crossing ADR-0022's outward-only boundary), and 0027 (integrity
#: harness boundary -- pure detectors that audit a finished run for
#: known-fix lookups, test edits and grader exploits; a flagged run
#: grades UNAVAILABLE, never FAIL, and is wired only through a hard
#: gate), and 0029 (redaction package boundary -- secret-scrubbing lives
#: in its own package that depends only on the model kernel, and within
#: the package only the CLI imports the report writers), and 0031 (MCP servers
#: with no handshake -- supersedes 0023's limit to handshake revisions). Each
#: prefix matches exactly one file under docs/adr/.
REQUIRED_ADR_PREFIXES = (
    "0001",
    "0002",
    "0003",
    "0004",
    "0005",
    "0006",
    "0007",
    "0008",
    "0009",
    "0010",
    "0011",
    "0012",
    "0013",
    "0014",
    "0015",
    "0016",
    "0017",
    "0018",
    "0019",
    "0020",
    "0021",
    "0022",
    "0023",
    "0024",
    "0025",
    "0026",
    "0027",
    "0028",
    "0029",
    "0030",
    "0031",
)

#: The six section headings every ADR must contain beyond its "## Status"
#: line, matching design section 16: "Each ADR records context, decision,
#: alternatives, consequences, validation evidence, and supersession
#: policy" -- "supersession" means the rule for how and when a later ADR
#: is allowed to replace this decision.
REQUIRED_HEADINGS = (
    "## Context",
    "## Decision",
    "## Alternatives",
    "## Consequences",
    "## Validation",
    "## Supersession",
)

#: Decisions this package's ADRs must never contradict: the ADR-0001
#: dependency boundary (this package must never import from ARP,
#: agentic-tools, or EK -- three separate, sibling systems -- and may only
#: exercise a system under test through the public `ExecutionTarget`
#: protocol) and the ADR-0003 Hugging Face baseline (the Hugging Face
#: dataset provider ships in the base install rather than as an optional
#: extra, and never runs remote code).
_DEPENDENCY_BOUNDARY_MARKERS = (
    "imports no modules from ARP",
    "ExecutionTarget",
)
_HUGGING_FACE_BASELINE_MARKERS = (
    "base install ships two built-in dataset providers",
    "not behind an optional extra",
)


def _normalize_whitespace(text: str) -> str:
    """Collapse runs of whitespace (including line-wrap newlines) to one space.

    ADR prose wraps markers like "not behind an\\n  optional extra" across
    lines; comparing against the normalized text lets a marker match
    regardless of where Markdown line-wrapping happens to fall.
    """
    return re.sub(r"\s+", " ", text)


#: Phrases that would directly contradict the dependency-boundary or
#: Hugging-Face-baseline decisions if found in any ADR body. None of these
#: may appear anywhere in any committed ADR.
_CONTRADICTING_PHRASES = (
    "may import agentic_v2",
    "may import executionkit",
    "may import tools.agents",
    "huggingface is an optional extra",
    "huggingface support requires an extra",
    "trust_remote_code=true",
)


def _find_adr_path(prefix: str) -> Path:
    matches = sorted(ADR_DIR.glob(f"{prefix}-*.md"))
    assert len(matches) == 1, (
        f"expected exactly one ADR file with prefix {prefix!r} under {ADR_DIR}, found {matches}"
    )
    return matches[0]


@pytest.fixture(scope="module")
def adr_paths() -> dict[str, Path]:
    """Map each required ADR prefix to its resolved file path."""
    return {prefix: _find_adr_path(prefix) for prefix in REQUIRED_ADR_PREFIXES}


@pytest.mark.parametrize("prefix", REQUIRED_ADR_PREFIXES)
def test_adr_file_exists(prefix: str, adr_paths: dict[str, Path]) -> None:
    assert adr_paths[prefix].is_file()


@pytest.mark.parametrize("prefix", REQUIRED_ADR_PREFIXES)
def test_adr_status_is_accepted(prefix: str, adr_paths: dict[str, Path]) -> None:
    text = adr_paths[prefix].read_text(encoding="utf-8")
    # "## Status" is followed (after a blank line) by exactly the word
    # "Accepted" on its own line, per every existing ADR's structure.
    status_match = re.search(r"^## Status\s*\n+\s*(\S+)", text, flags=re.MULTILINE)
    assert status_match is not None, f"{adr_paths[prefix]} has no '## Status' section"
    assert status_match.group(1) == "Accepted", (
        f"{adr_paths[prefix]} status is {status_match.group(1)!r}, expected 'Accepted'"
    )


@pytest.mark.parametrize("prefix", REQUIRED_ADR_PREFIXES)
def test_adr_has_all_required_headings(prefix: str, adr_paths: dict[str, Path]) -> None:
    text = adr_paths[prefix].read_text(encoding="utf-8")
    missing = [heading for heading in REQUIRED_HEADINGS if heading not in text]
    assert missing == [], f"{adr_paths[prefix]} is missing headings: {missing}"


@pytest.mark.parametrize("prefix", REQUIRED_ADR_PREFIXES)
def test_adr_headings_appear_in_canonical_order(prefix: str, adr_paths: dict[str, Path]) -> None:
    """Context/Decision/Alternatives/Consequences/Validation/Supersession, in that order."""
    text = adr_paths[prefix].read_text(encoding="utf-8")
    positions = [text.index(heading) for heading in REQUIRED_HEADINGS]
    assert positions == sorted(positions), (
        f"{adr_paths[prefix]} headings are not in the canonical order {REQUIRED_HEADINGS}"
    )


def test_no_adr_contradicts_dependency_or_baseline_decisions(
    adr_paths: dict[str, Path],
) -> None:
    """No committed ADR may contain text that contradicts ADR-0001 (the
    dependency boundary) or ADR-0003 (the Hugging Face baseline)."""
    violations: list[str] = []
    for prefix, path in adr_paths.items():
        lowered = _normalize_whitespace(path.read_text(encoding="utf-8").lower())
        for phrase in _CONTRADICTING_PHRASES:
            if phrase in lowered:
                violations.append(f"{path} (ADR {prefix}) contains contradicting phrase {phrase!r}")
    assert violations == []


def test_adr_0001_states_the_dependency_boundary(adr_paths: dict[str, Path]) -> None:
    text = _normalize_whitespace(adr_paths["0001"].read_text(encoding="utf-8"))
    missing = [marker for marker in _DEPENDENCY_BOUNDARY_MARKERS if marker not in text]
    assert missing == [], f"docs/adr/0001-standalone-boundary.md is missing markers: {missing}"


def test_adr_0003_states_the_hugging_face_baseline(adr_paths: dict[str, Path]) -> None:
    text = _normalize_whitespace(adr_paths["0003"].read_text(encoding="utf-8"))
    missing = [marker for marker in _HUGGING_FACE_BASELINE_MARKERS if marker not in text]
    assert missing == [], (
        f"docs/adr/0003-provider-plugins-and-hugging-face-baseline.md is missing markers: {missing}"
    )


#: Word-form numbers docs prose may use for the ADR count claim.
NUMBER_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "twenty-one": 21,
    "twenty-two": 22,
    "twenty-three": 23,
    "twenty-four": 24,
    "twenty-five": 25,
    "twenty-six": 26,
    "twenty-seven": 27,
    "twenty-eight": 28,
    "twenty-nine": 29,
    "thirty": 30,
    "thirty-one": 31,
}


def _committed_adr_prefixes() -> tuple[str, ...]:
    """Numeric prefixes of every ADR file actually committed under docs/adr/."""
    return tuple(sorted(path.name[:4] for path in ADR_DIR.glob("[0-9][0-9][0-9][0-9]-*.md")))


def test_required_prefixes_cover_every_committed_adr_file() -> None:
    """``REQUIRED_ADR_PREFIXES`` must always match the ADR log exactly --
    it can never fall behind.

    Whenever a new file is added under docs/adr/, its prefix must be added
    to the tuple above in the same change. Otherwise every shape/status/
    heading check in this module would silently skip the new ADR instead
    of actually checking it.
    """
    assert _committed_adr_prefixes() == REQUIRED_ADR_PREFIXES


def test_landing_page_adr_claims_match_committed_adr_count() -> None:
    """docs/index.md's ADR count -- both the numeric "stat tile" and the
    prose sentence -- must stay in sync with what's actually committed
    under docs/adr/.

    A "stat tile" is a small box on the landing page showing a number next
    to a label (here, a count next to the word "ADRs"). The 2026-07-08
    audit found the public landing page still claiming nine ADRs (the stat
    tile read "9", and the prose read "0001 through 0009") even though
    0010-offline-dataset-contract.md had already landed. Both claims are
    derived here directly from the committed file listing, so that kind of
    undercount cannot silently happen again. CLAUDE.md repeats the same
    range claim but is gitignored (never committed to the repo), so a
    fresh CI checkout has no copy of it to check against.
    """
    prefixes = _committed_adr_prefixes()
    count = len(prefixes)
    index = Path("docs/index.md").read_text(encoding="utf-8")

    tile = re.search(
        r'<div class="stat-value">(\d+)</div>\s*<div class="stat-label">ADRs</div>',
        index,
    )
    assert tile is not None, "docs/index.md: ADR stat tile not found"
    assert int(tile.group(1)) == count, (
        f"docs/index.md ADR stat tile says {tile.group(1)}; docs/adr/ ships {count}"
    )

    prose = re.search(r"([\w-]+) architecture decision records, 0001 through (\d{4})", index)
    assert prose is not None, "docs/index.md: ADR-index prose claim not found"
    assert NUMBER_WORDS.get(prose.group(1).lower()) == count, (
        f"docs/index.md prose says {prose.group(1)!r} architecture decision records; "
        f"docs/adr/ ships {count}"
    )
    assert prose.group(2) == prefixes[-1], (
        f"docs/index.md prose says the ADR log ends at {prose.group(2)}; "
        f"the last committed ADR is {prefixes[-1]}"
    )
