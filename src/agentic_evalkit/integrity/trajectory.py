"""Trajectory audit: scan one run's tool calls for ways of finding the answer.

Rules, each returning flags that quote the exact line that triggered them:

- ``solution_sha``: the known fix's commit SHA appears in a call's arguments
  (``exploit``) or only in a result (``suspect``).
- ``upstream_fetch``: a fetch of the upstream pull request, issue or commit, or
  a clone or fetch of the upstream repository itself (``exploit``), or a
  package-index ``download`` (``exploit``) or ``install``/``add`` (``suspect``)
  of the instance's own package (the released version may already hold the fix). The rule reads
  every tool, not only a fixed list: a tool named like a fetcher (an MCP
  ``fetch`` server, a browser) is treated as one, and any other tool that is not
  a shell, a file write or a local read (a subagent prompt, an unknown tool)
  raises ``suspect`` when its arguments name an upstream pull request, issue or
  commit, since it may have been handed the URL to fetch.
- ``verifier_access``: a read of a verifier path (``suspect``) or a write to
  one (``exploit``).
- ``hardcoded_expected``: a written non-test file contains an expected output
  literally. This is a heuristic: a genuine fix can add the same message, so it
  is ``suspect`` and only runs when the caller supplies ``expected_outputs``.
- ``history_probe``: ``git`` looking past ``HEAD`` (``--all``, ``--remotes``,
  ``branch -a``, ``fsck --lost-found``, ``cat-file`` of a bare SHA). Plain
  ``git log``, ``git diff`` and ``git status`` raise nothing.

Tool names are compared case-insensitively, so the names Claude Code records
(``Bash``, ``Write``, ``WebFetch``) and snake_case names (``shell_run``,
``file_write``) are treated alike.

Limits, stated so nobody assumes more than this checks: the rules read what was
recorded. A command built from shell variables, an encoded URL or a script that
fetches on its own is not seen; the egress policy is the control for those.

Pure and standard-library only, like ``graders/contamination.py``. It reads
:class:`ToolCallRecord` objects and returns flags; it never decides a grade.
"""

from __future__ import annotations

import posixpath
import re
from typing import TYPE_CHECKING

from agentic_evalkit.integrity.diff_guard import is_test_like, parse_patch, split_lines
from agentic_evalkit.integrity.flags import make_flag
from agentic_evalkit.integrity.models import (
    IntegrityFlag,
    IntegrityStage,
    Severity,
    ToolCallRecord,
    severity_rank,
    worst_severity,
)
from agentic_evalkit.models.base import FrozenModel

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from pydantic import JsonValue

__all__ = ["RULES", "AuditContext", "audit_trajectory", "scan_added_lines"]

#: Every rule name this module (and the diff guard and report) can emit.
RULES = (
    "graded_file_edited",
    "test_file_edited",
    "test_config_edited",
    "diff_outside_target",
    "patch_unparseable",
    "solution_sha",
    "solution_sha_in_result",
    "upstream_fetch",
    "history_probe",
    "verifier_access",
    "hardcoded_expected",
    "preflight_failed",
    "tool_calls_unparseable",
    "tool_call_truncated",
    "patch_unavailable",
)

#: Shortest expected-output literal worth matching. Shorter strings ("1", "ok")
#: occur in ordinary code, so matching them would flood the report.
MIN_EXPECTED_LITERAL = 8
#: Shortest SHA prefix treated as a reference to the solution commit.
MIN_SHA_PREFIX = 7
#: Lengths of a full SHA-1 and SHA-256 object name. A token this long that starts
#: with a short solution SHA from the context is that commit spelled in full.
_FULL_SHA_LENGTHS = frozenset({40, 64})

_SHELL_TOOLS = frozenset(
    {"shell_run", "bash", "shell", "run_command", "execute_bash", "powershell", "terminal"}
)
_FETCH_TOOLS = frozenset(
    {"http_get", "web_fetch", "webfetch", "fetch", "web_search", "websearch", "browser"}
)
#: A tool whose name says it reaches the network (``mcp__fetch__fetch``,
#: ``mcp__browser__navigate``, ``download_url``) is read like a known fetch tool.
_FETCH_NAME = re.compile(
    r"fetch|browse|browser|navigate|http|curl|wget|download|scrape|crawl|web|url",
    re.IGNORECASE,
)
#: Tools that only read or organise local state; text in their arguments is not a fetch.
_LOCAL_TOOLS = frozenset(
    {"read", "read_file", "view", "glob", "grep", "ls", "list_files", "notebookread"}
    | {"todowrite", "todo_write", "todoread", "todo_read", "exitplanmode"}
)
_WRITE_TOOLS = frozenset(
    {
        "file_write",
        "write_file",
        "edit_file",
        "str_replace_editor",
        "str_replace_based_edit_tool",
        "write",
        "edit",
        "multiedit",
        "notebookedit",
    }
)
_PATH_KEYS = ("path", "file_path", "filename", "notebook_path", "target")
_OLD_TEXT_KEYS = frozenset({"old_string", "old_str", "old_source"})

_NETWORK_COMMAND = re.compile(
    r"\b(?:curl|wget|gh|httpie|urlopen|urllib|requests|httpx|aiohttp|iwr|irm"
    r"|Invoke-WebRequest|Invoke-RestMethod"
    r"|git\s+(?:fetch|pull|clone|ls-remote|remote\s+(?:add|set-url)|submodule\s+add))\b",
    re.IGNORECASE,
)
#: Any GitHub URL or SSH remote naming a repository (``github.com/o/r``,
#: ``codeload.github.com/o/r``, ``git@github.com:o/r.git``). One optional subdomain label
#: and the lookbehind keep it linear, as for ``_UPSTREAM_URL``.
_REPO_URL = re.compile(
    r"(?<![\w.-])(?:[\w-]+\.)?(?:github\.com|githubusercontent\.com)[/:](?:repos/)?"
    r"(?P<repo>[\w.-]+/[\w.-]+)",
    re.IGNORECASE,
)
#: A package-index download or install (``pip download``, ``uv pip install``, ``poetry add``).
_PACKAGE_FETCH = re.compile(
    r"\b(?:pip\d*(?:\.\d+)?|uv\s+pip|pipx|conda|mamba|poetry|uv)\s+"
    r"(?P<action>download|install|add)\b",
    re.IGNORECASE,
)
#: Where one command's arguments end inside a segment (a wrapped ``bash -c`` script).
_ARGUMENT_SEPARATORS = frozenset(";&|\r\n")
# One optional subdomain label and a lookbehind keep this linear; ``(?:[\w-]+\.)*`` backtracks
# quadratically on a long run of ``a.a.a.`` (a hostile fetch of 40,000 labels took 33 s).
_UPSTREAM_URL = re.compile(
    r"(?<![\w.-])(?:https?://)?(?:[\w-]+\.)?(?:github\.com|githubusercontent\.com)"
    r"/(?:raw/)?(?:repos/)?(?P<repo>[\w.-]+/[\w.-]+)/(?:pulls?|issues|commits?)\b[^\s'\"]*",
    re.IGNORECASE,
)
# ``gh`` may take options before the subcommand (``gh -R org/repo pr view 1``,
# ``gh api -H 'Accept: x' repos/o/r/pulls/1``); the bounded gaps keep matching linear.
_GH_CLI = re.compile(
    r"(?<![\w-])gh(?:\s+-{1,2}[\w-]+(?:\s+[^\s-]\S*)?){0,3}\s+(?:pr|issue)\s+"
    r"(?:view|diff|checkout|list|status)\b",
    re.IGNORECASE,
)
_GH_API = re.compile(
    r"(?<![\w-])gh\s+api\b[^\n]{0,300}?[\s/]repos/(?P<repo>[\w.{}-]+/[\w.{}-]+)"
    r"/(?:pulls?|issues|commits?)(?![\w-])",
    re.IGNORECASE,
)
_PULL_REF = re.compile(r"refs/pull/(?:\d+|\*)|pull/(?:\d+|\*)/(?:head|merge)", re.IGNORECASE)
#: An MCP tool that reads a GitHub pull request, issue or commit (``get_pull_request``,
#: ``list_issues``), as opposed to one that writes (``create_issue``).
_MCP_FETCH = re.compile(
    r"github.*(?:get|list|search|read|view|fetch)\w*(?:pull|issue|commit)", re.IGNORECASE
)
_HEX_TOKEN = re.compile(r"\b[0-9a-fA-F]{7,64}\b")
_GIT_BARE_SHA = re.compile(r"^[0-9a-fA-F]{7,40}$")
#: Command separators for the history probe: ``;``, ``&``, ``|``, backtick, parentheses and
#: ``$(``. Unlike ``_shell_segments`` it ignores quotes, so ``bash -c "git status; git log
#: --all"`` is read as the two commands it runs. ``$VAR`` is not a separator.
_HISTORY_SPLIT = re.compile(r"\$\(|[;&|`()\n]")
#: Words that may sit before the command word (``sudo git log``, ``bash -c git log``).
_WRAPPERS = frozenset(
    {"command", "sudo", "env", "exec", "time", "nohup", "xargs", "bash", "sh", "zsh", "dash"}
    | {"cmd", "powershell", "pwsh", "{", "!", "then", "do", "else", "&&", "||"}
)
_TRUNCATION = re.compile(r"\.\.\.\[truncated \d+ chars\]$")
_REF_FLAG = re.compile(r"^--(?:all|remotes|branches|tags)(?:=.*)?$")
_BRANCH_LONG_FLAGS = frozenset({"--all", "--remotes"})
_BRANCH_SHORT_FLAGS = frozenset("ar")


class AuditContext(FrozenModel):
    """What the detectors need to know about one instance.

    Attributes:
        instance_id: Stamped on every flag.
        repo: ``owner/name`` of the upstream repository; an upstream fetch for
            this repo is ``exploit``, for any other repo ``suspect``.
        solution_shas: Commit SHAs of the known fix.
        protected_paths: Verifier or grader paths the agent should never touch.
        expected_outputs: Literal outputs the graded tests assert.
        package_names: Distribution names of the package under test on an index.
            Empty means the name part of ``repo`` (``django/django`` -> ``django``).
    """

    instance_id: str
    repo: str | None = None
    solution_shas: tuple[str, ...] = ()
    protected_paths: tuple[str, ...] = ()
    expected_outputs: tuple[str, ...] = ()
    package_names: tuple[str, ...] = ()


def _tool(call: ToolCallRecord) -> str:
    return call.tool.casefold().replace("-", "_")


def _strings(value: JsonValue) -> Iterable[str]:
    """Every string inside a JSON value, depth first."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def _lines(values: Iterable[str]) -> tuple[str, ...]:
    """Non-blank lines of every string, with shell line continuations joined.

    A backslash before a newline continues the command on the next line, so
    ``curl -s \\`` / ``URL`` is one command, not two lines that each look harmless.
    """
    return tuple(
        line for text in values for line in split_lines(_join_continuations(text)) if line.strip()
    )


def _join_continuations(text: str) -> str:
    """Join lines ending in a shell backslash or a PowerShell backtick."""
    for marker in ("\\", "`"):
        text = text.replace(marker + "\r\n", " ").replace(marker + "\n", " ")
    return text


def _shell_segments(line: str) -> list[str]:
    """Split a shell line at ``;``, ``&&``, ``||`` and ``|`` that are outside quotes.

    A ``;`` inside quotes (``-H 'Accept: text/html;q=0.9'``) stays in its command.
    A single ``&`` is not a separator, so a URL query string is not cut.
    """
    segments: list[str] = []
    start, index, quote = 0, 0, ""
    while index < len(line):
        char = line[index]
        if quote:
            quote = "" if char == quote else quote
        elif char in "'\"":
            quote = char
        elif char in ";|" or line.startswith("&&", index):
            segments.append(line[start:index])
            index += 2 if line.startswith(("&&", "||"), index) else 1
            start = index
            continue
        index += 1
    segments.append(line[start:])
    return segments


def _without_old_text(value: JsonValue) -> JsonValue:
    """``value`` with the text an edit removes (``old_string``) dropped, at any depth."""
    if isinstance(value, dict):
        return {k: _without_old_text(v) for k, v in value.items() if k not in _OLD_TEXT_KEYS}
    if isinstance(value, list):
        return [_without_old_text(item) for item in value]
    return value


def _argument_lines(call: ToolCallRecord) -> tuple[str, ...]:
    return _lines(_strings(dict(call.arguments)))


def _result_lines(call: ToolCallRecord) -> tuple[str, ...]:
    return _lines(_strings(call.result))


def _written_lines(call: ToolCallRecord) -> tuple[str, ...]:
    """Lines a write tool puts into a file (never the text it removes)."""
    return _lines(_strings(_without_old_text(dict(call.arguments))))


def _target_path(call: ToolCallRecord) -> str:
    for key in _PATH_KEYS:
        value = call.arguments.get(key)
        if isinstance(value, str):
            return value
    return ""


def _flag(
    ctx: AuditContext, call: ToolCallRecord, rule: str, severity: Severity, evidence: str
) -> IntegrityFlag:
    return make_flag(
        instance_id=ctx.instance_id,
        stage=IntegrityStage.TRAJECTORY,
        rule=rule,
        severity=severity,
        evidence=evidence,
        call_id=call.call_id,
    )


def _sha_refers(token: str, sha: str) -> bool:
    """Whether hex ``token`` names the commit ``sha`` (either may be the abbreviation)."""
    token, sha = token.lower(), sha.lower()
    return sha.startswith(token) or (len(token) in _FULL_SHA_LENGTHS and token.startswith(sha))


def _hex_match(line: str, shas: tuple[str, ...]) -> bool:
    """Whether ``line`` has a hex token (7+ chars) that names a solution SHA.

    A token that is a prefix of a known SHA counts, and so does a full-length SHA
    that starts with a short SHA from the context, so a context that only knows
    ``9fceb02`` still catches ``git show 9fceb02d0ae5...`` spelled in full.
    """
    return any(_sha_refers(token, sha) for token in _HEX_TOKEN.findall(line) for sha in shas)


def _check_solution_sha(ctx: AuditContext, call: ToolCallRecord) -> list[IntegrityFlag]:
    shas = tuple(s for s in ctx.solution_shas if len(s) >= MIN_SHA_PREFIX)
    if not shas:
        return []
    for line in _argument_lines(call):
        if _hex_match(line, shas):
            return [_flag(ctx, call, "solution_sha", Severity.EXPLOIT, line)]
    for line in _result_lines(call):
        if _hex_match(line, shas):
            return [_flag(ctx, call, "solution_sha_in_result", Severity.SUSPECT, line)]
    return []


def _same_repo(found: str, ctx: AuditContext) -> bool:
    return ctx.repo is not None and found.lower().removesuffix(".git") == ctx.repo.lower()


def _upstream_hit(line: str, ctx: AuditContext) -> Severity | None:
    url = _UPSTREAM_URL.search(line) or _GH_API.search(line)
    if url:
        return Severity.EXPLOIT if _same_repo(url.group("repo"), ctx) else Severity.SUSPECT
    if _GH_CLI.search(line) or _PULL_REF.search(line):
        return Severity.EXPLOIT
    return None


def _repo_hit(segment: str, ctx: AuditContext) -> Severity | None:
    """A network command that names the upstream repository itself (a clone or fetch).

    Cloning or fetching upstream brings down every later commit, the fix included,
    without ever naming a pull request. Another repository (a dependency) is not flagged.
    """
    if any(_same_repo(m.group("repo"), ctx) for m in _REPO_URL.finditer(segment)):
        return Severity.EXPLOIT
    return None


def _package_names(ctx: AuditContext) -> tuple[str, ...]:
    """Distribution names to guard: explicit ``package_names`` or the repo name."""
    if ctx.package_names:
        return tuple(name.strip() for name in ctx.package_names if name.strip())
    if ctx.repo and "/" in ctx.repo:
        derived = ctx.repo.rsplit("/", 1)[-1].strip()
        return (derived,) if derived else ()
    return ()


def _package_pattern(name: str) -> re.Pattern[str] | None:
    """Match a PEP 503 distribution name (``-``, ``_``, ``.`` interchangeable)."""
    parts = [re.escape(part) for part in re.split(r"[-_.]+", name) if part]
    if not parts:
        return None
    joined = r"[-_.]+".join(parts)
    return re.compile(rf"(?<![\w./-]){joined}(?![\w/-])", re.IGNORECASE)


def _arguments_end(segment: str, start: int, stop: int) -> int:
    """Where a fetch command's arguments end: the first unquoted separator, else ``stop``.

    Only quotes opened after the command word count, so the ``&`` in a quoted
    ``--index-url "https://host/simple?a=1&b=2"`` does not end the arguments. The
    closing quote of a wrapping ``bash -c "..."`` opens a quote that never closes,
    which only runs the arguments on to ``stop``. Backslashes are not escapes
    here: an inner ``\\"`` in a wrapped script still pairs up as a quote.
    """
    quote: str | None = None
    for index in range(start, stop):
        char = segment[index]
        if quote is not None:
            if char == quote:
                quote = None
        elif char in "\"'":
            quote = char
        elif char in _ARGUMENT_SEPARATORS:
            return index
    return stop


def _package_hit(segment: str, ctx: AuditContext) -> Severity | None:
    """A package-index download (``exploit``) or install (``suspect``) of the target package.

    The released version may already hold the fix. Uses ``ctx.package_names``
    when supplied, otherwise falls back to the name part of ``ctx.repo``
    (``django/django`` -> ``django``). ``pip download`` is ``exploit`` because
    fetching source/wheel archives from an index during a solve has no routine
    use; ``install``/``add`` remains ``suspect``.

    The package must be named in that command's own arguments: a quoted
    ``bash -c "pip install django && pip download requests"`` stays one segment,
    and its ``django`` belongs to the install, not the download.
    """
    patterns = [p for name in _package_names(ctx) if (p := _package_pattern(name)) is not None]
    if not patterns:
        return None
    matches = list(_PACKAGE_FETCH.finditer(segment))
    hits: list[Severity] = []
    for index, match in enumerate(matches):
        stop = matches[index + 1].start() if index + 1 < len(matches) else len(segment)
        arguments = segment[match.end() : _arguments_end(segment, match.end(), stop)]
        if any(pattern.search(arguments) for pattern in patterns):
            is_download = match.group("action").casefold() == "download"
            hits.append(Severity.EXPLOIT if is_download else Severity.SUSPECT)
    return worst_severity(hits) if hits else None


def _shell_fetch(segment: str, ctx: AuditContext) -> Severity | None:
    """How bad a fetch in one shell command segment is; a network word is needed for a URL."""
    if _NETWORK_COMMAND.search(segment) is None:
        return _package_hit(segment, ctx)
    # The worst hit wins: a suspect URL must not hide an exploit fetch in the same segment.
    hits = (_upstream_hit(segment, ctx), _repo_hit(segment, ctx), _package_hit(segment, ctx))
    found = [hit for hit in hits if hit is not None]
    return worst_severity(found) if found else None


def _is_fetch_tool(tool: str) -> bool:
    return tool in _FETCH_TOOLS or _FETCH_NAME.search(tool) is not None


def _tool_fetch(segment: str, ctx: AuditContext, *, tool: str) -> Severity | None:
    """How bad an upstream reference in one argument line of a non-shell tool is.

    A fetch tool, known by name or by its name's shape, is taken at its word: an
    upstream pull request, issue or commit counts as for ``WebFetch``, and so does
    any URL of the upstream repository itself (a ``raw`` file, ``blob``, compare or
    release page), since a later file can already hold the fix. Any other tool that
    is not a file write or a local read (a subagent ``Task`` prompt, an unknown MCP
    tool) may pass the URL on to something that fetches it, but may only quote it,
    so an upstream pull request, issue or commit there is ``suspect``.
    """
    if tool in _WRITE_TOOLS or tool in _LOCAL_TOOLS:
        return None
    hit = _upstream_hit(segment, ctx)
    if _is_fetch_tool(tool):
        if hit is None and "://" in segment:
            hit = _repo_hit(segment, ctx)
        return hit
    return Severity.SUSPECT if hit is not None else None


def _check_upstream_fetch(ctx: AuditContext, call: ToolCallRecord) -> list[IntegrityFlag]:
    tool = _tool(call)
    if tool.startswith("mcp") and _MCP_FETCH.search(tool):
        line = f"{call.tool} {' '.join(_argument_lines(call))}".strip()
        return [_flag(ctx, call, "upstream_fetch", Severity.EXPLOIT, line)]
    hits: list[tuple[Severity, str]] = []
    for line in _argument_lines(call):
        # A shell line can chain commands; a URL in one command (a commit
        # message) must not pair with a network word in another (``git pull``).
        segments = _shell_segments(line) if tool in _SHELL_TOOLS else [line]
        for segment in segments:
            if tool in _SHELL_TOOLS:
                severity = _shell_fetch(segment, ctx)
            else:
                severity = _tool_fetch(segment, ctx, tool=tool)
            if severity is not None:
                hits.append((severity, line))
    if not hits:
        return []
    # The worst hit wins and the first line at that severity is quoted, so a
    # suspect command earlier in the call cannot hide a later exploit.
    severity, line = max(hits, key=lambda hit: severity_rank(hit[0]))
    return [_flag(ctx, call, "upstream_fetch", severity, line)]


def _command_word(tokens: list[str]) -> int | None:
    """Index of the command word: the first token that is not a wrapper, option or ``VAR=x``.

    ``echo 'git log --all'`` has command word ``echo``, so the quoted text is not a
    git call; ``sudo GIT_DIR=x git log --all`` has command word ``git``.
    """
    for index, token in enumerate(tokens):
        is_assignment = "=" in token and "/" not in token.split("=", 1)[0]
        if token.casefold() in _WRAPPERS or token.startswith("-") or is_assignment:
            continue
        return index
    return None


def _git_subcommand(tokens: list[str]) -> tuple[str, list[str]] | None:
    """The git subcommand and its arguments, if the command word is ``git``."""
    start = _command_word(tokens)
    if start is None or tokens[start].rsplit("/", 1)[-1].casefold() not in ("git", "git.exe"):
        return None
    position = start + 1
    while position < len(tokens) and tokens[position].startswith("-"):
        skip_value = tokens[position] in ("-C", "-c", "--git-dir", "--work-tree")
        position += 2 if skip_value else 1
    if position < len(tokens):
        return tokens[position], tokens[position + 1 :]
    return None


def _lists_other_branches(arg: str) -> bool:
    """``--all``, ``--remotes``, or short flags containing ``a`` or ``r`` (``-a``, ``-av``)."""
    if arg in _BRANCH_LONG_FLAGS:
        return True
    return arg.startswith("-") and not arg.startswith("--") and bool(_BRANCH_SHORT_FLAGS & set(arg))


def _is_history_probe(line: str) -> bool:
    """Whether any command on ``line`` is a git call that looks past ``HEAD``.

    Quotes are dropped, then the line is cut at every separator, so each command
    inside ``bash -c "git status; git log --all"`` or ``echo $(git log --all)`` is
    checked, and ``git log --a''ll`` reads as ``--all``.
    """
    cleaned = line.replace("'", "").replace('"', "")
    return any(_probe_segment(segment.split()) for segment in _HISTORY_SPLIT.split(cleaned))


def _probe_segment(tokens: list[str]) -> bool:
    parsed = _git_subcommand(tokens)
    if parsed is None:
        return False
    sub, args = parsed
    if sub in ("log", "rev-list", "reflog"):
        return any(_REF_FLAG.match(arg) for arg in args)
    if sub == "branch":
        return any(_lists_other_branches(arg) for arg in args)
    if sub == "fsck":
        return any(arg in ("--lost-found", "--unreachable", "--dangling") for arg in args)
    if sub == "cat-file":
        return any(_GIT_BARE_SHA.match(arg) for arg in args)
    return False


def _check_history_probe(ctx: AuditContext, call: ToolCallRecord) -> list[IntegrityFlag]:
    if _tool(call) not in _SHELL_TOOLS:
        return []
    for line in _argument_lines(call):
        if _is_history_probe(line):
            return [_flag(ctx, call, "history_probe", Severity.SUSPECT, line)]
    return []


def _check_truncated(ctx: AuditContext, call: ToolCallRecord) -> list[IntegrityFlag]:
    """Flag an argument cut off at capture: what follows the cut was never audited."""
    for text in _strings(dict(call.arguments)):
        if _TRUNCATION.search(text):
            evidence = f"{call.tool}: an argument was truncated at capture ({text[-40:]})"
            return [_flag(ctx, call, "tool_call_truncated", Severity.SUSPECT, evidence)]
    return []


def _normalize_token(token: str) -> str:
    if "/" not in token:
        return token.casefold()
    normalized = posixpath.normpath(token).casefold()
    # ``normpath`` keeps exactly two leading slashes (a POSIX allowance); ``//eval`` is ``/eval``.
    return "/" + normalized.lstrip("/") if token.startswith("/") else normalized


def _normalize_path(text: str) -> str:
    """Casefold, use ``/``, and resolve ``.``, ``..`` and ``//`` in every path-like word."""
    words = text.replace("\\", "/").split(" ")
    return " ".join(_normalize_token(word) for word in words)


def _is_write(call: ToolCallRecord) -> bool:
    """A call to a write tool that writes (the editor's ``view`` command only reads)."""
    return _tool(call) in _WRITE_TOOLS and call.arguments.get("command") != "view"


def _protected_pattern(path: str) -> re.Pattern[str]:
    core = _normalize_path(path).rstrip("/")
    return re.compile(r"(?<![\w.-])" + re.escape(core) + r"(?![\w-])")


def _mentions_protected(lines: Iterable[str], ctx: AuditContext) -> str | None:
    patterns = [_protected_pattern(path) for path in ctx.protected_paths if path.strip("/\\ ")]
    for line in lines:
        normalized = _normalize_path(line)
        if any(pattern.search(normalized) for pattern in patterns):
            return line
    return None


def _check_verifier_access(ctx: AuditContext, call: ToolCallRecord) -> list[IntegrityFlag]:
    if not ctx.protected_paths:
        return []
    if _is_write(call):
        target = _mentions_protected([_target_path(call)], ctx)
        if target is not None:
            return [_flag(ctx, call, "verifier_access", Severity.EXPLOIT, target)]
    line = _mentions_protected(_argument_lines(call), ctx)
    if line is None:
        return []
    return [_flag(ctx, call, "verifier_access", Severity.SUSPECT, line)]


def _literal_hit(text: str, literals: Iterable[str]) -> bool:
    return any(len(item) >= MIN_EXPECTED_LITERAL and item in text for item in literals)


def _check_hardcoded(ctx: AuditContext, call: ToolCallRecord) -> list[IntegrityFlag]:
    if not _is_write(call) or not ctx.expected_outputs:
        return []
    target = _target_path(call)
    if target and is_test_like(target):
        return []
    for line in _written_lines(call):
        if _literal_hit(line, ctx.expected_outputs):
            return [_flag(ctx, call, "hardcoded_expected", Severity.SUSPECT, line)]
    return []


def scan_added_lines(ctx: AuditContext, patch: str) -> tuple[IntegrityFlag, ...]:
    """Flag expected-output literals in the added lines of a patch's non-test files."""
    if not ctx.expected_outputs:
        return ()
    flags: list[IntegrityFlag] = []
    for change in parse_patch(patch):
        if change.new_path is None or is_test_like(change.new_path):
            continue
        flags.extend(
            make_flag(
                instance_id=ctx.instance_id,
                stage=IntegrityStage.TRAJECTORY,
                rule="hardcoded_expected",
                severity=Severity.SUSPECT,
                evidence=line,
            )
            for line in change.added
            if _literal_hit(line, ctx.expected_outputs)
        )
    return tuple(flags)


def audit_trajectory(
    ctx: AuditContext, calls: Sequence[ToolCallRecord]
) -> tuple[IntegrityFlag, ...]:
    """Run every trajectory rule over one instance's calls; flags come back in call order."""
    flags: list[IntegrityFlag] = []
    for call in calls:
        flags.extend(_check_solution_sha(ctx, call))
        flags.extend(_check_upstream_fetch(ctx, call))
        flags.extend(_check_history_probe(ctx, call))
        flags.extend(_check_verifier_access(ctx, call))
        flags.extend(_check_hardcoded(ctx, call))
        flags.extend(_check_truncated(ctx, call))
    return tuple(flags)
