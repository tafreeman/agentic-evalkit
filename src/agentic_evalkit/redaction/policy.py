"""What counts as a secret, and the safe-by-default policy the package ships.

A :class:`RedactionPolicy` is a declaration, not an action: it lists the
patterns that describe a secret and the grade-evidence keys to drop. Applying
one is :mod:`agentic_evalkit.redaction.scrub`'s job. Keeping the declaration
in its own small module means a caller that only needs the policy type (a
constructor signature, a manifest default) imports nothing heavier than the
shared model kernel.
"""

from __future__ import annotations

import warnings

from agentic_evalkit.models.base import FrozenModel


class RedactionPolicy(FrozenModel):
    """Declares what must never appear in a rendered report.

    ``evidence_keys`` lists specific keys inside a grade's "evidence" data
    (the extra details a grader records to justify its verdict -- things
    like reasoning text or retrieved snippets) that should be deleted
    outright. ``secret_patterns`` are regular expressions describing what a
    secret looks like; any matching substring found inside a piece of
    evidence text is replaced with the literal text ``"[REDACTED]"`` instead
    of deleting the whole value, so the rest of the surrounding text stays
    readable.
    """

    evidence_keys: tuple[str, ...] = ()
    secret_patterns: tuple[str, ...] = ()


#: The safe-by-default policy used at the two places the command-line tool
#: writes a report (the ``run`` command writes the main JSON report through
#: it, and the ``report`` command re-applies it before turning that JSON into
#: another format). Its patterns only catch well-known secret formats --
#: Hugging Face access tokens (which start with "hf_"), OpenAI-style secret
#: keys (which start with "sk-"), and HTTP "Authorization: Bearer ..."
#: header values -- and each pattern requires a minimum length, so an
#: ordinary word that merely happens to start with "hf_" or "sk-" is never
#: mistaken for a real secret and mangled. This default only applies to the
#: CLI: if you use this library directly in your own code, no redaction
#: happens automatically -- reporters never apply a policy on their own, so
#: you must call :func:`~agentic_evalkit.redaction.apply_redaction` yourself
#: with whatever policy you want (this default one, or your own).
DEFAULT_REDACTION_POLICY = RedactionPolicy(
    secret_patterns=(
        r"hf_[A-Za-z0-9]{16,}",
        r"sk-[A-Za-z0-9_-]{16,}",
        r"(?i:bearer)\s+[A-Za-z0-9._~+/=-]{8,}",
        r"(?i:authorization)\s*[:=]\s*\S{8,}",
    ),
)


def resolve_redaction_policy(policy: RedactionPolicy | None, *, caller: str) -> RedactionPolicy:
    """Normalize the deprecated ``None`` opt-out spelling to ``RedactionPolicy()``.

    ``RedactionPolicy()`` (no patterns) is the one supported way to opt out
    of redaction. ``None`` is still accepted for backward compatibility and
    behaves identically, but warns: deprecated since 0.4.0, support for it
    will be removed in 0.5.0. Every constructor that accepts a policy calls
    this one function so the deprecation window and wording cannot drift
    between call sites. ``stacklevel=3`` points the warning at the code that
    called the constructor, not at the constructor or this helper.

    This is shared by ``EvalRunner`` and ``JudgeGrader``, which live in
    different packages, so it has a public name. It is deliberately not
    re-exported from :mod:`agentic_evalkit.redaction`: it exists only for the
    ``None`` deprecation window and goes away with it.
    """
    if policy is not None:
        return policy
    warnings.warn(
        f"{caller}(redaction_policy=None) is deprecated; pass "
        "RedactionPolicy() instead, which is the supported way to opt "
        "out of redaction. None is still accepted for backward "
        "compatibility (deprecated since 0.4.0); support for it will "
        "be removed in 0.5.0.",
        DeprecationWarning,
        stacklevel=3,
    )
    return RedactionPolicy()


__all__ = [
    "DEFAULT_REDACTION_POLICY",
    "RedactionPolicy",
    "resolve_redaction_policy",
]
