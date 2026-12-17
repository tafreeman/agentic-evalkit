"""An experiment arm's recorded error text is redacted before it is bounded.

``_error_text`` stores ``str(error)`` on the arm's state file. Cutting the text
first and redacting second (the order it used to have) lets a secret that
straddles the cut keep a fragment too short for any pattern to match, which is
the failure ADR-0018 rules out for judge output: redact, then truncate.
"""

from __future__ import annotations

from agentic_evalkit.cli.experiments import _MAX_ERROR_TEXT_CHARS, _error_text

_SECRET = "hf_" + "A" * 40


def test_a_secret_straddling_the_cut_is_redacted_whole() -> None:
    # The cut lands 10 characters into the token: "hf_" plus 7 more. That
    # prefix is shorter than the 16-character body the default hf_ pattern
    # needs, so truncating first would leave it on disk unredacted.
    prefix = "x" * (_MAX_ERROR_TEXT_CHARS - 10)
    text = _error_text(RuntimeError(prefix + _SECRET + " trailing context"))

    assert "hf_" not in text
    assert text.startswith(prefix + "[REDACTED]")
    assert len(text) <= _MAX_ERROR_TEXT_CHARS


def test_long_text_is_still_bounded() -> None:
    text = _error_text(RuntimeError("y" * (_MAX_ERROR_TEXT_CHARS * 2)))

    assert text == "y" * _MAX_ERROR_TEXT_CHARS


def test_short_text_keeps_everything_but_the_secret() -> None:
    assert _error_text(RuntimeError(f"boom: {_SECRET}")) == "boom: [REDACTED]"
