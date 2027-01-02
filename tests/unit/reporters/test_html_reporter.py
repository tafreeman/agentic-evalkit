"""Tests for the HTML reporter, which produces one self-contained file --
all CSS and data embedded directly in the page, with no links out to other
files or the network (design doc §11.3, plan Task 13).
"""

import re
from pathlib import Path
from typing import TYPE_CHECKING

from agentic_evalkit.models import EvalRunResult, RunHaltReason, RunLimitKind
from agentic_evalkit.reporters import HtmlReporter
from agentic_evalkit.stats import build_report_aggregates, wilson_interval

if TYPE_CHECKING:
    from pydantic import JsonValue

_URL_PATTERN = re.compile(r"""(?:src|href)\s*=\s*["']https?://""", re.IGNORECASE)


def test_html_is_one_self_contained_file(
    tmp_path: Path, pass_error_timeout_and_provenance_run: EvalRunResult
) -> None:
    run = pass_error_timeout_and_provenance_run
    html_path = HtmlReporter().write(run, tmp_path / "run.html", generated_at="fixed")
    content = html_path.read_text(encoding="utf-8")
    assert "<html" in content.lower()
    assert "<style" in content.lower()  # embedded CSS, not a linked stylesheet
    assert not _URL_PATTERN.search(content)
    assert "http://" not in content
    assert "https://" not in content


def test_html_has_a_readable_summary_without_javascript(
    tmp_path: Path, pass_error_timeout_and_provenance_run: EvalRunResult
) -> None:
    run = pass_error_timeout_and_provenance_run
    html_path = HtmlReporter().write(run, tmp_path / "run.html", generated_at="fixed")
    content = html_path.read_text(encoding="utf-8")
    assert "run-001" in content
    assert "gsm8k-smoke" in content
    assert "openai/gsm8k" in content


def test_html_escapes_script_tags_in_model_output(
    tmp_path: Path, pass_error_timeout_and_provenance_run: EvalRunResult
) -> None:
    run = pass_error_timeout_and_provenance_run
    malicious_execution = run.samples[0].execution.model_copy(
        update={"output": {"answer": "<script>alert('xss')</script>"}}
    )
    malicious_sample = run.samples[0].model_copy(update={"execution": malicious_execution})
    run = run.model_copy(update={"samples": (malicious_sample, *run.samples[1:])})

    html_path = HtmlReporter().write(run, tmp_path / "run.html", generated_at="fixed")
    content = html_path.read_text(encoding="utf-8")

    # The part of the page a human actually sees (everything before the
    # embedded JSON blob at the end of the file) must never contain a real,
    # runnable <script> tag built from the model's output text.
    visible_body, _, embedded_and_after = content.partition('<script id="embedded-run-data"')
    assert "<script>alert" not in visible_body
    assert "&lt;script&gt;alert" in visible_body

    # The embedded JSON blob is allowed to contain the malicious string as
    # plain JSON text -- browsers don't run JSON as code, so it's harmless
    # there. But its "</script>" sequence must still be altered so that it
    # can't accidentally close the surrounding <script> tag early and break
    # out into the rest of the page.
    assert "<script>alert" in embedded_and_after
    assert "</script>alert" not in embedded_and_after
    assert "<\\/script>" in embedded_and_after


def test_html_contains_embedded_json_data(
    tmp_path: Path, pass_error_timeout_and_provenance_run: EvalRunResult
) -> None:
    run = pass_error_timeout_and_provenance_run
    html_path = HtmlReporter().write(run, tmp_path / "run.html", generated_at="fixed")
    content = html_path.read_text(encoding="utf-8")
    assert '"run_id"' in content
    assert '"run-001"' in content


def test_html_has_filter_buttons_for_outcome_categories(
    tmp_path: Path, pass_error_timeout_and_provenance_run: EvalRunResult
) -> None:
    run = pass_error_timeout_and_provenance_run
    html_path = HtmlReporter().write(run, tmp_path / "run.html", generated_at="fixed")
    content = html_path.read_text(encoding="utf-8")
    assert "data-filter" in content or "filter" in content.lower()


def test_two_renders_of_the_same_run_are_byte_identical_with_fixed_generated_at(
    tmp_path: Path, pass_error_timeout_and_provenance_run: EvalRunResult
) -> None:
    run = pass_error_timeout_and_provenance_run
    first = HtmlReporter().write(run, tmp_path / "first.html", generated_at="fixed")
    second = HtmlReporter().write(run, tmp_path / "second.html", generated_at="fixed")
    assert first.read_bytes() == second.read_bytes()


# --- Uncertainty section (ADR-0016): shown on the page, only when aggregates are given ---


def test_html_uncertainty_section_shows_bounds_in_visible_body(
    tmp_path: Path, pass_error_timeout_and_provenance_run: EvalRunResult
) -> None:
    run = pass_error_timeout_and_provenance_run
    aggregates = build_report_aggregates(run)
    html_path = HtmlReporter().write(
        run, tmp_path / "run.html", aggregates=aggregates, generated_at="fixed"
    )
    content = html_path.read_text(encoding="utf-8")

    # Check the visible part of the page -- everything before the embedded
    # JSON blob -- so this proves the numbers actually show up on the
    # rendered page a person would look at, not just inside the hidden JSON
    # blob (which the reporter has always included).
    visible_body, _, _embedded = content.partition('<script id="embedded-run-data"')
    assert "Uncertainty" in visible_body
    assert "wilson" in visible_body  # the interval_method label
    lower, upper = wilson_interval(successes=1, total=3)
    assert f"{lower:.4f}" in visible_body
    assert f"{upper:.4f}" in visible_body


def test_html_without_aggregates_has_no_uncertainty_section(
    tmp_path: Path, pass_error_timeout_and_provenance_run: EvalRunResult
) -> None:
    run = pass_error_timeout_and_provenance_run
    html_path = HtmlReporter().write(run, tmp_path / "run.html", generated_at="fixed")
    content = html_path.read_text(encoding="utf-8")
    assert "Uncertainty" not in content


def test_html_uncertainty_shows_cluster_robust_score_ci_for_repeated_attempts(
    tmp_path: Path, repeated_attempts_run: EvalRunResult
) -> None:
    run = repeated_attempts_run
    aggregates = build_report_aggregates(run)
    html_path = HtmlReporter().write(
        run, tmp_path / "run.html", aggregates=aggregates, generated_at="fixed"
    )
    content = html_path.read_text(encoding="utf-8")

    # Everything checked below must show up in the visible part of the page,
    # not just inside the hidden embedded JSON blob (which has always carried
    # this data): the repeated-attempt run's "cluster_robust" label, the
    # score-mean display, and the exact confidence interval (a range that's
    # likely to contain the true score) for the score. That interval's math is
    # verified separately in tests/unit/stats/test_aggregate.py -- this test
    # only checks that it's rendered correctly onto the page.
    visible_body, _, _embedded = content.partition('<script id="embedded-run-data"')
    assert "Uncertainty" in visible_body
    assert "cluster_robust" in visible_body
    assert "Score mean" in visible_body

    estimate = aggregates["score_estimate"]
    assert isinstance(estimate, dict)
    assert isinstance(estimate["lower_bound"], float)
    assert isinstance(estimate["upper_bound"], float)
    assert f"[{estimate['lower_bound']:.4f}, {estimate['upper_bound']:.4f}]" in visible_body


def test_html_says_when_a_limit_stopped_the_run(
    tmp_path: Path, pass_error_timeout_and_provenance_run: EvalRunResult
) -> None:
    halted = pass_error_timeout_and_provenance_run.model_copy(
        update={
            "halt_reason": RunHaltReason(
                limit_kind=RunLimitKind.TOKENS, threshold=900, observed=912, skipped_attempts=4
            )
        }
    )

    content = HtmlReporter().write(halted, tmp_path / "run.html").read_text(encoding="utf-8")

    assert "Stopped early." in content
    assert (
        "The token limit of 900 tokens was reached at 912 tokens, and 4 attempts did not run."
        in content
    )


# --- Sample inspector, toolbar, and extended XSS escaping -------------------


def test_html_includes_search_sort_count_and_sample_inspector_fields(
    tmp_path: Path, pass_error_timeout_and_provenance_run: EvalRunResult
) -> None:
    run = pass_error_timeout_and_provenance_run
    rich_sample = run.samples[0].sample.model_copy(
        update={
            "input": {"question": "What is 6 * 7?"},
            "reference": "42",
        }
    )
    rich_exec = run.samples[0].execution.model_copy(
        update={
            "output": {"answer": "x" * 450},
            "tool_calls": ({"name": "calculator", "arguments": {"expr": "6 * 7"}, "result": 42},),
            "latency_ms": 1420.0,
            "input_tokens": 120,
            "output_tokens": 45,
            "cost_usd": 0.0042,
            "error": {"type": "Warning", "detail": "rate limit retry"},
        }
    )
    run = run.model_copy(
        update={
            "samples": (
                run.samples[0].model_copy(update={"sample": rich_sample, "execution": rich_exec}),
                *run.samples[1:],
            )
        }
    )

    html_path = HtmlReporter().write(run, tmp_path / "run.html", generated_at="fixed")
    content = html_path.read_text(encoding="utf-8")
    visible_body, _, embedded = content.partition('<script id="embedded-run-data"')

    assert 'id="sample-search"' in visible_body
    assert 'id="sample-sort"' in visible_body
    assert 'id="visible-count"' in visible_body
    assert "1,420 ms" in visible_body
    assert "165" in visible_body
    assert "$0.0042" in visible_body
    assert "..." in visible_body  # long output truncated cleanly in table preview
    assert "What is 6 * 7?" in embedded
    assert '"calculator"' in embedded
    assert '"rate limit retry"' in embedded


def test_html_escapes_script_payloads_in_prompt_reference_output_tools_and_error(
    tmp_path: Path, pass_error_timeout_and_provenance_run: EvalRunResult
) -> None:
    run = pass_error_timeout_and_provenance_run
    payload = "<script>window.__xss=1</script>"
    malicious_sample = run.samples[0].sample.model_copy(
        update={"input": {"prompt": payload}, "reference": payload}
    )
    malicious_exec = run.samples[0].execution.model_copy(
        update={
            "output": {"answer": payload},
            "tool_calls": ({"name": payload, "arguments": {"x": payload}},),
            "error": {"message": payload},
        }
    )
    run = run.model_copy(
        update={
            "samples": (
                run.samples[0].model_copy(
                    update={"sample": malicious_sample, "execution": malicious_exec}
                ),
                *run.samples[1:],
            )
        }
    )

    html_path = HtmlReporter().write(run, tmp_path / "run.html", generated_at="fixed")
    content = html_path.read_text(encoding="utf-8")
    visible_body, _, embedded = content.partition('<script id="embedded-run-data"')

    assert "<script>window.__xss=1</script>" not in visible_body
    assert "&lt;script&gt;window.__xss=1&lt;/script&gt;" in visible_body
    assert "</script>" not in embedded.split("</script>", 1)[0]
    assert "<\\/script>" in embedded


# --- Comparison HTML diff report --------------------------------------------


def test_html_comparison_report_is_self_contained_deterministic_and_escapes_xss(
    tmp_path: Path, pass_error_timeout_and_provenance_run: EvalRunResult
) -> None:
    from agentic_evalkit.models import GradeStatus
    from agentic_evalkit.reporters import HtmlComparisonReporter
    from agentic_evalkit.stats import compare_runs

    left = pass_error_timeout_and_provenance_run
    # Flip sample 0 from pass -> fail (regression) and inject XSS payload
    xss = "<script>window.__diff_xss=1</script>"
    assert left.samples[0].grade is not None
    regressed_grade = left.samples[0].grade.model_copy(
        update={"status": GradeStatus.FAIL, "score": 0.0, "evidence": {"reason": xss}}
    )
    regressed_exec = left.samples[0].execution.model_copy(
        update={
            "output": {"answer": xss},
            "tool_calls": ({"name": xss},),
            "error": {"detail": xss},
            "latency_ms": 500.0,
            "cost_usd": 0.01,
        }
    )
    right = left.model_copy(
        update={
            "run_id": "run-002",
            "samples": (
                left.samples[0].model_copy(
                    update={"execution": regressed_exec, "grade": regressed_grade}
                ),
                *left.samples[1:],
            ),
        }
    )
    comparison = compare_runs(left, right, bootstrap_samples=200, seed=7)
    gate: dict[str, object] = {
        "passed": False,
        "mode": "ci",
        "max_regression": 0.05,
        "threshold": -0.05,
        "observed": comparison.upper_percentile,
    }

    first = HtmlComparisonReporter().write(
        left,
        right,
        comparison,
        tmp_path / "diff1.html",
        gate=gate,  # type: ignore[arg-type]
        generated_at="fixed",
    )
    second = HtmlComparisonReporter().write(
        left,
        right,
        comparison,
        tmp_path / "diff2.html",
        gate=gate,  # type: ignore[arg-type]
        generated_at="fixed",
    )
    assert first.read_bytes() == second.read_bytes()

    content = first.read_text(encoding="utf-8")
    assert not _URL_PATTERN.search(content)
    assert "http://" not in content
    assert "https://" not in content
    visible_body, _, embedded = content.partition('<script id="embedded-compare-data"')

    assert "run-001" in visible_body
    assert "run-002" in visible_body
    assert "Regressions" in visible_body
    assert "Improvements" in visible_body
    assert "Regression Gate FAIL" in visible_body
    assert 'data-filter="regression"' in visible_body
    assert 'data-filter="improvement"' in visible_body
    assert 'data-filter="unchanged"' in visible_body
    assert 'data-filter="unpaired"' in visible_body
    assert "<script>window.__diff_xss=1</script>" not in visible_body
    assert "&lt;script&gt;window.__diff_xss=1&lt;/script&gt;" in visible_body
    assert "<\\/script>" in embedded


def test_html_templates_extend_shared_base_template() -> None:
    from agentic_evalkit.reporters.html import _build_environment

    env = _build_environment()
    assert env.loader is not None
    base_source, _, _ = env.loader.get_source(env, "_base_report.html.j2")
    assert "{% block extra_styles %}" in base_source
    assert "{% block report_script %}" in base_source
    assert "function wireReportTable(" in base_source
    assert ".kv-grid {" in base_source
    assert ".kv-card {" in base_source
    assert ".tool-call-card {" in base_source
    assert ".tool-call-head {" in base_source
    assert "function kvCard(" in base_source
    assert "function fmtNum(" in base_source
    assert "function renderToolCallCards(" in base_source
    assert "function renderTelemetryGrid(" in base_source

    for name in ("report.html.j2", "compare_report.html.j2"):
        source, _, _ = env.loader.get_source(env, name)
        assert '{% extends "_base_report.html.j2" %}' in source
        assert "function safeStringify(" not in source
        assert "function formatOutputText(" not in source
        assert "function codeBlock(" not in source
        assert "function parseNumeric(" not in source
        assert "function kvCard(" not in source
        assert "function fmtNum(" not in source
        assert ".kv-grid {" not in source
        assert ".tool-call-card {" not in source


def test_html_report_includes_aria_tabs_and_focusable_scroll_regions(
    tmp_path: Path, pass_error_timeout_and_provenance_run: EvalRunResult
) -> None:
    content = (
        HtmlReporter()
        .write(pass_error_timeout_and_provenance_run, tmp_path / "run.html", generated_at="fixed")
        .read_text(encoding="utf-8")
    )

    assert (
        '<div class="table-scroll" tabindex="0" role="region" '
        'aria-label="Evaluation samples table">' in content
    )
    assert ".table-scroll:focus-visible," in content
    assert "pre.code-box:focus-visible" in content
    assert ".drawer-tab:focus-visible" in content
    assert 'panel.setAttribute("role", "tabpanel")' in content
    assert 'panel.setAttribute("aria-labelledby"' in content
    assert 'btn.setAttribute("aria-controls"' in content
    assert 'btn.setAttribute("tabindex"' in content
    assert 'ev.key === "ArrowRight"' in content
    assert 'ev.key === "ArrowLeft"' in content
    assert 'ev.key === "Home"' in content
    assert 'ev.key === "End"' in content
    assert 'ev.key === "Escape"' in content
    assert 'buildDrawerHeader(tabs, panels, metaNode, idPrefix, "Sample details")' in content
    assert 'body.setAttribute("tabindex", "0")' in content
    assert 'body.setAttribute("role", "region")' in content


def test_html_comparison_report_includes_aria_tabs_and_focusable_scroll_regions(
    tmp_path: Path, pass_error_timeout_and_provenance_run: EvalRunResult
) -> None:
    from agentic_evalkit.reporters import HtmlComparisonReporter
    from agentic_evalkit.stats import compare_runs

    left = pass_error_timeout_and_provenance_run
    right = left.model_copy(update={"run_id": "run-002"})
    comparison = compare_runs(left, right, bootstrap_samples=200, seed=7)
    content = (
        HtmlComparisonReporter()
        .write(left, right, comparison, tmp_path / "diff.html", generated_at="fixed")
        .read_text(encoding="utf-8")
    )

    assert (
        '<div class="table-scroll" tabindex="0" role="region" '
        'aria-label="Comparison diff entries table">' in content
    )
    assert ".table-scroll:focus-visible," in content
    assert "pre.code-box:focus-visible" in content
    assert ".drawer-tab:focus-visible" in content
    assert 'panel.setAttribute("role", "tabpanel")' in content
    assert 'ev.key === "Escape"' in content
    assert '"Comparison details"' in content


def test_sample_row_excludes_unused_serialized_fields(
    pass_error_timeout_and_provenance_run: EvalRunResult,
) -> None:
    from agentic_evalkit.reporters import html as html_module

    base = pass_error_timeout_and_provenance_run.samples[0]
    rich = base.model_copy(
        update={
            "sample": base.sample.model_copy(
                update={"input": {"prompt": "What is 6 * 7?"}, "reference": "42"}
            ),
            "execution": base.execution.model_copy(
                update={
                    "output": {"answer": "x" * 450},
                    "error": {"detail": "transient"},
                }
            ),
        }
    )

    row = html_module._sample_row(rich)
    for unused_key in ("prompt_text", "reference", "output_text", "evidence_json", "error_json"):
        assert unused_key not in row
    assert row["sample_id"] == rich.sample.sample_id
    assert row["has_error"] is True
    assert isinstance(row["output_preview"], str)
    assert row["output_preview"].endswith("...")


def test_html_reports_include_wcag_control_contrast_reflow_and_live_status_region(
    tmp_path: Path, pass_error_timeout_and_provenance_run: EvalRunResult
) -> None:
    from agentic_evalkit.reporters import HtmlComparisonReporter
    from agentic_evalkit.stats import compare_runs

    run = pass_error_timeout_and_provenance_run
    single_html = (
        HtmlReporter()
        .write(run, tmp_path / "run.html", generated_at="fixed")
        .read_text(encoding="utf-8")
    )

    right = run.model_copy(update={"run_id": "run-002"})
    comparison = compare_runs(run, right, bootstrap_samples=200, seed=7)
    compare_html = (
        HtmlComparisonReporter()
        .write(run, right, comparison, tmp_path / "diff.html", generated_at="fixed")
        .read_text(encoding="utf-8")
    )

    for content in (single_html, compare_html):
        # SC 1.4.11: dedicated control border token applied to interactive toolbar controls
        assert "--border: #c5c6cb;" in content
        assert "--border-control: #767676;" in content
        assert re.search(
            r"\.filter-button\s*\{[^}]*border:\s*1px solid var\(--border-control\);", content
        )
        assert re.search(
            r"\.search-input\s*\{[^}]*border:\s*1px solid var\(--border-control\);", content
        )
        assert re.search(
            r"\.sort-select\s*\{[^}]*border:\s*1px solid var\(--border-control\);", content
        )
        assert ".search-input:focus, .sort-select:focus" in content

        # SC 1.4.10: viewport-clamped sticky drawer inside .table-scroll with wrapping
        assert "container-type: inline-size;" in content
        assert "position: sticky;" in content
        assert "max-width: 100cqi;" in content
        assert "overflow-wrap: anywhere;" in content

        # SC 4.1.3: polite atomic live region on #visible-count with 300ms search debounce
        assert (
            '<span id="visible-count" class="visible-count" role="status" '
            'aria-live="polite" aria-atomic="true">'
        ) in content
        assert "SEARCH_ANNOUNCE_DEBOUNCE_MS = 300;" in content
        assert "renderTable({ debounceCount: SEARCH_ANNOUNCE_DEBOUNCE_MS });" in content


# --- Accessible table markup (WCAG 2.2 SC 1.3.1, 2.1.1, 4.1.2) --------------


class _TableA11yParser:
    """Minimal stdlib HTML parser for asserting accessible table semantics."""

    def __init__(self, html: str) -> None:
        from html.parser import HTMLParser

        self.captions: list[tuple[dict[str, str | None], str]] = []
        self.ths: list[dict[str, str | None]] = []
        self.th_buttons: list[dict[str, str | None]] = []
        self.trs: list[dict[str, str | None]] = []
        self.row_toggle_buttons: list[dict[str, str | None]] = []
        self.toggle_first_cell_count = 0

        in_caption = False
        caption_attrs: dict[str, str | None] = {}
        caption_chunks: list[str] = []
        in_th = False
        in_data_row = False
        td_index = -1

        outer = self

        class _Parser(HTMLParser):
            def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
                nonlocal in_caption, caption_attrs, caption_chunks, in_th, in_data_row, td_index
                attr_map = dict(attrs)
                if tag == "caption":
                    in_caption = True
                    caption_attrs = attr_map
                    caption_chunks = []
                elif tag == "th":
                    in_th = True
                    outer.ths.append(attr_map)
                elif tag == "tr":
                    outer.trs.append(attr_map)
                    cls = (attr_map.get("class") or "").split()
                    if "sample-row" in cls or "diff-row" in cls:
                        in_data_row = True
                        td_index = -1
                elif tag == "td" and in_data_row:
                    td_index += 1
                elif tag == "button":
                    if in_th:
                        outer.th_buttons.append(attr_map)
                    if in_data_row and td_index == 0:
                        cls = (attr_map.get("class") or "").split()
                        if "row-toggle" in cls:
                            outer.row_toggle_buttons.append(attr_map)
                            outer.toggle_first_cell_count += 1

            def handle_endtag(self, tag: str) -> None:
                nonlocal in_caption, in_th, in_data_row
                if tag == "caption" and in_caption:
                    outer.captions.append((caption_attrs, "".join(caption_chunks).strip()))
                    in_caption = False
                elif tag == "th":
                    in_th = False
                elif tag == "tr":
                    in_data_row = False

            def handle_data(self, data: str) -> None:
                if in_caption:
                    caption_chunks.append(data)

        _Parser().feed(html)


def test_html_report_uses_native_disclosure_and_sort_buttons(
    tmp_path: Path, pass_error_timeout_and_provenance_run: EvalRunResult
) -> None:
    run = pass_error_timeout_and_provenance_run
    html_path = HtmlReporter().write(run, tmp_path / "run.html", generated_at="fixed")
    content = html_path.read_text(encoding="utf-8")
    visible_body, _, _ = content.partition('<script id="embedded-run-data"')

    parsed = _TableA11yParser(visible_body)

    # Visually hidden caption and scope="col" on every <th>
    assert len(parsed.captions) == 1
    assert "sr-only" in (parsed.captions[0][0].get("class") or "").split()
    assert parsed.captions[0][1]
    assert len(parsed.ths) == 7
    assert all(th.get("scope") == "col" for th in parsed.ths)

    # 6 sortable headers with aria-sort="none" and native <button type="button">
    sortable_ths = [th for th in parsed.ths if "sortable" in (th.get("class") or "").split()]
    assert len(sortable_ths) == 6
    assert all(th.get("aria-sort") == "none" for th in sortable_ths)
    assert len(parsed.th_buttons) == 6
    assert all(btn.get("type") == "button" for btn in parsed.th_buttons)

    # No <tr> carries role="button", tabindex, or aria-expanded
    assert parsed.trs
    for tr in parsed.trs:
        assert tr.get("role") != "button"
        assert "tabindex" not in tr
        assert "aria-expanded" not in tr

    # Every sample row has a native disclosure button in its first cell
    assert parsed.toggle_first_cell_count == len(run.samples)
    assert all(
        btn.get("type") == "button" and btn.get("aria-expanded") == "false"
        for btn in parsed.row_toggle_buttons
    )


def test_html_comparison_report_uses_native_disclosure_buttons_and_table_semantics(
    tmp_path: Path, pass_error_timeout_and_provenance_run: EvalRunResult
) -> None:
    from agentic_evalkit.reporters import HtmlComparisonReporter
    from agentic_evalkit.stats import compare_runs

    left = pass_error_timeout_and_provenance_run
    right = left.model_copy(update={"run_id": "run-002"})
    comparison = compare_runs(left, right, bootstrap_samples=200, seed=7)

    html_path = HtmlComparisonReporter().write(
        left, right, comparison, tmp_path / "diff.html", generated_at="fixed"
    )
    content = html_path.read_text(encoding="utf-8")
    visible_body, _, _ = content.partition('<script id="embedded-compare-data"')

    parsed = _TableA11yParser(visible_body)

    # Visually hidden caption and scope="col" on every <th> across both
    # the provenance comparison table (3 cols) and the diff table (7 cols)
    assert len(parsed.captions) == 2
    assert all("sr-only" in (attrs.get("class") or "").split() for attrs, _ in parsed.captions)
    assert all(text for _, text in parsed.captions)
    assert len(parsed.ths) == 10
    assert all(th.get("scope") == "col" for th in parsed.ths)

    # 5 sortable headers with aria-sort="none" and native <button type="button">
    sortable_ths = [th for th in parsed.ths if "sortable" in (th.get("class") or "").split()]
    assert len(sortable_ths) == 5
    assert [th.get("data-sort-col") for th in sortable_ths] == [
        "sample_id",
        "transition",
        "score_delta",
        "latency_delta",
        "cost_delta",
    ]
    assert all(th.get("aria-sort") == "none" for th in sortable_ths)
    assert len(parsed.th_buttons) == 5
    assert all(btn.get("type") == "button" for btn in parsed.th_buttons)

    # No <tr> carries role="button", tabindex, or aria-expanded
    assert parsed.trs
    for tr in parsed.trs:
        assert tr.get("role") != "button"
        assert "tabindex" not in tr
        assert "aria-expanded" not in tr

    # Every diff row has a native disclosure button in its first cell
    assert parsed.toggle_first_cell_count == len(left.samples)
    assert all(
        btn.get("type") == "button" and btn.get("aria-expanded") == "false"
        for btn in parsed.row_toggle_buttons
    )


# --- Filter buckets, counts, pill styles, and inline empty state ------------


def test_filter_bucket_helper_maps_all_outcomes() -> None:
    from agentic_evalkit.reporters import html as html_module

    assert html_module._filter_bucket("failed") == "error"
    assert html_module._filter_bucket("completed") == "ungraded"
    for outcome in (
        "pass",
        "fail",
        "partial",
        "error",
        "timeout",
        "cancelled",
        "abstain",
        "unavailable",
    ):
        assert html_module._filter_bucket(outcome) == outcome


def test_html_filter_buckets_and_counts_align_with_run_summary_for_failed_and_ungraded(
    tmp_path: Path, pass_error_timeout_and_provenance_run: EvalRunResult
) -> None:
    from agentic_evalkit.models import ExecutionStatus, GradeStatus
    from agentic_evalkit.runner import _summarize

    base = pass_error_timeout_and_provenance_run
    pass_sample = base.samples[0]
    assert pass_sample.grade is not None

    failed_exec_sample = pass_sample.model_copy(
        update={
            "sample": pass_sample.sample.model_copy(update={"sample_id": "s-exec-failed"}),
            "execution": pass_sample.execution.model_copy(
                update={
                    "status": ExecutionStatus.FAILED,
                    "output": None,
                    "error": {"code": "exit_1", "message": "target crashed"},
                }
            ),
            "grade": None,
        }
    )
    error_exec_sample = pass_sample.model_copy(
        update={
            "sample": pass_sample.sample.model_copy(update={"sample_id": "s-exec-error"}),
            "execution": pass_sample.execution.model_copy(
                update={
                    "status": ExecutionStatus.ERROR,
                    "output": None,
                    "error": {"code": "harness", "message": "harness boom"},
                }
            ),
            "grade": None,
        }
    )
    grade_error_sample = pass_sample.model_copy(
        update={
            "sample": pass_sample.sample.model_copy(update={"sample_id": "s-grade-error"}),
            "grade": pass_sample.grade.model_copy(
                update={"status": GradeStatus.ERROR, "score": None}
            ),
        }
    )
    ungraded_completed_sample = pass_sample.model_copy(
        update={
            "sample": pass_sample.sample.model_copy(update={"sample_id": "s-ungraded"}),
            "execution": pass_sample.execution.model_copy(
                update={"status": ExecutionStatus.COMPLETED}
            ),
            "grade": None,
        }
    )
    timeout_sample = pass_sample.model_copy(
        update={
            "sample": pass_sample.sample.model_copy(update={"sample_id": "s-timeout"}),
            "execution": pass_sample.execution.model_copy(
                update={"status": ExecutionStatus.TIMEOUT, "output": None}
            ),
            "grade": None,
        }
    )

    samples = (
        pass_sample,
        failed_exec_sample,
        error_exec_sample,
        grade_error_sample,
        ungraded_completed_sample,
        timeout_sample,
    )
    summary = _summarize(list(samples))
    assert summary.errors == 3

    run = base.model_copy(update={"samples": samples, "summary": summary})
    content = (
        HtmlReporter().write(run, tmp_path / "run.html", generated_at="fixed").read_text("utf-8")
    )
    visible_body, _, _ = content.partition('<script id="embedded-run-data"')

    # Summary chip and filter button counts match
    assert "Errors 3/6" in visible_body
    assert ">All (6)</button>" in visible_body
    assert ">Pass (1)</button>" in visible_body
    assert ">Fail (0)</button>" in visible_body
    assert ">Partial (0)</button>" in visible_body
    assert ">Error (3)</button>" in visible_body
    assert ">Timeout (1)</button>" in visible_body
    assert ">Ungraded (1)</button>" in visible_body

    # Zero-count secondary filter buttons are hidden
    assert 'data-filter="cancelled"' not in visible_body
    assert 'data-filter="abstain"' not in visible_body
    assert 'data-filter="unavailable"' not in visible_body

    # ExecutionStatus.FAILED row maps to error bucket, gets status-failed pill and score-fail
    assert re.search(
        r'data-sample-id="s-exec-failed"\s+data-outcome="failed"\s+data-filter-bucket="error"',
        visible_body,
    )
    assert '<span class="outcome-pill status-failed">failed</span>' in visible_body
    assert re.search(
        r'<span class="outcome-pill status-failed">failed</span></td>\s*'
        r'<td class="num mono score-fail">-</td>',
        visible_body,
    )

    # Ungraded completed row maps to ungraded bucket and gets status-completed pill
    assert re.search(
        r'data-sample-id="s-ungraded"\s+data-outcome="completed"\s+data-filter-bucket="ungraded"',
        visible_body,
    )
    assert '<span class="outcome-pill status-completed">completed</span>' in visible_body


def test_html_reports_include_failed_completed_pill_styles_and_inline_empty_state(
    tmp_path: Path, pass_error_timeout_and_provenance_run: EvalRunResult
) -> None:
    from agentic_evalkit.reporters import HtmlComparisonReporter
    from agentic_evalkit.stats import compare_runs

    run = pass_error_timeout_and_provenance_run
    single_html = (
        HtmlReporter().write(run, tmp_path / "run.html", generated_at="fixed").read_text("utf-8")
    )

    right = run.model_copy(update={"run_id": "run-002"})
    comparison = compare_runs(run, right, bootstrap_samples=200, seed=7)
    compare_html = (
        HtmlComparisonReporter()
        .write(run, right, comparison, tmp_path / "diff.html", generated_at="fixed")
        .read_text("utf-8")
    )

    for content, script_marker in (
        (single_html, '<script id="embedded-run-data"'),
        (compare_html, '<script id="embedded-compare-data"'),
    ):
        visible_body, _, script_tail = content.partition(script_marker)
        # Pill styles for failed and completed
        assert ".status-fail, .status-failed, .status-error" in content
        assert ".status-completed, .status-cancelled" in content
        # Inline empty state styles and client-side logic using textContent
        assert ".table-empty-state" in content
        assert ".reset-filters-button" in content
        assert "function resetFilters()" in script_tail
        assert "function updateEmptyState(" in script_tail
        assert "emptyMessageEl.textContent = message;" in script_tail
        assert '"Reset filters"' in script_tail
        # Static <noscript> markup does not pre-render the client-only empty-state row
        body_markup = visible_body.partition("<body>")[2]
        assert "table-empty-row" not in body_markup


def test_html_comparison_report_uses_unified_percentages_and_plain_language_gate(
    tmp_path: Path, pass_error_timeout_and_provenance_run: EvalRunResult
) -> None:
    from agentic_evalkit.models import GradeStatus
    from agentic_evalkit.reporters import HtmlComparisonReporter
    from agentic_evalkit.stats import compare_runs

    left = pass_error_timeout_and_provenance_run
    assert left.samples[0].grade is not None
    regressed_grade = left.samples[0].grade.model_copy(
        update={"status": GradeStatus.FAIL, "score": 0.0}
    )
    right = left.model_copy(
        update={
            "run_id": "run-002",
            "samples": (
                left.samples[0].model_copy(update={"grade": regressed_grade}),
                *left.samples[1:],
            ),
        }
    )
    comparison = compare_runs(left, right, bootstrap_samples=200, seed=7)

    expected_est = f"{comparison.estimate * 100:+.2f}%"
    expected_lo = f"{comparison.lower_percentile * 100:+.2f}%"
    expected_hi = f"{comparison.upper_percentile * 100:+.2f}%"

    ci_gate: dict[str, JsonValue] = {
        "passed": False,
        "mode": "ci",
        "max_regression": 0.05,
        "threshold": -0.05,
        "observed": comparison.upper_percentile,
    }
    ci_html = (
        HtmlComparisonReporter()
        .write(
            left,
            right,
            comparison,
            tmp_path / "diff_ci.html",
            gate=ci_gate,
            generated_at="fixed",
        )
        .read_text(encoding="utf-8")
    )
    visible_ci, _, _ = ci_html.partition('<script id="embedded-compare-data"')

    # Header badge and Pass Rate Delta stat card both show signed percentages
    assert visible_ci.count(expected_est) >= 2
    assert f"95% CI [{expected_lo}, {expected_hi}]" in visible_ci
    assert visible_ci.count(f"95% CI [{expected_lo}, {expected_hi}]") == 2

    # Plain-language Regression Gate banner with percentage units and no raw key=value syntax
    assert "Regression Gate FAIL:" in visible_ci
    # In ci mode the gate reads the interval's upper bound, not the estimate.
    assert "Upper 95% bound of the pass rate delta" in visible_ci
    assert "falls below threshold" in visible_ci
    assert "&gt;= -5.00%" in visible_ci
    assert "max regression 5.00%" in visible_ci
    assert "bootstrap CI mode" in visible_ci
    for raw_token in ("mode=", "observed=", "threshold>=", "max_regression="):
        assert raw_token not in visible_ci

    point_gate: dict[str, JsonValue] = {
        "passed": True,
        "mode": "point",
        "max_regression": 0.01,
        "threshold": -0.01,
        "observed": 0.025,
    }
    point_html = (
        HtmlComparisonReporter()
        .write(
            left,
            right,
            comparison,
            tmp_path / "diff_point.html",
            gate=point_gate,
            generated_at="fixed",
        )
        .read_text(encoding="utf-8")
    )
    visible_point, _, _ = point_html.partition('<script id="embedded-compare-data"')
    assert "Regression Gate PASS:" in visible_point
    assert "+2.50%" in visible_point
    assert "Upper 95% bound" not in visible_point
    assert "meets threshold" in visible_point
    assert "&gt;= -1.00%" in visible_point
    assert "max regression 1.00%" in visible_point
    assert "point estimate mode" in visible_point


def test_html_comparison_report_cost_currency_baseline_only_badge_sorts_and_structured_drawers(
    tmp_path: Path, pass_error_timeout_and_provenance_run: EvalRunResult
) -> None:
    from agentic_evalkit.reporters import HtmlComparisonReporter
    from agentic_evalkit.stats import compare_runs

    left = pass_error_timeout_and_provenance_run
    # Sample 0: positive cost delta (+$0.0042); Sample 1: negative cost delta (-$0.0011);
    # Sample 2: omitted from right run so it becomes left_only.
    s0_left = left.samples[0].model_copy(
        update={
            "execution": left.samples[0].execution.model_copy(
                update={"cost_usd": 0.0018, "latency_ms": 100.0}
            )
        }
    )
    s1_left = left.samples[1].model_copy(
        update={
            "execution": left.samples[1].execution.model_copy(
                update={"cost_usd": 0.0030, "latency_ms": 200.0}
            )
        }
    )
    s2_left = left.samples[2].model_copy(
        update={
            "execution": left.samples[2].execution.model_copy(
                update={"output": {"answer": "baseline-only preview text"}}
            )
        }
    )
    left_run = left.model_copy(update={"samples": (s0_left, s1_left, s2_left)})

    s0_right = s0_left.model_copy(
        update={
            "execution": s0_left.execution.model_copy(
                update={"cost_usd": 0.0060, "latency_ms": 520.0}
            )
        }
    )
    s1_right = s1_left.model_copy(
        update={
            "execution": s1_left.execution.model_copy(
                update={"cost_usd": 0.0019, "latency_ms": 150.0}
            )
        }
    )
    right_run = left.model_copy(update={"run_id": "run-002", "samples": (s0_right, s1_right)})
    comparison = compare_runs(left_run, right_run, bootstrap_samples=200, seed=7)

    content = (
        HtmlComparisonReporter()
        .write(left_run, right_run, comparison, tmp_path / "diff.html", generated_at="fixed")
        .read_text(encoding="utf-8")
    )
    visible_body, _, script_tail = content.partition('<script id="embedded-compare-data"')

    # Signed currency formatting for cost delta
    assert "+$0.0042" in visible_body
    assert "-$0.0011" in visible_body

    # Inline Baseline only badge before left_output_preview for left_only rows
    assert '<span class="pill trans-left_only preview-badge">Baseline only</span> ' in visible_body
    assert visible_body.count("Baseline only") == 1
    assert "baseline-only preview text" in visible_body

    # All ascending and descending sort options present in #diff-sort
    for opt_value in (
        "default",
        "sample_id:asc",
        "sample_id:desc",
        "transition:asc",
        "transition:desc",
        "score_delta:asc",
        "score_delta:desc",
        "latency_delta:asc",
        "latency_delta:desc",
        "cost_delta:asc",
        "cost_delta:desc",
    ):
        assert f'value="{opt_value}"' in visible_body

    # Structured Tool Calls and Telemetry builders used instead of raw JSON dumps
    assert "renderToolCallCards(" in script_tail
    assert "renderTelemetryGrid(" in script_tail
    assert "safeStringify(calls)" not in script_tail
    assert "safeStringify(summary)" not in script_tail


# --- Unwrapped previews, inline error banners, clean labels, and block controls ---


def test_output_text_unwraps_common_shapes_and_collapses_line_breaks(
    pass_error_timeout_and_provenance_run: EvalRunResult,
) -> None:
    from agentic_evalkit.reporters import html as html_module

    base = pass_error_timeout_and_provenance_run.samples[0]

    def _with_output(output: object) -> str:
        sample = base.model_copy(
            update={"execution": base.execution.model_copy(update={"output": output})}
        )
        return html_module._output_text(sample)

    assert _with_output(None) == "-"
    assert _with_output("plain line 1\nline 2\r\n\r\nline 3") == "plain line 1 line 2 line 3"
    assert _with_output({"only_key": "unwrapped\nvalue"}) == "unwrapped value"
    assert _with_output({"only_key": 42}) == '{"only_key": 42}'
    assert _with_output({"text": "from text\nfield", "extra": 1}) == "from text field"
    assert _with_output({"answer": "from answer\r\nfield", "confidence": 0.9}) == (
        "from answer field"
    )
    assert _with_output({"text": 123, "answer": "fallback answer"}) == "fallback answer"
    assert _with_output({"a": 1, "b": 2}) == '{"a": 1, "b": 2}'
    assert _with_output(["x", "y"]) == '["x", "y"]'
    assert _with_output(99) == "99"


def test_html_table_previews_render_unwrapped_text_without_json_quotes(
    tmp_path: Path, pass_error_timeout_and_provenance_run: EvalRunResult
) -> None:
    from agentic_evalkit.reporters import HtmlComparisonReporter
    from agentic_evalkit.stats import compare_runs

    base = pass_error_timeout_and_provenance_run
    updated_sample = base.samples[0].model_copy(
        update={
            "execution": base.samples[0].execution.model_copy(
                update={"output": {"answer": "Fixed race condition\nin session refresh."}}
            )
        }
    )
    run = base.model_copy(update={"samples": (updated_sample, *base.samples[1:])})

    single_html = (
        HtmlReporter().write(run, tmp_path / "run.html", generated_at="fixed").read_text("utf-8")
    )
    single_visible, _, _ = single_html.partition('<script id="embedded-run-data"')
    assert '<td class="preview-cell">Fixed race condition in session refresh.</td>' in (
        single_visible
    )

    right = run.model_copy(update={"run_id": "run-002"})
    comparison = compare_runs(run, right, bootstrap_samples=200, seed=7)
    compare_html = (
        HtmlComparisonReporter()
        .write(run, right, comparison, tmp_path / "diff.html", generated_at="fixed")
        .read_text("utf-8")
    )
    compare_visible, _, _ = compare_html.partition('<script id="embedded-compare-data"')
    assert '<td class="preview-cell">Fixed race condition in session refresh.</td>' in (
        compare_visible
    )


def test_html_reports_include_inline_error_banners_clean_labels_and_block_controls(
    tmp_path: Path, pass_error_timeout_and_provenance_run: EvalRunResult
) -> None:
    from agentic_evalkit.reporters import HtmlComparisonReporter
    from agentic_evalkit.stats import compare_runs

    run = pass_error_timeout_and_provenance_run
    single_html = (
        HtmlReporter().write(run, tmp_path / "run.html", generated_at="fixed").read_text("utf-8")
    )

    right = run.model_copy(update={"run_id": "run-002"})
    comparison = compare_runs(run, right, bootstrap_samples=200, seed=7)
    compare_html = (
        HtmlComparisonReporter()
        .write(run, right, comparison, tmp_path / "diff.html", generated_at="fixed")
        .read_text("utf-8")
    )

    for content in (single_html, compare_html):
        # No internal EvalSample class names in drawer headings
        assert "EvalSample.input" not in content
        assert "EvalSample.reference" not in content

        # Shared codeBlock Copy & Expand/Collapse controls and offline fallback
        assert "function copyTextToClipboard(" in content
        assert "function fallbackCopyText(" in content
        assert "navigator.clipboard.writeText" in content
        assert 'document.execCommand("copy")' in content
        assert 'el("button", "block-action-btn", "Copy")' in content
        assert 'el("button", "block-action-btn", "Expand")' in content
        assert 'expandBtn.setAttribute("aria-expanded", "false")' in content
        assert 'expandBtn.setAttribute("aria-controls", pre.id)' in content
        assert "pre.code-box.is-expanded" in content
        assert "max-height: none;" in content
        assert ".block-action-btn" in content

        # Inline Execution Error Payload callout in Tab 1
        assert 'codeBlock("Execution Error Payload", exec.status || "error"' in content

    # Comparison drawer tab labels include tool call counts and error marker
    assert '"Tool Calls (" + lToolCount + " vs " + rToolCount + ")"' in compare_html
    assert 'hasAnyError ? "Error Details (!)" : "Error Details"' in compare_html


# --- Shared presentation formatters and comparison provenance ---------------


def test_html_formats_optional_dataset_config_and_split_without_none(
    tmp_path: Path, pass_error_timeout_and_provenance_run: EvalRunResult
) -> None:
    base = pass_error_timeout_and_provenance_run

    cases = [
        ("main", "test", "main / test"),
        (None, "test", "test"),
        ("main", None, "main"),
        (None, None, "Not specified"),
        ("   ", "", "Not specified"),
    ]
    for idx, (config, split, expected) in enumerate(cases):
        dataset = base.resolved_dataset.model_copy(update={"config": config, "split": split})
        run = base.model_copy(update={"resolved_dataset": dataset})
        content = (
            HtmlReporter()
            .write(run, tmp_path / f"run-{idx}.html", generated_at="2026-12-31T10:05:01+00:00")
            .read_text(encoding="utf-8")
        )
        visible_body, _, _ = content.partition('<script id="embedded-run-data"')
        assert (
            f'<span class="meta-label">Split:</span> <span class="meta-value">{expected}</span>'
            in visible_body
        )
        assert "None /" not in visible_body
        assert "/ None" not in visible_body


def test_html_formats_uniform_utc_timestamps_and_missing_fingerprints(
    tmp_path: Path, pass_error_timeout_and_provenance_run: EvalRunResult
) -> None:
    from datetime import datetime, timedelta, timezone

    base = pass_error_timeout_and_provenance_run
    offset_tz = timezone(timedelta(hours=2))
    manifest = base.manifest.model_copy(
        update={"environment_fingerprint": None, "code_fingerprint": "  "}
    )
    run = base.model_copy(
        update={
            "manifest": manifest,
            "started_at": datetime(2026, 7, 2, 14, 0, 5, tzinfo=offset_tz),
            "finished_at": None,
        }
    )

    content = (
        HtmlReporter()
        .write(run, tmp_path / "run.html", generated_at="2026-12-31T10:05:01.456789+00:00")
        .read_text(encoding="utf-8")
    )
    visible_body, _, _ = content.partition('<script id="embedded-run-data"')

    assert "<dt>Generated at</dt><dd>2026-12-31 10:05:01 UTC</dd>" in visible_body
    assert "<dt>Started at</dt><dd>2026-07-02 12:00:05 UTC</dd>" in visible_body
    assert "<dt>Finished at</dt><dd>Unfinished</dd>" in visible_body
    assert "<dt>Environment fingerprint</dt><dd>Not recorded</dd>" in visible_body
    assert "<dt>Code fingerprint</dt><dd>Not recorded</dd>" in visible_body
    assert "<dd>None</dd>" not in visible_body


def test_html_formats_all_five_run_limit_kinds_and_attempt_grammar(
    tmp_path: Path, pass_error_timeout_and_provenance_run: EvalRunResult
) -> None:
    base = pass_error_timeout_and_provenance_run

    cases: list[tuple[RunHaltReason, str, tuple[str, ...]]] = [
        (
            RunHaltReason(
                limit_kind=RunLimitKind.COST,
                threshold=0.5,
                observed=0.5234,
                skipped_attempts=1,
            ),
            "The cost limit of $0.50 was reached at $0.52, and 1 attempt did not run.",
            ("0.5234", "1 attempts"),
        ),
        (
            RunHaltReason(
                limit_kind=RunLimitKind.COST,
                threshold=0.002,
                observed=0.0021,
                skipped_attempts=3,
            ),
            "The cost limit of $0.002 was reached at $0.0021, and 3 attempts did not run.",
            ("$0.00 ",),
        ),
        (
            RunHaltReason(
                limit_kind=RunLimitKind.TOKENS,
                threshold=1,
                observed=912,
                skipped_attempts=4,
            ),
            "The token limit of 1 token was reached at 912 tokens, and 4 attempts did not run.",
            ("The tokens limit",),
        ),
        (
            RunHaltReason(
                limit_kind=RunLimitKind.TIME,
                threshold=60.0,
                observed=61.2345,
                skipped_attempts=2,
            ),
            "The time limit of 60.0 s was reached at 61.2 s, and 2 attempts did not run.",
            ("61.2345",),
        ),
        (
            RunHaltReason(
                limit_kind=RunLimitKind.ERROR_COUNT,
                threshold=5,
                observed=1,
                skipped_attempts=1,
            ),
            "The error count limit of 5 errors was reached at 1 error, and 1 attempt did not run.",
            ("error_count", "1 attempts"),
        ),
        (
            RunHaltReason(
                limit_kind=RunLimitKind.ERROR_RATE,
                threshold=0.25,
                observed=1 / 3,
                skipped_attempts=1,
            ),
            "The error rate limit of 25.0% was reached at 33.3%, and 1 attempt did not run.",
            ("error_rate", "0.333333", "1 attempts"),
        ),
    ]

    for idx, (halt_reason, expected_sentence, forbidden_substrings) in enumerate(cases):
        halted = base.model_copy(update={"halt_reason": halt_reason})
        content = (
            HtmlReporter()
            .write(halted, tmp_path / f"halted-{idx}.html", generated_at="2026-12-31T10:05:01Z")
            .read_text(encoding="utf-8")
        )
        visible_body, _, _ = content.partition('<script id="embedded-run-data"')
        assert "<strong>Stopped early.</strong>" in visible_body
        assert expected_sentence in visible_body
        for forbidden in forbidden_substrings:
            assert forbidden not in visible_body


def test_html_comparison_waived_provenance_shows_plain_labels_and_expanded_table(
    tmp_path: Path, pass_error_timeout_and_provenance_run: EvalRunResult
) -> None:
    from datetime import UTC, datetime

    from agentic_evalkit.reporters import HtmlComparisonReporter
    from agentic_evalkit.stats import compare_runs

    left = pass_error_timeout_and_provenance_run.model_copy(
        update={
            "run_id": "run-base-042",
            "manifest": pass_error_timeout_and_provenance_run.manifest.model_copy(
                update={
                    "run_name": "nightly-baseline",
                    "environment_fingerprint": "linux-x86_64-py311",
                    "code_fingerprint": "git:a1b2c3d",
                }
            ),
            "resolved_dataset": pass_error_timeout_and_provenance_run.resolved_dataset.model_copy(
                update={"config": None, "split": "test"}
            ),
            "started_at": datetime(2026, 12, 31, 9, 42, 10, tzinfo=UTC),
            "finished_at": datetime(2026, 12, 31, 9, 45, 18, tzinfo=UTC),
        }
    )
    right = left.model_copy(
        update={
            "run_id": "run-cand-043",
            "manifest": left.manifest.model_copy(
                update={
                    "run_name": "pr-482-candidate",
                    "environment_fingerprint": "darwin-arm64-py312",
                    "code_fingerprint": None,
                }
            ),
            "started_at": datetime(2026, 12, 31, 10, 0, 0, tzinfo=UTC),
            "finished_at": datetime(2026, 12, 31, 10, 3, 12, tzinfo=UTC),
        }
    )
    comparison = compare_runs(
        left, right, bootstrap_samples=200, seed=42, allow_cross_environment=True
    )
    assert comparison.waived_provenance_fields == ("environment_fingerprint", "code_fingerprint")

    content = (
        HtmlComparisonReporter()
        .write(
            left,
            right,
            comparison,
            tmp_path / "diff-waived.html",
            generated_at="2026-12-31T10:05:01+00:00",
        )
        .read_text(encoding="utf-8")
    )
    visible_body, _, _ = content.partition('<script id="embedded-compare-data"')

    # Metadata strip uses formatted Split and UTC Generated timestamp
    assert (
        '<span class="meta-label">Split:</span> <span class="meta-value">test</span>'
        in visible_body
    )
    assert (
        '<span class="meta-label">Generated:</span> '
        '<span class="meta-value">2026-12-31 10:05:01 UTC</span>'
    ) in visible_body

    # Warning banner uses plain-English field names, never raw snake_case
    assert "Cross-environment comparison:" in visible_body
    assert (
        "Waived provenance checks for Environment fingerprint and Code fingerprint." in visible_body
    )
    assert "environment_fingerprint" not in visible_body
    assert "code_fingerprint" not in visible_body

    # Provenance panel is expanded by default when waivers exist
    assert '<details class="meta-extra provenance-panel" open>' in visible_body
    assert "Run provenance comparison (2 waived)" in visible_body
    assert '<th scope="col">Baseline (run-base-042)</th>' in visible_body
    assert '<th scope="col">Candidate (run-cand-043)</th>' in visible_body

    # Side-by-side baseline and candidate metadata values appear with waived badges
    assert "nightly-baseline" in visible_body
    assert "pr-482-candidate" in visible_body
    assert "2026-12-31 09:42:10 UTC" in visible_body
    assert "2026-12-31 10:00:00 UTC" in visible_body
    assert "2026-12-31 09:45:18 UTC" in visible_body
    assert "2026-12-31 10:03:12 UTC" in visible_body
    assert "linux-x86_64-py311" in visible_body
    assert "darwin-arm64-py312" in visible_body
    assert "git:a1b2c3d" in visible_body
    assert "Not recorded" in visible_body
    assert visible_body.count('<span class="waived-badge">Waived</span>') == 2
    assert visible_body.count('class="provenance-row is-waived"') == 2


def test_html_comparison_provenance_panel_is_collapsed_without_waivers(
    tmp_path: Path, pass_error_timeout_and_provenance_run: EvalRunResult
) -> None:
    from agentic_evalkit.reporters import HtmlComparisonReporter
    from agentic_evalkit.stats import compare_runs

    left = pass_error_timeout_and_provenance_run
    right = left.model_copy(update={"run_id": "run-002"})
    comparison = compare_runs(left, right, bootstrap_samples=200, seed=7)
    assert comparison.waived_provenance_fields == ()

    content = (
        HtmlComparisonReporter()
        .write(
            left,
            right,
            comparison,
            tmp_path / "diff-clean.html",
            generated_at="2026-12-31T10:05:01Z",
        )
        .read_text(encoding="utf-8")
    )
    visible_body, _, _ = content.partition('<script id="embedded-compare-data"')

    assert "Cross-environment comparison:" not in visible_body
    assert '<details class="meta-extra provenance-panel">' in visible_body
    assert '<details class="meta-extra provenance-panel" open>' not in visible_body
    assert '<span class="waived-badge">Waived</span>' not in visible_body


def test_html_formatting_helper_edge_cases() -> None:
    from datetime import datetime

    from agentic_evalkit.reporters import html as html_module

    # Naive datetime and naive ISO string assume UTC
    assert (
        html_module._format_timestamp(datetime(2026, 7, 2, 12, 30, 0)) == "2026-07-02 12:30:00 UTC"
    )
    assert html_module._format_timestamp("2026-07-02T12:30:00") == "2026-07-02 12:30:00 UTC"
    assert html_module._format_timestamp("   ", fallback="Not recorded") == "Not recorded"
    assert html_module._format_timestamp("fixed") == "fixed"

    # Provenance label fallback and human list joining
    assert html_module._format_provenance_field_label("custom.field_name") == "Custom field name"
    assert html_module._join_human_list(()) == ""
    assert html_module._join_human_list(("Environment fingerprint",)) == "Environment fingerprint"
    assert (
        html_module._join_human_list(("Environment fingerprint", "Code fingerprint"))
        == "Environment fingerprint and Code fingerprint"
    )
    assert (
        html_module._join_human_list(("Adapter", "Grader", "Code fingerprint"))
        == "Adapter, Grader, and Code fingerprint"
    )


def test_html_comparison_no_early_halt_omits_halt_banner(
    tmp_path: Path, pass_error_timeout_and_provenance_run: EvalRunResult
) -> None:
    from agentic_evalkit.reporters import HtmlComparisonReporter
    from agentic_evalkit.stats import compare_runs

    left = pass_error_timeout_and_provenance_run.model_copy(update={"run_id": "run-base-clean"})
    right = left.model_copy(update={"run_id": "run-cand-clean"})
    comparison = compare_runs(left, right, bootstrap_samples=200, seed=42)

    content = (
        HtmlComparisonReporter()
        .write(
            left,
            right,
            comparison,
            tmp_path / "diff-no-halt.html",
            generated_at="2026-12-31T10:05:01Z",
        )
        .read_text(encoding="utf-8")
    )
    visible_body, _, _ = content.partition('<script id="embedded-compare-data"')

    assert '<div class="halt-banner"' not in visible_body
    assert "Stopped early." not in visible_body
    assert "Early halt (" not in visible_body
    assert "Paired counts and pass rate deltas below cover only completed paired attempts." not in (
        visible_body
    )


def test_html_comparison_baseline_halted_only_renders_halt_banner(
    tmp_path: Path, pass_error_timeout_and_provenance_run: EvalRunResult
) -> None:
    from agentic_evalkit.reporters import HtmlComparisonReporter
    from agentic_evalkit.stats import compare_runs

    left = pass_error_timeout_and_provenance_run.model_copy(
        update={
            "run_id": "run-base-042",
            "halt_reason": RunHaltReason(
                limit_kind=RunLimitKind.TIME,
                threshold=60.0,
                observed=61.2345,
                skipped_attempts=1,
            ),
        }
    )
    right = pass_error_timeout_and_provenance_run.model_copy(update={"run_id": "run-cand-043"})
    comparison = compare_runs(left, right, bootstrap_samples=200, seed=42)

    content = (
        HtmlComparisonReporter()
        .write(
            left,
            right,
            comparison,
            tmp_path / "diff-left-halt.html",
            generated_at="2026-12-31T10:05:01Z",
        )
        .read_text(encoding="utf-8")
    )
    visible_body, _, _ = content.partition('<script id="embedded-compare-data"')

    assert visible_body.count('<div class="halt-banner" role="status">') == 1
    assert "<strong>Stopped early.</strong>" in visible_body
    assert (
        "Baseline (run-base-042): The time limit of 60.0 s was reached at 61.2 s, "
        "and 1 attempt did not run."
    ) in visible_body
    assert "Paired counts and pass rate deltas below cover only completed paired attempts." in (
        visible_body
    )
    assert "Candidate (run-cand-043):" not in visible_body
    assert '<ul class="halt-banner-list">' not in visible_body
    assert (
        "Early halt (baseline): paired counts and pass rate deltas cover only completed "
        "paired attempts."
    ) in visible_body


def test_html_comparison_candidate_halted_only_renders_above_regression_gate(
    tmp_path: Path, pass_error_timeout_and_provenance_run: EvalRunResult
) -> None:
    from agentic_evalkit.reporters import HtmlComparisonReporter
    from agentic_evalkit.stats import compare_runs

    left = pass_error_timeout_and_provenance_run.model_copy(update={"run_id": "run-base-042"})
    right = pass_error_timeout_and_provenance_run.model_copy(
        update={
            "run_id": "run-cand-043",
            "halt_reason": RunHaltReason(
                limit_kind=RunLimitKind.COST,
                threshold=0.5,
                observed=0.5234,
                skipped_attempts=18,
            ),
        }
    )
    comparison = compare_runs(left, right, bootstrap_samples=200, seed=42)
    gate = {
        "passed": True,
        "mode": "ci",
        "observed": 0.025,
        "threshold": -0.02,
        "max_regression": 0.02,
    }

    content = (
        HtmlComparisonReporter()
        .write(
            left,
            right,
            comparison,
            tmp_path / "diff-right-halt.html",
            gate=gate,
            generated_at="2026-12-31T10:05:01Z",
        )
        .read_text(encoding="utf-8")
    )
    visible_body, _, _ = content.partition('<script id="embedded-compare-data"')

    assert visible_body.count('<div class="halt-banner" role="status">') == 1
    assert (
        "Candidate (run-cand-043): The cost limit of $0.50 was reached at $0.52, "
        "and 18 attempts did not run."
    ) in visible_body
    assert "Baseline (run-base-042):" not in visible_body
    assert (
        "Early halt (candidate): paired counts and pass rate deltas cover only completed "
        "paired attempts."
    ) in visible_body
    # Early-halt banner appears between the provenance panel and the regression gate banner.
    prov_idx = visible_body.index("</details>")
    halt_idx = visible_body.index('<div class="halt-banner" role="status">')
    gate_idx = visible_body.index("Regression Gate PASS:")
    assert prov_idx < halt_idx < gate_idx


def test_html_comparison_both_runs_halted_groups_into_single_banner_across_limit_kinds(
    tmp_path: Path, pass_error_timeout_and_provenance_run: EvalRunResult
) -> None:
    from agentic_evalkit.reporters import HtmlComparisonReporter
    from agentic_evalkit.stats import compare_runs

    pairs: list[tuple[RunHaltReason, str, RunHaltReason, str]] = [
        (
            RunHaltReason(
                limit_kind=RunLimitKind.COST,
                threshold=0.002,
                observed=0.0021,
                skipped_attempts=1,
            ),
            "The cost limit of $0.002 was reached at $0.0021, and 1 attempt did not run.",
            RunHaltReason(
                limit_kind=RunLimitKind.TOKENS,
                threshold=1000,
                observed=1250,
                skipped_attempts=7,
            ),
            (
                "The token limit of 1,000 tokens was reached at 1,250 tokens, "
                "and 7 attempts did not run."
            ),
        ),
        (
            RunHaltReason(
                limit_kind=RunLimitKind.TIME,
                threshold=30.0,
                observed=31.4,
                skipped_attempts=2,
            ),
            "The time limit of 30.0 s was reached at 31.4 s, and 2 attempts did not run.",
            RunHaltReason(
                limit_kind=RunLimitKind.ERROR_COUNT,
                threshold=5,
                observed=5,
                skipped_attempts=1,
            ),
            "The error count limit of 5 errors was reached at 5 errors, and 1 attempt did not run.",
        ),
        (
            RunHaltReason(
                limit_kind=RunLimitKind.ERROR_RATE,
                threshold=0.25,
                observed=1 / 3,
                skipped_attempts=3,
            ),
            "The error rate limit of 25.0% was reached at 33.3%, and 3 attempts did not run.",
            RunHaltReason(
                limit_kind=RunLimitKind.COST,
                threshold=0.5,
                observed=0.52,
                skipped_attempts=4,
            ),
            "The cost limit of $0.50 was reached at $0.52, and 4 attempts did not run.",
        ),
    ]

    for idx, (left_halt, left_expected, right_halt, right_expected) in enumerate(pairs):
        left = pass_error_timeout_and_provenance_run.model_copy(
            update={
                "run_id": f"run-base-{idx}",
                "halt_reason": left_halt,
            }
        )
        right = pass_error_timeout_and_provenance_run.model_copy(
            update={
                "run_id": f"run-cand-{idx}",
                "manifest": pass_error_timeout_and_provenance_run.manifest.model_copy(
                    update={"environment_fingerprint": "darwin-arm64-py312"}
                ),
                "halt_reason": right_halt,
            }
        )
        comparison = compare_runs(
            left, right, bootstrap_samples=200, seed=42, allow_cross_environment=True
        )
        content = (
            HtmlComparisonReporter()
            .write(
                left,
                right,
                comparison,
                tmp_path / f"diff-both-halt-{idx}.html",
                gate={
                    "passed": False,
                    "mode": "point",
                    "observed": -0.05,
                    "threshold": -0.02,
                    "max_regression": 0.02,
                },
                generated_at="2026-12-31T10:05:01Z",
            )
            .read_text(encoding="utf-8")
        )
        visible_body, _, _ = content.partition('<script id="embedded-compare-data"')

        assert visible_body.count('<div class="halt-banner" role="status">') == 1
        assert '<ul class="halt-banner-list">' in visible_body
        assert f"<strong>Baseline (run-base-{idx}):</strong> {left_expected}" in visible_body
        assert f"<strong>Candidate (run-cand-{idx}):</strong> {right_expected}" in visible_body
        assert (
            "Paired counts and pass rate deltas below cover only completed paired attempts."
            in visible_body
        )
        assert (
            "Early halt (baseline and candidate): paired counts and pass rate deltas cover "
            "only completed paired attempts."
        ) in visible_body
        assert "Cross-environment comparison:" in visible_body
        assert "Regression Gate FAIL:" in visible_body
