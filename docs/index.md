---
title: agentic-evalkit
description: Evaluate agentic systems with reproducible, evidence-first grading. Dataset discovery, objective checks and statistical comparison work with any agent framework.
hide:
  - toc
---

<div class="console-hero" markdown="1">
<div class="hero-inner" markdown="1">

<div class="hero-meta">
  <span class="hero-eyebrow">evaluation</span>
  <span class="status-tag">status: alpha</span>
</div>

# agentic-evalkit

<p class="hero-sub">A Python library and CLI that evaluates agentic systems. It finds datasets, grades answers with objective checks before any model judge, and compares runs only when they are comparable. A neutral <code>ExecutionTarget</code> protocol keeps datasets, grading, and reporting separate from the system under test, so a callable, subprocess, HTTP, or MCP-stdio system can be evaluated without framework lock-in.</p>

<div class="hero-actions" markdown>
[Get started](guides/quickstart.md){ .md-button .md-button--primary }
[View source](https://github.com/tafreeman/agentic-evalkit){ .md-button }
</div>

<div class="term">
  <span class="term-prompt">$</span>
  <span class="term-cmd">pip install agentic-evalkit && agentic-evalkit doctor</span>
  <span class="term-comment"># no datasets/pyarrow/Docker required for the base install</span>
</div>

</div>
</div>

<div class="trusted-stack" markdown>
<span>Python 3.11+</span>
<span>Pydantic v2</span>
<span>Typer</span>
<span>Hugging Face Hub</span>
<span>httpx</span>
<span>mypy --strict</span>
</div>

[part of the Console portfolio](https://tafreeman.github.io/tafreeman/){ .link-forward }

<p class="section-kicker">get running</p>

## Quick start

```bash
pip install agentic-evalkit
agentic-evalkit doctor
agentic-evalkit init --preset gsm8k --output eval.yaml
agentic-evalkit run eval.yaml --limit 5 --yes
```

This resolves the curated GSM8K preset from Hugging Face, runs five samples through the packaged smoke target, grades them with a normalized exact-match grader, and writes a canonical JSON report. The smoke target always answers `"0"`, so all five samples fail. The run proves the pipeline works; it is not a score.

[Full walkthrough](guides/quickstart.md){ .link-forward }

<div class="stat-strip" markdown>
<div class="stat-item">
  <div class="stat-value">28</div>
  <div class="stat-label">ADRs</div>
</div>
<div class="stat-item">
  <div class="stat-value">80%</div>
  <div class="stat-label">Coverage gate, CI-enforced</div>
</div>
</div>

---

<p class="section-kicker">design</p>

## Objective-first, framework-neutral

Many evaluation frameworks tie dataset access, grading, and reporting to a specific agent platform or model SDK. `agentic-evalkit` keeps them separate, and its grading policy puts an objective check ahead of a model judge whenever an objective check can decide the result.

[Prior art & build-vs-buy](prior-art.md){ .link-forward } compares it with promptfoo, Inspect, DeepEval, Braintrust, LangSmith, MLflow, and Langfuse, and says when to use one of them instead.

<div class="feature-grid" markdown>

<div class="feature-card" markdown>
<h3 class="fc-title">Dynamic dataset discovery</h3>
<p class="fc-body">Two providers, <code>local</code> (JSON, JSONL, CSV, or YAML on disk) and <code>huggingface</code> (Hub search plus Dataset Viewer), behind one async <code>DatasetProvider</code> protocol. A content-addressed cache backs offline runs.</p>
[Providers guide](guides/providers.md){ .fc-link }
</div>

<div class="feature-card" markdown>
<h3 class="fc-title">Typed, immutable contracts</h3>
<p class="fc-body">Every manifest, resolved dataset, and report is a versioned Pydantic model. Canonical JSON reports pin <code>dataset_revision</code>, <code>adapter</code>, <code>grader</code>, <code>target_name</code>, and an <code>environment_fingerprint</code> for reproducibility.</p>
[ADR-0002: Immutable versioned contracts](adr/0002-immutable-versioned-contracts.md){ .fc-link }
</div>

<div class="feature-card" markdown>
<h3 class="fc-title">Objective-first grading</h3>
<p class="fc-body">Grading follows an evidence order, from strongest to weakest: benchmark verifier, executable tests, schema validation, normalized comparison, domain metric, calibrated judge, human review. In a composite grader, a failed hard gate makes the result <code>FAIL</code>, so a judge score cannot average away an objective requirement.</p>
[Graders guide](guides/graders.md){ .fc-link }
</div>

<div class="feature-card" markdown>
<h3 class="fc-title">Neutral execution targets</h3>
<p class="fc-body">Callable, subprocess-JSONL, HTTP, MCP-stdio, and Claude Agent SDK adapters normalize every outcome to an <code>ExecutionStatus</code> before grading, so no target-specific response shape reaches a grader.</p>
[Targets guide](guides/targets.md){ .fc-link }
</div>

<div class="feature-card" markdown>
<h3 class="fc-title">Statistical comparison</h3>
<p class="fc-body"><code>compare</code> rejects incompatible runs (different dataset revision, adapter, grader, target, or sampling policy) and reports paired success-rate deltas with a seeded bootstrap interval.</p>
[ADR-0008: Statistical comparability](adr/0008-statistical-comparability.md){ .fc-link }
</div>

<div class="feature-card" markdown>
<h3 class="fc-title">Typed errors, stable exit codes</h3>
<p class="fc-body">A failed command prints a stable error <code>code</code> and exits with one of a small set of exit codes. You see a traceback only if you pass <code>--debug</code>.</p>
[Exit codes](guides/cli-reference.md#exit-codes){ .fc-link }
</div>

</div>

---

<p class="section-kicker">boundary</p>

## Standalone by design

`agentic-evalkit` imports no modules from the Agentic Runtime Platform, ExecutionKit, or any other host repository, and a contract test in CI scans the package source for imports from those projects. It evaluates those systems, or any other, only through the public `ExecutionTarget` protocol (callable, subprocess, HTTP, MCP stdio, or the Claude Agent SDK). Legacy evaluation code in a host repository is neither imported nor migrated.

[ADR-0001: Standalone boundary](adr/0001-standalone-boundary.md){ .link-forward } · [ADR-0006: Execution target boundary](adr/0006-execution-target-boundary.md){ .link-forward }

---

<p class="section-kicker">documentation</p>

## Where to go next

<div class="doc-grid" markdown>

<div class="doc-card" markdown>
<h3 class="dc-title">Guides</h3>

- [Quickstart](guides/quickstart.md) takes you from install to a first JSON report and then an HTML report
- [CLI reference](guides/cli-reference.md) lists every command, its common options, offline behavior, and the exit codes
- [Providers](guides/providers.md) covers local file formats, Hugging Face authentication, the cache, and `--offline` mode
- [Graders](guides/graders.md) explains the evidence order and what a model judge needs before it can gate
- [Targets](guides/targets.md) shows how to connect callable, subprocess-JSONL, HTTP, MCP-stdio, and Claude Agent SDK targets
- [SWE-bench](guides/swebench.md) covers preview, prediction export, and the harness boundary
- [HTTP agent example](guides/http-agent-example.md) shows how to evaluate a tool-using
  agent over HTTP
- [MLflow & Langfuse bridge](guides/mlflow-langfuse-bridge.md) shows how to gate judge authority inside either platform
- [Experiments](guides/experiments.md) shows how to validate, run, resume and compare saved multi-arm experiments (source install only, not in the 0.4.1 PyPI release)
- [Integrity audit](guides/integrity.md) shows how to audit coding runs for known-fix lookups, test edits, and grader exploits (source install only)
- [Benchmark validity](guides/benchmark-validity.md) helps you decide what a result can claim before you run it
</div>

<div class="doc-card" markdown>
<h3 class="dc-title">Reference</h3>

- [Architecture specification](specs/2026-07-02-agentic-evalkit-design.md) is the full design
- [Prior art & build-vs-buy](prior-art.md) explains why I built this instead of adopting an existing framework
- [Implementation plan](plans/2026-07-02-agentic-evalkit-initial-release.md) is the accepted initial-release plan. Other plans and specifications are repository records and are not published.
- [ADR index](adr/0001-standalone-boundary.md) holds the twenty-eight architecture decision records, 0001 through 0028
</div>

</div>

<div class="cta-card" markdown>
### Evaluating a real system?

Start with the [quickstart](guides/quickstart.md), then use the [targets guide](guides/targets.md) to point `run` at your own callable, subprocess, or HTTP system. MCP-stdio and Claude Agent SDK targets are available from the Python API.

<div class="hero-actions" markdown>
[Read the quickstart](guides/quickstart.md){ .md-button .md-button--primary }
[Browse the ADRs](adr/0001-standalone-boundary.md){ .md-button }
</div>
</div>
