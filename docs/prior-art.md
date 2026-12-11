# Prior art & build-vs-buy

This page answers "why not use promptfoo, Inspect, DeepEval, or another
existing framework?" Each framework claim was checked against its primary
documentation on **2026-07-11**. MLflow and Langfuse were checked on
**2026-08-04**. "Not documented" below is a documentation-review finding on
that date, not an audit of the project's source.

The original design ([design §3](specs/2026-07-02-agentic-evalkit-design.md#3-approaches-considered))
compared only *build* options and never listed adopting an existing framework.
This page answers that question after the fact.

## The landscape

| Framework | What it is | Where it excels |
|---|---|---|
| [promptfoo](https://www.promptfoo.dev/docs/intro/) | Open-source CLI/library for evaluating and red-teaming LLM apps | Config-driven assertions and metrics, prompt/model comparison, red-teaming, CI/CD integration. OpenAI's own cookbook [recommends it as the migration target](https://developers.openai.com/cookbook/examples/evaluation/moving-from-openai-evals-to-promptfoo) now that OpenAI is "winding down the Evals product" (2026-06-02) |
| [Inspect](https://inspect.aisi.org.uk/) | Frontier-AI evaluation framework from the UK AI Security Institute | Solvers/scorers architecture, agent evals (can drive external agents like Claude Code), untrusted-code sandboxing across Docker/K8s/Modal. The closest neighbor; its dataset contracts are cited as prior art in this package's [design §18](specs/2026-07-02-agentic-evalkit-design.md#18-source-derived-principles) |
| [DeepEval](https://github.com/confident-ai/deepeval) | Open-source (Apache-2.0) pytest-style LLM evaluation framework | Broad metric library: G-Eval, RAG metrics (faithfulness, contextual precision/recall), agentic metrics (task completion, tool correctness), multi-turn metrics; pytest + framework integrations |
| [Braintrust](https://www.braintrust.dev/docs/start) | Hosted AI observability platform with an eval framework | Playground + experiments UI, production logging/monitoring; account-based hosted service |
| [LangSmith](https://docs.langchain.com/langsmith/evaluation) | LangChain's dataset/experiment evaluation product | Datasets from production traces, human/code/LLM-judge/pairwise evaluators, experiment comparison; cloud, hybrid, or self-hosted platform |
| [MLflow](https://mlflow.org/docs/latest/genai/) | Apache-2.0 ML/GenAI lifecycle platform, self-hostable | Tracking server and UI, experiment/model/prompt registries, 60+ framework integrations, and **judge alignment**: a SIMBA optimizer over ≥10 human-labeled traces that raises judge–human agreement |
| [Langfuse](https://langfuse.com/docs) | Self-hostable LLM observability and evaluation platform | OpenTelemetry-based tracing, datasets and dataset runs, scores attached to traces |

The original positioning statement also named Harbor, LightEval, and
[OpenAI Evals](https://github.com/openai/evals). OpenAI Evals is being wound
down, per the cookbook note above.

### MLflow is the closest rival

MLflow's judge **alignment** and this package's judge **gating** are often
conflated, but they are different controls:

- Alignment takes a judge that disagrees with humans and makes it agree more.
- Gating takes a judge with no proof of agreement and revokes its authority:
  its grade is advisory and cannot hard-gate a release.

Alignment improves a signal; gating constrains a decision. Using both is better
than using either. That is why the response to MLflow is a bridge
([ADR-0022](adr/0022-host-platform-integration-boundary.md),
`agentic_evalkit.integrations.mlflow`) and not a competing harness.

## What none of them do

These frameworks solve the eval **workflow** problem well. This package targets
the eval **validity** problem: being *structurally hard to overclaim a result*.
None of the frameworks above documents the five controls below as a core
concept. All five ship in the current PyPI release (0.4.1); the
[CHANGELOG](https://github.com/tafreeman/agentic-evalkit/blob/main/CHANGELOG.md)
shows when each landed.

| Validity control | Here | promptfoo / Inspect / DeepEval / Braintrust / LangSmith | MLflow / Langfuse |
|---|---|---|---|
| Model judges gated by calibration evidence (TNR/TPR floors, held-out human labels, position-bias probe, expiry; uncalibrated judges can never hard-gate) | [ADR-0007](adr/0007-objective-first-grading.md) | Model-graded assertions/judges are available everywhere, uncalibrated | Judge **alignment** (MLflow SIMBA optimizer) raises judge–human agreement, but no control withholds an uncalibrated judge's authority |
| Run comparison refused on provenance mismatch (dataset revision, adapter, grader, target, sampling, environment/code fingerprints) instead of producing a misleading delta | [ADR-0008](adr/0008-statistical-comparability.md), [ADR-0015](adr/0015-environment-and-code-fingerprints-gate-comparability.md) | Side-by-side comparison without comparability gating | Runs and experiments are compared side by side; no documented refusal on provenance mismatch |
| Operational failure is never a task failure (error/timeout/unavailable are separate outcome categories, never folded into fail rates) | [ADR-0005](adr/0005-benchmark-adapters-and-harnesses.md), [ADR-0008](adr/0008-statistical-comparability.md) | Not documented | Not documented |
| Authoritative-verifier boundary: a missing benchmark harness returns typed `unavailable`, never a substitute score; only a real harness verdict may claim "resolved" | [ADR-0005](adr/0005-benchmark-adapters-and-harnesses.md), [ADR-0014](adr/0014-swebench-docker-harness-executor.md) | Not documented | Not documented |
| Dataset contamination metadata + canary tripwires (built-in public presets ship labeled `SUSPECT`) | [ADR-0013](adr/0013-contamination-metadata-and-canaries.md) | Not documented | Not documented |

Statistical honesty is in the same family: reports show cluster-robust
intervals for repeated attempts instead of pooling them as independent trials
([ADR-0016](adr/0016-cluster-robust-intervals-for-repeated-attempts.md)).

## When to use one of them instead

- **Prompt-level CI assertions, model shootouts, red-teaming:** use
  **promptfoo**. That lane is not this package's lane.
- **Frontier-style agent evaluations with heavy sandboxing**, or an ecosystem
  standard backed by a safety institute: use **Inspect**. It is the closest
  overlap.
- **A large off-the-shelf RAG/agent metric library in pytest:** use
  **DeepEval**.
- **Hosted observability with evals attached to production traces:** use
  **Braintrust** or **LangSmith**, and accept the platform coupling.

You can also run promptfoo for prompt CI alongside this package for
benchmark-grade claims. The lanes are complementary.

## Why this package was built

1. **The validity controls do not exist elsewhere** (see the table above), and
   they are the point. A harness that makes grading defects structurally hard
   to commit is a different product than a harness that runs assertions.
2. **The standalone boundary is a requirement**
   ([ADR-0001](adr/0001-standalone-boundary.md)). Host systems are evaluated
   only through the neutral `ExecutionTarget` protocol, with typed frozen
   contracts on every wire. None of the surveyed tools offered that
   contract-first shape without adopting their runtime or platform.
3. **It coexists with the others.** This package deliberately does not compete
   in the prompt-assertion and red-teaming lane.

## When this decision should be revisited

- Inspect or another maintained framework ships calibration-gated judging,
  provenance-gated comparison, and typed operational/task outcome separation
  as built-in features.
- This package's maintenance cost starts crowding out the validity work that
  justifies it.
- **MLflow ships calibration gating natively:** any control that withholds a
  judge's authority when its calibration evidence is missing, expired, or below
  a floor, as opposed to the alignment optimizer it ships today. This is the
  sharpest trigger. It would remove the differentiator in the table above and
  the argument for `agentic_evalkit.integrations.mlflow`
  ([ADR-0022](adr/0022-host-platform-integration-boundary.md)), whose premise
  is that alignment plus gating is unavailable in one place. Watch for a
  calibration or evidence requirement on `mlflow.genai.judges.make_judge`, or
  a scorer-level notion of a judge that may not gate. The same trigger applies
  to Langfuse. If either lands it, say so here, retire the bridge's headline
  claim, and re-run the build-vs-buy question.
