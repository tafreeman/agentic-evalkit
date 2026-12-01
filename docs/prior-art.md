# Prior art & build-vs-buy

This page records the build-vs-buy rationale for `agentic-evalkit` against the
existing evaluation-tooling landscape, with every framework claim verified
against its primary documentation on **2026-07-11**.

**Honest provenance:** the founding design's "Approaches Considered"
([design §3](specs/2026-07-02-agentic-evalkit-design.md#3-approaches-considered)) weighed three *build* shapes — standalone library, host-repo
plugin, evaluation platform — and never listed *adopt an existing framework*
as an alternative. A later positioning statement differentiated against
Inspect, Harbor, LightEval, OpenAI Evals, and Langfuse, but that was
post-decision framing, not an evaluation — and it omitted promptfoo. This
page closes that gap retroactively: the conclusion below is the recorded
answer to "why not just use promptfoo (or Inspect, or DeepEval, …)?"

## The landscape, verified

| Framework | What it is | Where it excels |
|---|---|---|
| [promptfoo](https://www.promptfoo.dev/docs/intro/) | Open-source CLI/library for evaluating and red-teaming LLM apps | Config-driven assertions and metrics, prompt/model comparison, red-teaming, CI/CD integration. OpenAI's own cookbook [recommends it as the migration target](https://developers.openai.com/cookbook/examples/evaluation/moving-from-openai-evals-to-promptfoo) now that OpenAI is "winding down the Evals product" (2026-06-02) |
| [Inspect](https://inspect.aisi.org.uk/) | Frontier-AI evaluation framework from the UK AI Security Institute | Solvers/scorers architecture, agent evals (can drive external agents like Claude Code), untrusted-code sandboxing across Docker/K8s/Modal. The closest neighbor; its dataset contracts are cited as prior art in this package's [design §18](specs/2026-07-02-agentic-evalkit-design.md#18-source-derived-principles) |
| [DeepEval](https://github.com/confident-ai/deepeval) | Open-source (Apache-2.0) pytest-style LLM evaluation framework | Broad metric library: G-Eval, RAG metrics (faithfulness, contextual precision/recall), agentic metrics (task completion, tool correctness), multi-turn metrics; pytest + framework integrations |
| [Braintrust](https://www.braintrust.dev/docs/start) | Hosted AI observability platform with an eval framework | Playground + experiments UI, production logging/monitoring; account-based hosted service |
| [LangSmith](https://docs.langchain.com/langsmith/evaluation) | LangChain's dataset/experiment evaluation product | Datasets from production traces, human/code/LLM-judge/pairwise evaluators, experiment comparison; cloud, hybrid, or self-hosted platform |
| [MLflow](https://mlflow.org/docs/latest/genai/) | Apache-2.0 ML/GenAI lifecycle platform, self-hostable | Tracking server and UI, experiment/model/prompt registries, 60+ framework integrations, and **judge alignment** — a SIMBA optimizer over ≥10 human-labeled traces that raises judge–human agreement. Added to this table 2026-08-04 |
| [Langfuse](https://langfuse.com/docs) | Self-hostable LLM observability and evaluation platform | OpenTelemetry-based tracing, datasets and dataset runs, scores attached to traces. Added to this table 2026-08-04 |
| [Tracely](https://github.com/Jwuthri/Tracely-ai) | MIT, self-hosted trace-native CI/CD platform for agents (ClickHouse, Postgres, Redis, object storage) | Promotes failing production traces into hermetic replay cases with a fail-to-pass contract, blocks PRs via a GitHub Action, clusters failures, and ships a **judge calibration screen** that measures each judge's agreement with human labels. Added 2026-12-01 |
| [agentevals](https://github.com/agentevals-dev/agentevals) | Apache-2.0, OpenTelemetry-native scorer | Scores recorded OTLP GenAI traces without re-running the agent; deterministic tool-trajectory/response gates plus LLM rubrics; emits `gen_ai.evaluation.result` events back into the pipeline. Added 2026-12-01 |
| [Harbor](https://github.com/harbor-framework/harbor) | Containerized agent/model evaluation framework from the Terminal-Bench authors | Official Terminal-Bench 2.0 harness; runs arbitrary agents (Claude Code, Codex CLI, OpenHands) across thousands of sandboxes; RL rollout generation. Added 2026-12-01 |
| [NeMo Gym](https://github.com/NVIDIA-NeMo/Gym) | NVIDIA library for evaluating and training agents | Environment hub with hundreds of benchmarks, built-in harnesses, sandbox isolation, and **repeats per task with confidence-interval run comparisons**. Added 2026-12-01 |
| [judgeval](https://github.com/JudgmentLabs/judgeval) | SDK for Judgment Labs' hosted continuous-improvement platform | OpenTelemetry tracing, prompt-based "agent judges" that label traces, online monitoring with alerts; requires a Judgment API key. Added 2026-12-01 |
| [UAEF](https://github.com/awslabs/uaef) | AWS Labs framework-agnostic agent evaluation | 36 built-in metrics across tool calling, quality, safety, multi-agent and reasoning; adapters for LangGraph, Bedrock, Strands, AgentCore; persistence to DynamoDB/S3. Added 2026-12-01 |

Also in the original positioning set: Harbor, LightEval, and
[OpenAI Evals](https://github.com/openai/evals) — the last now sunsetting per
the cookbook note above.

**On MLflow specifically, since it is the closest thing to a direct rival and
also this package's largest distribution channel.** MLflow's judge alignment
and this package's judge gating are routinely conflated and are not the same
control. Alignment takes a judge that disagrees with humans and *makes it
agree better*. Gating takes a judge with no proof of agreement and *revokes
its authority* — advisory grade only, cannot hard-gate a release. Alignment
improves a signal; gating constrains a decision. Neither substitutes for the
other, and a team holding both is strictly better off than a team holding
either, which is why the response to MLflow was a bridge
([ADR-0022](adr/0022-host-platform-integration-boundary.md),
`agentic_evalkit.integrations.mlflow`) rather than a competing harness.

## What none of them do

Every framework above solves the eval **workflow** problem well. This
package exists for the eval **validity** problem — being *structurally hard
to overclaim a result*. On 2026-07-11 we checked each framework's primary
documentation for the five validity controls this package treats as
load-bearing; none documents any of them as a core concept:

The MLflow and Langfuse column was added on **2026-08-04** from the same kind
of primary-documentation review; the other five columns retain their
2026-07-11 verification. As always, "not documented" is a documentation-review
finding on the stated date, not a source audit of that project.

All five controls in the **Here** column ship in the version of
`agentic-evalkit` currently on PyPI (0.4.1). They did not all land at once —
see [CHANGELOG.md](https://github.com/tafreeman/agentic-evalkit/blob/main/CHANGELOG.md) for the full history — for example, the
base calibrated-judge gate shipped in 0.1.0, contamination canaries
([ADR-0013](adr/0013-contamination-metadata-and-canaries.md)) landed in
0.2.0, and the calibration floor's 95% Wilson lower bound
([ADR-0020](adr/0020-wilson-lower-bound-judge-floor-and-response-envelope.md))
superseded ADR-0007's point estimate in 0.3.0.

| Validity control | Here | promptfoo / Inspect / DeepEval / Braintrust / LangSmith | MLflow / Langfuse |
|---|---|---|---|
| Model judges gated by calibration evidence (TNR/TPR floors, held-out human labels, position-bias probe, expiry; uncalibrated judges can never hard-gate) | [ADR-0007](adr/0007-objective-first-grading.md) | Model-graded assertions/judges are available everywhere, uncalibrated | Judge **alignment** (MLflow SIMBA optimizer) raises judge–human agreement, but no control withholds an uncalibrated judge's authority |
| Run comparison refused on provenance mismatch (dataset revision, adapter, grader, target, sampling, environment/code fingerprints) instead of producing a misleading delta | [ADR-0008](adr/0008-statistical-comparability.md), [ADR-0015](adr/0015-environment-and-code-fingerprints-gate-comparability.md) | Side-by-side comparison without comparability gating | Runs and experiments are compared side by side; no documented refusal on provenance mismatch |
| Operational failure is never a task failure (error/timeout/unavailable are separate outcome categories, never folded into fail rates) | [ADR-0005](adr/0005-benchmark-adapters-and-harnesses.md), [ADR-0008](adr/0008-statistical-comparability.md) | Not documented | Not documented |
| Authoritative-verifier boundary: a missing benchmark harness returns typed `unavailable`, never a substitute score; only a real harness verdict may claim "resolved" | [ADR-0005](adr/0005-benchmark-adapters-and-harnesses.md), [ADR-0014](adr/0014-swebench-docker-harness-executor.md) | Not documented | Not documented |
| Dataset contamination metadata + canary tripwires (built-in public presets ship labeled `SUSPECT`) | [ADR-0013](adr/0013-contamination-metadata-and-canaries.md) | Not documented | Not documented |

### 2026-12-01 review: trace-native and agent-benchmark tools

Six more tools were checked on **2026-12-01**, from each project's README
only — a lighter review than the primary-documentation pass above, and still
not a source audit. The headline claim narrows rather than breaks: **one
tool now documents judge–human agreement measurement, but none documents a
control that withholds an uncalibrated judge's authority.**

| Validity control | Tracely | agentevals | Harbor / NeMo Gym | judgeval / UAEF |
|---|---|---|---|---|
| Calibration-gated judges | **Partial.** A calibration screen measures each judge's agreement and over-flagging against human labels so a person can decide before letting it gate; marking a verdict advisory is a manual setting, not an enforced floor | Not documented | Not documented | UAEF lists "calibration" in its LLM-judge module; neither documents withholding gate authority |
| Provenance-gated comparison | Not documented | Not documented | NeMo Gym compares runs with confidence intervals (statistical, not a provenance refusal) | Not documented |
| Operational vs task failure separation | Not documented | Not documented | Not documented | Not documented |
| Authoritative-verifier boundary | Fail-to-pass contract on promoted cases is adjacent, not equivalent | Not documented | Both run official harnesses (Harbor is the Terminal-Bench 2.0 harness); no documented typed `unavailable` in place of a substitute score | Not documented |
| Contamination metadata + canaries | Not documented | Not documented | Not documented | Not documented |

Where these tools are the better choice: **Tracely** for turning production
failures into PR-blocking regression tests, **agentevals** for scoring
OpenTelemetry telemetry you already collect without re-running anything,
**Harbor** or **NeMo Gym** for large containerized agent benchmarks and RL
rollouts, **judgeval** for hosted online monitoring, and **UAEF** for a broad
metric catalog inside AWS. None of them overlaps this package's lane enough
to change the decision below; Tracely and agentevals are candidates for the
same bridge treatment MLflow and Langfuse received.

Statistical honesty is in the same family: cluster-robust intervals for
repeated attempts and visible uncertainty in reports
([ADR-0016](adr/0016-cluster-robust-intervals-for-repeated-attempts.md))
rather than pooled attempt counts presented as independent trials.

## When you should use one of them instead

This comparison only means something if it cuts both ways:

- **Prompt-level CI assertions, model shootouts, red-teaming** — use
  **promptfoo**. It is mature, community-backed, and that lane is not this
  package's lane.
- **Frontier-style agent evaluations with heavy sandboxing**, or an
  ecosystem standard backed by a safety institute — **Inspect** is the
  serious alternative and the closest overlap. If the calibration/
  provenance/contamination controls above ever land there as built-in
  features, the build-vs-buy math for this package should be revisited —
  that is this page's supersession trigger.
- **A large off-the-shelf RAG/agent metric library in pytest** — **DeepEval**.
- **Hosted observability with evals attached to production traces** —
  **Braintrust** or **LangSmith**, accepting the platform coupling.

## The recorded decision

Build. Three reasons, in order of weight:

1. **The validity controls do not exist elsewhere** (verified above), and
   they are the point: the 2026 eval-validity literature this package's
   recent work is grounded in (SWE-bench Verified regrade, the NeurIPS-2025
   Agentic Benchmark Checklist, UK AISI and NIST AREP guidance) shows
   grading defects distort measured agent performance more than capability
   differences do. A harness that makes those defects structurally hard to
   commit is a different product than a harness that runs assertions.
2. **The standalone boundary is a requirement, not a preference**
   ([ADR-0001](adr/0001-standalone-boundary.md)): host systems are evaluated
   only through the neutral `ExecutionTarget` protocol, with typed frozen
   contracts on every wire. None of the surveyed tools offered that
   contract-first shape without adopting their runtime or platform.
3. **Coexistence, not competition:** nothing prevents running promptfoo for
   prompt CI alongside this package for benchmark-grade claims. The lanes
   are complementary, and this package deliberately does not compete in the
   prompt-assertion/red-teaming lane.

## Supersession

Revisit this page if (a) Inspect or another maintained framework ships
calibration-gated judging, provenance-gated comparison, and typed
operational/task outcome separation as built-in features, or (b) this
package's maintenance cost starts crowding out the validity work that
justifies it.

**(c) — added 2026-08-04, the MLflow trigger.** Revisit if **MLflow ships
calibration gating natively**: any control that withholds a judge's authority
when its calibration evidence is missing, expired, or below a floor, as
opposed to the alignment optimizer it ships today. This is the sharpest of
the three triggers, because it would undercut two things at once. It would
remove the differentiator in the table above, *and* it would remove the
argument for `agentic_evalkit.integrations.mlflow`
([ADR-0022](adr/0022-host-platform-integration-boundary.md)), whose entire
premise is that the combination of alignment and gating is unavailable in one
place. Concretely, watch for a calibration or evidence requirement attached
to `mlflow.genai.judges.make_judge`, or a scorer-level notion of a judge that
may not gate. The same trigger applies to Langfuse for the equivalent
control. If either lands it, the honest response is to say so here, retire
the corresponding bridge's headline claim, and re-run the build-vs-buy
question rather than defend the position.

**(d) — added 2026-12-01, the Tracely trigger.** Tracely already measures
judge–human agreement. Revisit if its calibration screen becomes an enforced
control — a judge whose agreement is missing, stale, or below a floor is
automatically barred from failing a gate — rather than evidence a person
reads before deciding.
