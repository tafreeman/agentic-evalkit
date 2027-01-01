# Targets

`ExecutionTarget` is the only boundary through which `agentic-evalkit` invokes
a system under test. Every adapter converts its raw outcome into a
`NormalizedExecutionResult` with an `ExecutionStatus`
(`completed`/`failed`/`timeout`/`cancelled`/`error`). Graders never see
target-specific response shapes, and no target-specific type leaks into a
public model.

## Choosing a target

| Situation | Target |
|---|---|
| Your system is already importable Python | `CallableTarget` |
| Your system runs as a separate process or language, or you want strict process isolation | `SubprocessTarget` |
| Your system is a deployed HTTP service (an agent API, a hosted endpoint) | `HttpTarget` |
| You are evaluating a model directly, through OpenAI, an OpenAI-compatible server or Anthropic | `OpenAiTarget` or `AnthropicTarget` |
| Your system is a tool behind an MCP stdio server | `McpTarget` ([ADR-0021](../adr/0021-mcp-stdio-execution-target.md)) |
| You are grading Claude itself and hold a Claude subscription rather than an API key | `ClaudeAgentTarget` ([ADR-0025](../adr/0025-claude-subscription-execution-target.md)) |

A CLI manifest can build `callable`, `subprocess`, `http`, `openai` and
`anthropic` targets.
`McpTarget` and `ClaudeAgentTarget` are constructed in Python.

## `CallableTarget`

`CallableTarget` wraps an in-process Python callable, either synchronous or
asynchronous. Synchronous callables run through `asyncio.to_thread` so that
they never block the event loop, and both kinds are wrapped with
`asyncio.timeout`.

```python
from agentic_evalkit.targets.callable import CallableTarget

def my_system(sample_input: dict) -> dict:
    return {"answer": solve(sample_input["question"])}

target = CallableTarget(my_system, name="my-system")
```

In a CLI manifest, reference a callable by import string:

```yaml
target:
  kind: callable
  import_string: my_package.agent:answer
```

The target's fingerprint is `callable:{name}:{hash}`, derived from the
callable's module and qualified name, so it stays stable as long as the
callable does not move.

## `SubprocessTarget`

`SubprocessTarget` speaks JSONL over standard input and output. It sends one
compact UTF-8 JSON line to the process and closes standard input. The process
should read one line, do its work, and write one JSON response line:

```python
# echo_target.py — a minimal example target
import json
import sys

for line in sys.stdin:
    request = json.loads(line)
    response = {
        "schema_version": "1",
        "sample_id": request["sample_id"],
        "output": request["input"],
        "metadata": {},
    }
    print(json.dumps(response, separators=(",", ":")), flush=True)
```

```yaml
target:
  kind: subprocess
  argv: ["python", "echo_target.py"]
```

Both `\r` and `\n` line terminators are stripped, so Linux and Windows targets
parse the same way. Standard output and standard error are byte-bounded, and
standard error is drained concurrently so a chatty process cannot deadlock the
pipe. On timeout the process is killed and awaited, so no orphan remains. The
result records the executable's basename and the protocol version, not the full
command line or environment values, because a deployment may pass secrets
there.

## `HttpTarget`

`HttpTarget` invokes a remote HTTP endpoint with a versioned JSON
request/response mapping, an authentication hook, a retry policy, and trace
correlation.

```python
import httpx
from agentic_evalkit.targets.http import HttpTarget

def auth_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {get_token()}"}

target = HttpTarget(
    client=httpx.AsyncClient(timeout=30.0),
    url="https://my-agent.example.com/evaluate",
    name="my-agent",
    headers=auth_headers,
)
```

```yaml
target:
  kind: http
  url: https://my-agent.example.com/evaluate
  credential_hook: MY_AGENT_TOKEN   # read from this environment variable at run time
```

The manifest never carries a literal credential, only the *name* of an
environment variable (or, in Python, a header-provider callback). That keeps
secrets out of manifests, run artifacts, and version control.

- **Request.** `HttpTarget` POSTs a JSON body with `schema_version`,
  `sample_id`, `input`, `attempt`, and `trace_id`.
- **Response.** The endpoint must return a JSON object with a matching
  `sample_id` and, on success, an `output` object. A mismatched `sample_id` is
  an error.
- **Retries.** Only connection failures and HTTP 429/502/503/504 are retried,
  with bounded exponential backoff that honors a server `Retry-After` header.
  Validation errors and other 4xx or 5xx responses are never retried.
- **Timeouts.** An expired deadline maps to `ExecutionStatus.TIMEOUT`, distinct
  from a connection or application error. The CLI's HTTP client also has a fixed
  30-second limit on waiting for a response. A slower response is retried, then
  recorded as an `error`, even if the manifest's `timeout_seconds` is higher.
- **Redaction.** `Authorization`, `Proxy-Authorization` and `x-api-key` headers
  are replaced with `***redacted***` in every recorded evidence field.

For a full worked example, see the [HTTP agent example](http-agent-example.md).

## `OpenAiTarget` and `AnthropicTarget`

These two call a model API straight from a manifest, so you don't need a
wrapper around it. They use `httpx` from the base install, with no provider SDK.

```yaml
target:
  kind: openai                      # or anthropic
  model: your-model-name
  system_prompt: Answer with the number only.
  prompt_field: question
  temperature: 0
```

- **Endpoint.** `openai` posts to `/v1/chat/completions` and `anthropic` posts to
  `/v1/messages`. Set `base_url` to use a compatible server.
- **Credentials.** The key comes from `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`, or
  from the variable that `credential_hook` names. With a `base_url` and no
  `credential_hook`, no key is sent, so your key never goes to another host by
  accident.
- **Prompt.** `prompt_field` picks one input field, and `prompt_template` is a
  Jinja2 template. With neither, the target uses the first of `prompt`,
  `question`, `input`, `text` and `query` that holds a string, and otherwise
  sends the whole input as JSON.
- **Output.** The reply is stored under `output_key`, which is `answer` by
  default, next to the token counts and the model name that the API returned.
- **Output limit.** `openai` sends `max_tokens`. Some OpenAI reasoning models
  refuse that parameter, so leave it out for them. `anthropic` always needs a
  limit, and the default is 1024.
- **Retries.** As for `HttpTarget`, plus HTTP 500 and 529.

Every setting that changes the request is part of the target fingerprint, so
`compare` refuses two runs that used different ones.

## `McpTarget`

`McpTarget` speaks MCP (the Model Context Protocol) as newline-delimited
JSON-RPC 2.0 over a spawned server's standard input and output. Every
`execute()` spawns a fresh server process, completes the `initialize`
handshake if the server has one, makes exactly one `tools/call`, and tears the
process down. No server outlives a sample, so no
state leaks between samples and runs are reproducible and parallel-safe.

```python
from agentic_evalkit.targets.mcp import McpTarget

target = McpTarget(
    command=("python", "-m", "my_mcp_server"),
    tool_name="search",  # optional: pin the tool; samples then send only arguments
)
```

Each sample's `input` names the call: `{"tool": "search", "arguments": {...}}`.
If the target pins `tool_name`, the sample supplies only
`{"arguments": {...}}`, and a sample that names its own tool is rejected.
Unknown input keys are rejected, not ignored.

- **Status mapping.** A tool result with `isError: true` means the system under
  test ran and reported its own failure, so it maps to `FAILED`. A JSON-RPC
  error or transport breakdown (server exit, broken pipe, malformed frame,
  oversized line) maps to `ERROR`. An expired deadline maps to `TIMEOUT`.
- **Server-initiated traffic.** Notifications are ignored, a `ping` gets an
  empty result, and any other server request gets a JSON-RPC method-not-found
  error, matching the empty capabilities the client advertised.
- **Protocol version.** The client proposes revision 2025-11-25 in `initialize`
  and accepts whatever revision the server answers with. A server that supports
  only 2026-07-28 has no `initialize`, so when a server rejects it, the client
  sends `server/discover`. If the server lists 2026-07-28, the client makes the
  same tool call without a handshake. Otherwise the attempt reports the original
  `initialize` error. `environment_metadata["protocol_version"]` records which
  revision the run used
  ([ADR-0031](../adr/0031-mcp-stateless-fallback.md)).

Stdout and stderr bounds, the concurrent stderr drain, teardown, and the
hashed fingerprint (argument and environment values are never recorded in the
clear) match `SubprocessTarget`.

Manifest/CLI wiring for `McpTarget` is deliberately deferred
([ADR-0021](../adr/0021-mcp-stdio-execution-target.md)).

## `ClaudeAgentTarget`

`ClaudeAgentTarget` grades Claude itself. It drives the Claude Agent SDK, which
runs a locally installed Claude Code CLI, so it authenticates with your
**Claude subscription sign-in** rather than an API key. It needs the `claude`
extra and a one-time sign-in:

```bash
pip install 'agentic-evalkit[claude]'
claude
```

```python
from agentic_evalkit.targets import ClaudeAgentTarget

target = ClaudeAgentTarget(
    name="claude-baseline",
    model="claude-opus-5",
    prompt_field="question",       # which sample.input key holds the prompt
    system_prompt="Answer with a single number and nothing else.",
    effort="high",
    max_budget_usd=0.10,           # hard per-sample spend ceiling
)
```

- **Tools are off by default.** The harness runs with an empty tool set and an
  empty allow-list, so grading an answer cannot touch the filesystem, a shell,
  or the network. Pass `allowed_tools=[...]` only when you are deliberately
  evaluating agentic behavior rather than an answer.
- **API keys are blanked.** If the evaluating process has `ANTHROPIC_API_KEY`
  set, the target blanks it (and `ANTHROPIC_AUTH_TOKEN`) in the CLI subprocess.
  Otherwise the SDK would pass the inherited key to the CLI, which would
  authenticate against and bill an API account while the run reported itself as
  a subscription result. Pass `env={"ANTHROPIC_API_KEY": "..."}` to evaluate
  against an API key on purpose.
- **Telemetry.** Results carry `input_tokens`, `output_tokens`, `cost_usd`,
  `latency_ms`, `model_name`, and the session id as a `trace_refs` entry.
  `environment_metadata` records `auth: claude-subscription`. The CLI resolves
  credentials; this package never reads, stores, or forwards them.
- **Rate limits.** An exhausted subscription rate-limit window produces an
  `ERROR` result, not an empty answer, so a spent usage window is never graded
  as a wrong one ([ADR-0008](../adr/0008-statistical-comparability.md)).

!!! warning "Weaker reproducibility than an API-key target"

    The Agent SDK exposes no sampling temperature and no seed, so a run
    cannot be pinned to a fixed sampling configuration, and repeat runs vary
    by the model's own nondeterminism. Use multiple attempts and report the
    spread rather than treating one run as definitive. The
    `target_fingerprint` covers every setting that changes what the model is
    asked to do (model id, system prompt, effort, tool allow-list, turn
    ceiling), but it cannot detect a silent server-side model revision under a
    stable model id.

See [ADR-0006](../adr/0006-execution-target-boundary.md) for the full
target-boundary design, including the Windows-specific subprocess cancellation
behavior.
