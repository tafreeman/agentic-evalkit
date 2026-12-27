# HTTP agent example

This guide evaluates a tool-using agent deployed as an HTTP service, using the
runnable code in
[`examples/http_agent/`](https://github.com/tafreeman/agentic-evalkit/tree/main/examples/http_agent).
That code evaluates a small local stub agent included with it, so it needs no
external dependencies, and the same manifest shape applies to a real endpoint.
The example depends on no particular agent runtime and works against any HTTP
service that accepts the request shape below.

## 1. Request/response mapping

`HttpTarget` POSTs a fixed JSON envelope to your agent's endpoint:

```json
{
  "schema_version": "1",
  "sample_id": "http-agent:0",
  "input": {"question": "What is the capital of France?"},
  "attempt": 1,
  "trace_id": null
}
```

Your endpoint must respond with a JSON object whose `sample_id` matches the
request and whose `output` carries the agent's answer in whatever shape your
grader expects:

```json
{
  "sample_id": "http-agent:0",
  "output": {"answer": "Paris", "tool_calls": ["search"]}
}
```

`agentic-evalkit` requires only that `output` is a JSON object, so choose a
schema that fits your agent and grade against that same schema.

## 2. Authentication and timeout

The manifest never carries a literal credential, only the *name* of an
environment variable. At run time the CLI reads it and sends it as a bearer
token. Set a timeout that fits your agent's worst-case latency:

```yaml
target:
  kind: http
  url: https://my-agent.example.com/evaluate
  credential_hook: MY_AGENT_API_TOKEN
timeout_seconds: 60.0
```

An expired deadline maps to `ExecutionStatus.TIMEOUT`, counted separately from
`error`, because a slow endpoint and a broken endpoint are different failures.
One limit applies on top: the CLI's HTTP client waits at most 30 seconds for a
response, then retries, then records an `error`. If your agent needs longer,
build `HttpTarget` in Python with your own `httpx.AsyncClient`. In a Python
integration, pass your own header-provider callback to
`HttpTarget(headers=...)`. `Authorization` headers are redacted from every
recorded evidence field either way. See [Targets](targets.md).

## 3. Objective schema grader

Before reaching for a model judge, check that the response is well-formed. The
example grades with a `SchemaGrader` that validates the response against a
Pydantic model:

```python
from pydantic import BaseModel

class AgentResponse(BaseModel):
    answer: str
    tool_calls: list[str] = []
```

```python
from pydantic import TypeAdapter
from agentic_evalkit.graders.composite import SchemaGrader

grader = SchemaGrader(name="agent-response-schema@1", adapter=TypeAdapter(AgentResponse))
```

This check is deterministic and instant, with no network call or model
inference, and it catches malformed responses, missing fields, and wrong types
before any costlier check runs. See [Graders](graders.md) for where it sits in
the evidence order and how to put a hard-gated schema check under an advisory
model judge with `CompositeGrader`.

## 4. Run it and read the report

You run the example from a source checkout, with the stub agent in one
terminal:

```bash
cd examples/http_agent
python stub_agent_server.py     # starts the local stub agent on 127.0.0.1:8765
```

Once the stub agent is running, run the Python driver in a second terminal:

```bash
cd examples/http_agent
python run_example.py
```

Expected output:

```text
outcomes: total=3 passed=3 failed=0 errors=0
report: .../<run_id>.json
```

Do not run `agentic-evalkit run eval.yaml` for this example. The CLI knows only
its built-in adapter and grader names, plus any pair that a `components:` file
supplies, and this example builds its own in Python (`http-agent-questions@1`
and `agent-response-schema@1`), so the CLI stops with exit code 2. `eval.yaml`
only shows the shape of an HTTP `target` block, as the [example's
README](https://github.com/tafreeman/agentic-evalkit/tree/main/examples/http_agent)
explains.

The report has the same canonical JSON shape as for any other target
(`provenance`, `manifest`, `resolved_dataset`, `summary`, and per-sample
`samples` with execution and grade evidence), so `compare` and `report` work on
it as they do for a callable or subprocess target.

The example is illustrative, not a release gate: it is not part of the
repository's test suite, because it starts a local server rather than testing a
contract this package owns.
