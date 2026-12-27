# HTTP agent example

This is a runnable example of evaluating an HTTP-based agent endpoint with
`agentic-evalkit`. It covers request/response mapping, an authentication hook,
a timeout, an objective schema grader, and a canonical report, and the [HTTP
agent guide](../../docs/guides/http-agent-example.md) explains each piece.

The example imports only `agentic-evalkit` public contracts (plus `httpx` and
`pydantic`, which `agentic-evalkit` already depends on). It is not part of the
automated test suite, so run it manually.

## Files

| File | Purpose |
|---|---|
| `stub_agent_server.py` | A minimal stdlib HTTP server standing in for a real agent endpoint, so the example runs with no external dependencies. |
| `questions.jsonl` | Three small questions with expected answers, read by the `local` provider. |
| `run_example.py` | The Python-API driver. It wires a local dataset, a custom adapter, an `HttpTarget`, and a `SchemaGrader` through `EvalRunner` and writes a canonical JSON report. |
| `eval.yaml` | A manifest showing the CLI's `target: {kind: http, ...}` block and `credential_hook`. For reference only; see "Running via the CLI" below. |

## Running the example

Start the stub agent from this directory in one terminal:

```bash
python stub_agent_server.py
```

Once it is running, start the driver in a second terminal:

```bash
python run_example.py
```

Expected output:

```text
outcomes: total=3 passed=3 failed=0 errors=0
report: .../<run_id>.json
```

The stub agent answers three fixed questions correctly, so all three samples
pass the schema grader. The canonical JSON report at the printed path has the
same shape (`provenance`, `manifest`, `resolved_dataset`, `summary`, `samples`)
as any other `agentic-evalkit` run, whatever the target kind.

## Running via the CLI

`agentic-evalkit run eval.yaml` does not work for this example, because the CLI
`run` command knows only its built-in adapter and grader names (listed in the
[CLI reference](../../docs/guides/cli-reference.md#run-an-evaluation)), plus
any pair that a manifest's `components:` file supplies. This example's
`http-agent-questions@1` adapter and `agent-response-schema@1` grader are built
in Python, so `run_example.py` is how it executes. `eval.yaml` remains a
reference for the `target` block when you use a built-in adapter and grader
against your own HTTP target, and the [targets
guide](../../docs/guides/targets.md) describes the shape of that block.

## Adapting this to a real agent

Point `_AGENT_URL` in `run_example.py` (or `target.url` in `eval.yaml`) at your
deployed agent endpoint instead of the stub. Set `credential_hook` (or your
header-provider callback) to your endpoint's real authentication, and change
`AgentResponse` in `run_example.py` to match your agent's response schema.
Nothing else in the pipeline needs to change.
