# Providers

`agentic-evalkit` ships two dataset providers in the base install: `local`
(files on disk) and `huggingface` (Hub search plus Dataset Viewer). Both
implement the same async `DatasetProvider` protocol (`search`, `resolve`,
`preview`, `iter_records`, `healthcheck`), so Python callers and the CLI share
one code path.

## Local files

The `local` provider reads four formats from an allow-listed set of root
directories. From the CLI the only allowed root is the current working
directory, so the file must be inside it or in a folder below it. Saved
experiments also allow the folder that holds the experiment file.

- JSON: a top-level list of objects, or an object containing a `records`
  list.
- JSONL: one JSON object per nonblank line.
- CSV: parsed with `csv.DictReader` (header row required).
- YAML: a list of objects, parsed with `yaml.safe_load`.

Every row is validated as a JSON object and gets a zero-based string row ID and
a canonical-JSON SHA-256 digest, so the same logical row has the same digest in
any format. The dataset `revision` is the SHA-256 of the raw file bytes, so any
byte-level change is a new, immutable revision.

```bash
agentic-evalkit datasets inspect local:./my-dataset.jsonl
agentic-evalkit datasets preview local:./my-dataset.jsonl --limit 3
```

To run a manifest against a local file, set the `dataset` section's `provider`
to `local` and `dataset_id` to the file's path. In a manifest made by
`init --preset gsm8k`, this runs the GSM8K adapter and grader on your own rows.
Each row needs `question` and `answer` fields, with the final answer after
`####` as in GSM8K:

```yaml
dataset:
  provider: local
  dataset_id: my-dataset.jsonl
  config: main
  split: test
```

Local roots are not indexed recursively: `search` against the `local` provider
always returns an empty page. Point commands at the exact file path.

## Contamination and held-out datasets

Both built-in presets (`gsm8k`, `swe-bench-verified`) are long-public, widely
mirrored benchmarks. They carry
`contamination=ContaminationMetadata(status=ContaminationStatus.SUSPECT)`
([ADR-0013](../adr/0013-contamination-metadata-and-canaries.md)), so their
scores must not back a capability claim without an overlap or decontamination
check. `SUSPECT` is informative, not enforcing: the framework never refuses to
run a suspect preset, but it does not let the risk go unlabeled.

For a defensible held-out set, write your own rows, keep them unpublished, load
them with the local provider, and declare that provenance:

```python
from agentic_evalkit.models import ContaminationMetadata

metadata = ContaminationMetadata(
    held_out=True,
    canary_ids=("TRIPWIRE-ALPHA-001",),
)
```

- `held_out=True` records your statement that the dataset was never published,
  so it should not be in any model's pretraining corpus. Nothing verifies that
  statement or blocks a run because of it. The one check is that a `held_out`
  dataset cannot also set `public_since`; otherwise the flag is record-keeping
  for whoever reads the report. This is not the judge-calibration held-out
  corpus; see the field's docstring.
- Embed each `canary_ids` token in your task content, then check model outputs
  with `agentic_evalkit.graders.find_canary_leaks` and `canary_leak_evidence`.
  A canary echoed back is a memorization or leakage tripwire, and matching is
  normalization-insensitive, so case-mangled echoes are still caught.

## Hugging Face

The `huggingface` provider combines `huggingface_hub.HfApi` (search and
immutable revision metadata) with the Hugging Face Dataset Viewer HTTP API
(validity, splits, schema, rows, pagination, size, statistics, and Parquet
metadata). It never imports `datasets` or `pyarrow` and never sets
`trust_remote_code=True`, so it reads rows only through those HTTP APIs and
never runs code that a dataset ships. A dataset the Dataset Viewer cannot serve
fails resolution with a typed error such as `DatasetProviderUnavailable`.

Public datasets need no authentication:

```bash
agentic-evalkit datasets search "coding agents" --provider huggingface
agentic-evalkit datasets inspect hf:princeton-nlp/SWE-bench_Verified
agentic-evalkit datasets preview hf:openai/gsm8k --config main --split test --limit 3
```

### Private and gated datasets

The provider uses the standard Hugging Face credential order: the `HF_TOKEN`
environment variable, or a token stored by `hf auth login` or
`huggingface_hub.login()`. No `agentic-evalkit`-specific setup is needed. Set
`HF_TOKEN` before running the CLI or constructing `HuggingFaceDatasetProvider`,
and access follows the Hub's usual rules.

### What `resolve()` guarantees

Resolution is immutable. Once `resolve()` returns a `ResolvedDataset`, its
commit SHA, config, split, schema metadata, license, citation, and
gated-access flags are pinned for the life of that object.

Validity, dataset info, and splits are load-bearing: if any fails, the whole
resolution fails with a typed error (`DatasetNotFound`, `DatasetAccessDenied`,
`DatasetConfigRequired`, and so on). Size, statistics, and Parquet metadata are
best-effort. Many valid datasets lack statistics or a Parquet conversion, so a
failure there is recorded as an explicit absence instead of failing the
resolve.

### Cache and `--offline` mode

Every provider call goes through a content-addressed cache keyed by provider,
canonical dataset ID, immutable revision, config, split, and page offset/limit.
The cache holds two record types, full-dataset entries and page entries. Every
entry has a manifest and checksum, and corruption raises a typed
`DatasetIntegrityError`, distinct from a plain cache miss.

```bash
agentic-evalkit datasets pull hf:openai/gsm8k --config main --split test --limit 100
agentic-evalkit datasets preview hf:openai/gsm8k --config main --split test --limit 100 --offline
```

`pull` records an immutable cache entry at the resolved revision. It is a
snapshot, not a "keep this dataset up to date" operation. `--offline` serves
only exact, previously cached pages (same offset and limit) and never contacts a
provider. An uncached page raises `OfflineCacheMiss`; it does not return nothing
or fall back to the network.

The cache lives in the platform user-cache directory by default
(`%LOCALAPPDATA%` on Windows, `$XDG_CACHE_HOME` or `~/.cache` elsewhere). Set
`AGENTIC_EVALKIT_CACHE_DIR` to override it.

### Parallel and multi-process runs

When several processes or CI workers run at once, give each worker its own
cache directory with a distinct `AGENTIC_EVALKIT_CACHE_DIR`, so no two workers
ever write the same entry:

```bash
# Worker 1
AGENTIC_EVALKIT_CACHE_DIR=/cache/worker-1 agentic-evalkit run eval.yaml --yes
# Worker 2 (in parallel)
AGENTIC_EVALKIT_CACHE_DIR=/cache/worker-2 agentic-evalkit run eval.yaml --yes
```

Sharing one cache root across parallel workers is not recommended. It stays
correct, because every read verifies checksum, byte count, and key identity, so
a racing write fails closed with a typed `DatasetIntegrityError` and never
yields silently corrupt data. But:

- The per-key write lock serializes writers within one process only, so across
  processes there is no lock, and correctness rests on checksum-on-read.
- `Path.replace()` atomicity is not guaranteed on every Windows filesystem.
- Write contention causes transient re-downloads and integrity retries.

A shared root does give you a warm cache (each dataset downloaded once). To use
that, warm it in a single process first, then fan out read-only.

## Writing a custom provider

`agentic-evalkit` does not discover third-party providers automatically; there
is no entry-point scanning
([ADR-0019](../adr/0019-retract-unshipped-entry-point-plugin-discovery.md)
retracted the planned discovery routine). A custom provider is a plain object
that satisfies the async `DatasetProvider` protocol (the five methods above,
plus the `api_version` and `requires_network` attributes). Add it to the
`providers` mapping passed to `DatasetCatalog`:

```python
from agentic_evalkit.datasets.catalog import DatasetCatalog

catalog = DatasetCatalog(
    providers={"my-provider": my_provider_instance},
)
```

The CLI builds its catalog the same way. `build_catalog()` in
`src/agentic_evalkit/cli/datasets.py` constructs the built-in `local` and
`huggingface` providers and passes them to `DatasetCatalog`.

A provider name cannot shadow a built-in one (`local` and `huggingface` by
default, set by the `builtin_provider_names` constructor argument). A collision
raises a typed `PluginCompatibilityError` naming the provider. A caller that
constructs the genuine `local` and `huggingface` providers itself, as
`build_catalog()` does, passes `builtin_provider_names=()` to skip that check.

See [ADR-0019](../adr/0019-retract-unshipped-entry-point-plugin-discovery.md),
[ADR-0003](../adr/0003-provider-plugins-and-hugging-face-baseline.md), and
[ADR-0009](../adr/0009-optional-dependencies-and-plugins.md) for the plugin
policy.
