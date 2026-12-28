"""Unit tests for the provider that talks to Hugging Face: dataset search,
plus the "Dataset Viewer" API (Hugging Face's read-only HTTP API for
browsing a dataset's rows, splits, and stats without downloading the whole
dataset).

None of these tests touch the real network. Every Dataset Viewer HTTP call
is answered by ``httpx.MockTransport``, which replays real JSON responses
that were captured earlier and saved under ``tests/fixtures/huggingface/``.
Every call to the Hugging Face "Hub" (the separate API used to look up
dataset metadata and to search for datasets) goes through ``_FakeHub``, a
small stand-in for the two ``huggingface_hub.HfApi`` methods this provider
actually calls (``dataset_info`` and ``list_datasets``).

Fixture layout (see task brief: "you may nest per-dataset subdirs; document
your layout in the test module"):

- ``tests/fixtures/huggingface/*.json`` -- the seven endpoint responses the
  plan called for (``dataset_info``, ``is_valid``, ``splits``, ``rows``,
  ``size``, ``statistics``, ``parquet``), captured from the real API for
  ``openai/gsm8k`` (config ``main``, split ``test``).
- ``tests/fixtures/huggingface/swebench_verified/*.json`` -- the same seven
  responses, captured from the real API for
  ``princeton-nlp/SWE-bench_Verified`` (config ``default``, split ``test``).

Every fixture file is an exact, unedited copy of the real HTTP response body
(see the callback report for the exact URLs that were captured).

A separate suite that actually hits the real network (checking that both
presets resolve and preview two real rows) lives in
``tests/live/test_huggingface_live.py``, gated behind the ``live`` marker so
it doesn't run by default.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
import pytest

from agentic_evalkit.datasets.huggingface import (
    HuggingFaceDatasetProvider,
    _select_config_and_split,
)
from agentic_evalkit.errors import (
    DatasetAccessDenied,
    DatasetConfigRequired,
    DatasetNotFound,
    DatasetProviderUnavailable,
    DatasetRateLimited,
)
from agentic_evalkit.models import DatasetRef

if TYPE_CHECKING:
    from collections.abc import Iterable

_FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "huggingface"


def _load(*parts: str) -> dict[str, Any]:
    path = _FIXTURES.joinpath(*parts)
    payload: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return payload


# --- Captured fixture payloads (loaded once at import time) -----------------

GSM8K_DATASET_INFO = _load("dataset_info.json")
GSM8K_IS_VALID = _load("is_valid.json")
GSM8K_SPLITS = _load("splits.json")
GSM8K_ROWS = _load("rows.json")
GSM8K_SIZE = _load("size.json")
GSM8K_STATISTICS = _load("statistics.json")
GSM8K_PARQUET = _load("parquet.json")

SWE_DATASET_INFO = _load("swebench_verified", "dataset_info.json")
SWE_IS_VALID = _load("swebench_verified", "is_valid.json")
SWE_SPLITS = _load("swebench_verified", "splits.json")
SWE_ROWS = _load("swebench_verified", "rows.json")
SWE_SIZE = _load("swebench_verified", "size.json")
SWE_STATISTICS = _load("swebench_verified", "statistics.json")
SWE_PARQUET = _load("swebench_verified", "parquet.json")


class _FakeDatasetInfo:
    """Minimal stand-in for ``huggingface_hub.hf_api.DatasetInfo``."""

    def __init__(
        self,
        *,
        id: str,  # noqa: A002 -- mirrors huggingface_hub.hf_api.DatasetInfo's real field name
        sha: str | None,
        private: bool = False,
        gated: bool | str = False,
        downloads: int | None = None,
        tags: Iterable[str] = (),
        card_data: dict[str, Any] | None = None,
    ) -> None:
        self.id = id
        self.sha = sha
        self.private = private
        self.gated = gated
        self.downloads = downloads
        self.tags = list(tags)
        self.card_data = card_data


def _dataset_info_from_fixture(
    fixture: dict[str, Any], *, sha: str | None = None
) -> _FakeDatasetInfo:
    return _FakeDatasetInfo(
        id=fixture["id"],
        sha=sha if sha is not None else fixture["sha"],
        private=fixture["private"],
        gated=fixture["gated"],
        downloads=fixture.get("downloads"),
        tags=fixture.get("tags", ()),
        card_data=fixture.get("cardData"),
    )


class _FakeHub:
    """Test double for the subset of ``HfApi`` the provider calls.

    Configured with a mapping of ``repo_id`` to a ``_FakeDatasetInfo`` (or an
    exception instance to raise) so tests can drive Hub responses without a
    real ``HfApi`` or network access.
    """

    def __init__(
        self,
        *,
        sha: str | None = None,
        datasets: dict[str, _FakeDatasetInfo | Exception] | None = None,
        search_results: tuple[_FakeDatasetInfo, ...] = (),
    ) -> None:
        self._sha = sha
        self._datasets = datasets or {}
        self._search_results = search_results
        self.dataset_info_calls: list[tuple[str, str | None]] = []
        self.list_datasets_calls: list[dict[str, Any]] = []

    def dataset_info(
        self, repo_id: str, *, revision: str | None = None, **_: Any
    ) -> _FakeDatasetInfo:
        self.dataset_info_calls.append((repo_id, revision))
        if repo_id in self._datasets:
            configured = self._datasets[repo_id]
            if isinstance(configured, Exception):
                raise configured
            return configured
        if self._sha is not None:
            return _FakeDatasetInfo(id=repo_id, sha=self._sha)
        raise AssertionError(f"_FakeHub not configured for dataset_info({repo_id!r})")

    def list_datasets(self, **kwargs: Any) -> tuple[_FakeDatasetInfo, ...]:
        self.list_datasets_calls.append(kwargs)
        return self._search_results


def _handler_for(fixtures: dict[str, dict[str, Any]]) -> Any:
    """Build a MockTransport handler serving Dataset Viewer fixture payloads.

    ``fixtures`` maps an endpoint suffix (``"is-valid"``, ``"splits"``,
    ``"rows"``, ``"size"``, ``"statistics"``, ``"parquet"``) to the JSON
    payload it should return for any request whose path ends with that
    suffix.
    """

    def handler(request: httpx.Request) -> httpx.Response:
        for suffix, payload in fixtures.items():
            if request.url.path.endswith(f"/{suffix}"):
                return httpx.Response(200, json=payload)
        raise AssertionError(f"unexpected request: {request.method} {request.url}")

    return handler


def _handler_with_override(
    overrides: dict[str, httpx.Response | Any] | None = None,
) -> Any:
    """Build the standard 5-endpoint GSM8K-fixture handler with per-test overrides.

    By default every endpoint (``is-valid``, ``splits``, ``size``,
    ``statistics``, ``parquet``) returns its captured 200 GSM8K fixture.
    ``overrides`` lets a test replace the response for just the endpoint(s)
    it cares about, keyed by endpoint suffix. Each override value is either
    an ``httpx.Response`` (returned as-is) or a callable
    ``(request: httpx.Request) -> httpx.Response`` for tests that need
    stateful/dynamic behavior (e.g. failing once then succeeding).

    Any request whose path doesn't match one of the five known endpoints
    (or an extra endpoint introduced via ``overrides``, e.g. ``"rows"``)
    still raises ``AssertionError``, matching the previous inline handlers.
    """

    defaults: dict[str, httpx.Response] = {
        "is-valid": httpx.Response(200, json=GSM8K_IS_VALID),
        "splits": httpx.Response(200, json=GSM8K_SPLITS),
        "size": httpx.Response(200, json=GSM8K_SIZE),
        "statistics": httpx.Response(200, json=GSM8K_STATISTICS),
        "parquet": httpx.Response(200, json=GSM8K_PARQUET),
    }
    resolved_overrides = overrides or {}
    known_suffixes = {**defaults, **resolved_overrides}

    def handler(request: httpx.Request) -> httpx.Response:
        for suffix in known_suffixes:
            if request.url.path.endswith(f"/{suffix}"):
                override = resolved_overrides.get(suffix)
                if override is None:
                    return defaults[suffix]
                if isinstance(override, httpx.Response):
                    return override
                return override(request)
        raise AssertionError(f"unexpected request {request.url}")

    return handler


def _gsm8k_transport() -> httpx.MockTransport:
    return httpx.MockTransport(
        _handler_for(
            {
                "is-valid": GSM8K_IS_VALID,
                "splits": GSM8K_SPLITS,
                "rows": GSM8K_ROWS,
                "size": GSM8K_SIZE,
                "statistics": GSM8K_STATISTICS,
                "parquet": GSM8K_PARQUET,
            }
        )
    )


def _swe_transport() -> httpx.MockTransport:
    return httpx.MockTransport(
        _handler_for(
            {
                "is-valid": SWE_IS_VALID,
                "splits": SWE_SPLITS,
                "rows": SWE_ROWS,
                "size": SWE_SIZE,
                "statistics": SWE_STATISTICS,
                "parquet": SWE_PARQUET,
            }
        )
    )


def _gsm8k_ref(**overrides: Any) -> DatasetRef:
    fields: dict[str, Any] = {
        "provider": "huggingface",
        "dataset_id": "openai/gsm8k",
        "config": "main",
        "split": "test",
    }
    fields.update(overrides)
    return DatasetRef(**fields)


def _swe_ref(**overrides: Any) -> DatasetRef:
    fields: dict[str, Any] = {
        "provider": "huggingface",
        "dataset_id": "princeton-nlp/SWE-bench_Verified",
        "config": "default",
        "split": "test",
    }
    fields.update(overrides)
    return DatasetRef(**fields)


# --- Step 1 (copied word-for-word from the plan doc): request shape and pagination ---


@pytest.mark.asyncio
async def test_preview_always_sends_resolved_config_and_split() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path.endswith("/splits"):
            return httpx.Response(200, json={"splits": [{"config": "default", "split": "test"}]})
        return httpx.Response(
            200,
            json={
                "rows": [{"row_idx": 0, "row": {"instance_id": "x"}}],
                "num_rows_total": 1,
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = HuggingFaceDatasetProvider(client=client, hub=_FakeHub(sha="abc123"))
    resolved = await provider.resolve(
        DatasetRef(
            provider="huggingface",
            dataset_id="princeton-nlp/SWE-bench_Verified",
            config="default",
            split="test",
        )
    )
    await provider.preview(resolved, offset=0, limit=1)
    row_request = seen[-1]
    assert row_request.url.params["config"] == "default"
    assert row_request.url.params["split"] == "test"
    await client.aclose()


# --- resolve(): captured fixtures for both verified presets ------------------


@pytest.mark.asyncio
async def test_resolve_gsm8k_from_captured_fixtures() -> None:
    client = httpx.AsyncClient(transport=_gsm8k_transport())
    hub = _FakeHub(datasets={"openai/gsm8k": _dataset_info_from_fixture(GSM8K_DATASET_INFO)})
    provider = HuggingFaceDatasetProvider(client=client, hub=hub)

    resolved = await provider.resolve(_gsm8k_ref())

    assert resolved.dataset_id == "openai/gsm8k"
    assert resolved.revision == GSM8K_DATASET_INFO["sha"]
    assert resolved.config == "main"
    assert resolved.split == "test"
    assert resolved.row_count == 1319
    assert resolved.license == "mit"
    assert resolved.gated is False
    # A single call to the Hub's dataset_info gives us both the commit SHA
    # (the exact version identifier for this dataset, like a git commit
    # hash) and the "dataset card" metadata (the dataset's
    # description/license/tags -- like a structured README) in one response.
    # So resolve() must only need to call the Hub once in total for this
    # dataset, not once per field it reads off the response.
    assert hub.dataset_info_calls == [("openai/gsm8k", None)]
    await client.aclose()


@pytest.mark.asyncio
async def test_resolve_swebench_verified_from_captured_fixtures() -> None:
    client = httpx.AsyncClient(transport=_swe_transport())
    hub = _FakeHub(
        datasets={"princeton-nlp/SWE-bench_Verified": _dataset_info_from_fixture(SWE_DATASET_INFO)}
    )
    provider = HuggingFaceDatasetProvider(client=client, hub=hub)

    resolved = await provider.resolve(_swe_ref())

    assert resolved.dataset_id == "princeton-nlp/SWE-bench_Verified"
    assert resolved.revision == SWE_DATASET_INFO["sha"]
    assert resolved.config == "default"
    assert resolved.split == "test"
    assert resolved.row_count == 500
    await client.aclose()


@pytest.mark.asyncio
async def test_resolve_requires_nonempty_commit_sha() -> None:
    client = httpx.AsyncClient(transport=_gsm8k_transport())
    hub = _FakeHub(
        datasets={"openai/gsm8k": _dataset_info_from_fixture(GSM8K_DATASET_INFO, sha="")}
    )
    provider = HuggingFaceDatasetProvider(client=client, hub=hub)

    with pytest.raises(DatasetProviderUnavailable):
        await provider.resolve(_gsm8k_ref())
    await client.aclose()


@pytest.mark.asyncio
async def test_resolve_ambiguous_config_raises_config_required() -> None:
    """gsm8k has two configs (main, socratic); omitting config is ambiguous."""
    client = httpx.AsyncClient(transport=_gsm8k_transport())
    hub = _FakeHub(datasets={"openai/gsm8k": _dataset_info_from_fixture(GSM8K_DATASET_INFO)})
    provider = HuggingFaceDatasetProvider(client=client, hub=hub)

    with pytest.raises(DatasetConfigRequired):
        await provider.resolve(_gsm8k_ref(config=None, split=None))
    await client.aclose()


@pytest.mark.asyncio
async def test_resolve_unique_split_can_be_inferred() -> None:
    """A dataset with exactly one config/split pair matching the ref infers it."""
    client = httpx.AsyncClient(transport=_swe_transport())
    hub = _FakeHub(
        datasets={"princeton-nlp/SWE-bench_Verified": _dataset_info_from_fixture(SWE_DATASET_INFO)}
    )
    provider = HuggingFaceDatasetProvider(client=client, hub=hub)

    resolved = await provider.resolve(_swe_ref(config=None, split=None))

    assert resolved.config == "default"
    assert resolved.split == "test"
    await client.aclose()


# --- Best-effort endpoints: size/statistics/parquet failures don't fail resolve


@pytest.mark.asyncio
async def test_size_failure_is_recorded_not_fatal() -> None:
    handler = _handler_with_override(
        {"size": httpx.Response(500, json={"error": "internal error"})}
    )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    hub = _FakeHub(datasets={"openai/gsm8k": _dataset_info_from_fixture(GSM8K_DATASET_INFO)})
    provider = HuggingFaceDatasetProvider(client=client, hub=hub, sleep=_no_op_sleep, max_retries=0)

    resolved = await provider.resolve(_gsm8k_ref())

    # resolve() succeeds despite /size failing; absence is recorded, not fatal.
    assert resolved.row_count is None
    assert resolved.schema_metadata.get("size_available") is False
    await client.aclose()


@pytest.mark.asyncio
async def test_statistics_and_parquet_failure_is_recorded_not_fatal() -> None:
    handler = _handler_with_override(
        {
            "statistics": httpx.Response(404, json={"error": "no statistics"}),
            "parquet": httpx.Response(404, json={"error": "no parquet"}),
        }
    )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    hub = _FakeHub(datasets={"openai/gsm8k": _dataset_info_from_fixture(GSM8K_DATASET_INFO)})
    provider = HuggingFaceDatasetProvider(client=client, hub=hub, sleep=_no_op_sleep, max_retries=0)

    resolved = await provider.resolve(_gsm8k_ref())

    assert resolved.row_count == 1319  # /size succeeded
    assert resolved.schema_metadata.get("statistics_available") is False
    assert resolved.schema_metadata.get("parquet_available") is False
    await client.aclose()


# --- Errors from endpoints resolve() actually depends on classify correctly ---
#
# Unlike the best-effort endpoints above (where a failure is tolerated and
# resolve() still succeeds), these are endpoints resolve() cannot succeed
# without. Each kind of failure from them must be turned into the right,
# specific exception type.


@pytest.mark.asyncio
async def test_is_valid_404_raises_dataset_not_found() -> None:
    handler = _handler_with_override({"is-valid": httpx.Response(404, json={"error": "not found"})})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    hub = _FakeHub(sha="deadbeef")
    provider = HuggingFaceDatasetProvider(client=client, hub=hub, sleep=_no_op_sleep, max_retries=0)

    with pytest.raises(DatasetNotFound):
        await provider.resolve(_gsm8k_ref())
    await client.aclose()


@pytest.mark.asyncio
async def test_is_valid_403_raises_dataset_access_denied() -> None:
    handler = _handler_with_override({"is-valid": httpx.Response(403, json={"error": "forbidden"})})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    hub = _FakeHub(sha="deadbeef")
    provider = HuggingFaceDatasetProvider(client=client, hub=hub, sleep=_no_op_sleep, max_retries=0)

    with pytest.raises(DatasetAccessDenied):
        await provider.resolve(_gsm8k_ref())
    await client.aclose()


@pytest.mark.asyncio
async def test_is_valid_401_raises_dataset_access_denied() -> None:
    handler = _handler_with_override(
        {"is-valid": httpx.Response(401, json={"error": "unauthorized"})}
    )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    hub = _FakeHub(sha="deadbeef")
    provider = HuggingFaceDatasetProvider(client=client, hub=hub, sleep=_no_op_sleep, max_retries=0)

    with pytest.raises(DatasetAccessDenied):
        await provider.resolve(_gsm8k_ref())
    await client.aclose()


@pytest.mark.asyncio
async def test_splits_422_raises_dataset_config_required() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/is-valid"):
            return httpx.Response(200, json=GSM8K_IS_VALID)
        if request.url.path.endswith("/splits"):
            return httpx.Response(422, json={"error": "invalid config"})
        raise AssertionError(f"unexpected request {request.url}")

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    hub = _FakeHub(datasets={"openai/gsm8k": _dataset_info_from_fixture(GSM8K_DATASET_INFO)})
    provider = HuggingFaceDatasetProvider(client=client, hub=hub, sleep=_no_op_sleep, max_retries=0)

    with pytest.raises(DatasetConfigRequired):
        await provider.resolve(_gsm8k_ref())
    await client.aclose()


@pytest.mark.asyncio
async def test_transport_error_on_is_valid_raises_provider_unavailable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("boom", request=request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    hub = _FakeHub(sha="deadbeef")
    provider = HuggingFaceDatasetProvider(client=client, hub=hub, sleep=_no_op_sleep, max_retries=0)

    with pytest.raises(DatasetProviderUnavailable):
        await provider.resolve(_gsm8k_ref())
    await client.aclose()


@pytest.mark.asyncio
async def test_dataset_info_not_found_raises_dataset_not_found() -> None:
    from agentic_evalkit.errors import DatasetNotFound as ProviderDatasetNotFound

    handler = _handler_with_override()

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    hub = _FakeHub(datasets={"openai/gsm8k": ProviderDatasetNotFound(message="missing")})
    provider = HuggingFaceDatasetProvider(client=client, hub=hub, sleep=_no_op_sleep, max_retries=0)

    with pytest.raises(DatasetNotFound):
        await provider.resolve(_gsm8k_ref())
    await client.aclose()


# --- Retry policy -------------------------------------------------------------


async def _no_op_sleep(_seconds: float) -> None:
    return None


@pytest.mark.asyncio
async def test_429_then_200_succeeds() -> None:
    attempts = {"is-valid": 0}

    def is_valid_once_then_ok(request: httpx.Request) -> httpx.Response:
        attempts["is-valid"] += 1
        if attempts["is-valid"] == 1:
            return httpx.Response(429, headers={"Retry-After": "0"}, json={"error": "slow down"})
        return httpx.Response(200, json=GSM8K_IS_VALID)

    handler = _handler_with_override({"is-valid": is_valid_once_then_ok})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    hub = _FakeHub(datasets={"openai/gsm8k": _dataset_info_from_fixture(GSM8K_DATASET_INFO)})
    provider = HuggingFaceDatasetProvider(client=client, hub=hub, sleep=_no_op_sleep)

    resolved = await provider.resolve(_gsm8k_ref())

    assert resolved.dataset_id == "openai/gsm8k"
    assert attempts["is-valid"] == 2
    await client.aclose()


@pytest.mark.asyncio
async def test_repeated_429_raises_dataset_rate_limited() -> None:
    handler = _handler_with_override(
        {"is-valid": httpx.Response(429, headers={"Retry-After": "0"}, json={"error": "slow down"})}
    )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    hub = _FakeHub(sha="deadbeef")
    provider = HuggingFaceDatasetProvider(client=client, hub=hub, sleep=_no_op_sleep, max_retries=3)

    with pytest.raises(DatasetRateLimited):
        await provider.resolve(_gsm8k_ref())
    await client.aclose()


@pytest.mark.asyncio
async def test_nonretryable_4xx_attempted_once() -> None:
    attempts = {"is-valid": 0}

    def is_valid_not_found(request: httpx.Request) -> httpx.Response:
        attempts["is-valid"] += 1
        return httpx.Response(404, json={"error": "not found"})

    handler = _handler_with_override({"is-valid": is_valid_not_found})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    hub = _FakeHub(sha="deadbeef")
    provider = HuggingFaceDatasetProvider(client=client, hub=hub, sleep=_no_op_sleep, max_retries=3)

    with pytest.raises(DatasetNotFound):
        await provider.resolve(_gsm8k_ref())
    assert attempts["is-valid"] == 1
    await client.aclose()


@pytest.mark.asyncio
async def test_502_is_retried_and_recovers() -> None:
    attempts = {"is-valid": 0}

    def is_valid_bad_gateway_then_ok(request: httpx.Request) -> httpx.Response:
        attempts["is-valid"] += 1
        if attempts["is-valid"] < 2:
            return httpx.Response(502, text="bad gateway")
        return httpx.Response(200, json=GSM8K_IS_VALID)

    handler = _handler_with_override({"is-valid": is_valid_bad_gateway_then_ok})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    hub = _FakeHub(datasets={"openai/gsm8k": _dataset_info_from_fixture(GSM8K_DATASET_INFO)})
    provider = HuggingFaceDatasetProvider(client=client, hub=hub, sleep=_no_op_sleep)

    resolved = await provider.resolve(_gsm8k_ref())
    assert resolved.dataset_id == "openai/gsm8k"
    assert attempts["is-valid"] == 2
    await client.aclose()


@pytest.mark.asyncio
async def test_connect_error_is_retried_then_raises_unavailable() -> None:
    attempts = {"is-valid": 0}

    def is_valid_connect_error(request: httpx.Request) -> httpx.Response:
        attempts["is-valid"] += 1
        raise httpx.ConnectError("boom", request=request)

    handler = _handler_with_override({"is-valid": is_valid_connect_error})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    hub = _FakeHub(sha="deadbeef")
    provider = HuggingFaceDatasetProvider(client=client, hub=hub, sleep=_no_op_sleep, max_retries=2)

    with pytest.raises(DatasetProviderUnavailable):
        await provider.resolve(_gsm8k_ref())
    # 1 initial attempt + 2 retries = 3 total attempts.
    assert attempts["is-valid"] == 3
    await client.aclose()


# --- preview() / iter_records() ----------------------------------------------


@pytest.mark.asyncio
async def test_preview_converts_rows_to_source_records() -> None:
    client = httpx.AsyncClient(transport=_gsm8k_transport())
    hub = _FakeHub(datasets={"openai/gsm8k": _dataset_info_from_fixture(GSM8K_DATASET_INFO)})
    provider = HuggingFaceDatasetProvider(client=client, hub=hub)
    resolved = await provider.resolve(_gsm8k_ref())

    page = await provider.preview(resolved, offset=0, limit=2)

    assert page.offset == 0
    assert page.total_rows == 1319
    assert len(page.records) == 2
    assert page.records[0].row_id == "0"
    first_question = page.records[0].data["question"]
    assert isinstance(first_question, str)
    assert first_question.startswith("Janet")
    assert page.records[0].digest.startswith("sha256:")
    await client.aclose()


@pytest.mark.asyncio
async def test_preview_page_capped_at_100() -> None:
    seen: list[httpx.Request] = []
    inner_handler = _handler_with_override({"rows": httpx.Response(200, json=GSM8K_ROWS)})

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return inner_handler(request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    hub = _FakeHub(datasets={"openai/gsm8k": _dataset_info_from_fixture(GSM8K_DATASET_INFO)})
    provider = HuggingFaceDatasetProvider(client=client, hub=hub)
    resolved = await provider.resolve(_gsm8k_ref())

    await provider.preview(resolved, offset=0, limit=500)

    rows_requests = [r for r in seen if r.url.path.endswith("/rows")]
    assert len(rows_requests) == 1
    assert rows_requests[0].url.params["length"] == "100"


@pytest.mark.asyncio
async def test_iter_records_stops_at_caller_limit() -> None:
    call_count = {"rows": 0}

    def rows_page(request: httpx.Request) -> httpx.Response:
        call_count["rows"] += 1
        offset = int(request.url.params["offset"])
        return httpx.Response(
            200,
            json={
                "rows": [
                    {"row_idx": offset, "row": {"question": "q", "answer": "a"}},
                    {"row_idx": offset + 1, "row": {"question": "q2", "answer": "a2"}},
                ],
                "num_rows_total": 1319,
            },
        )

    handler = _handler_with_override({"rows": rows_page})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    hub = _FakeHub(datasets={"openai/gsm8k": _dataset_info_from_fixture(GSM8K_DATASET_INFO)})
    provider = HuggingFaceDatasetProvider(client=client, hub=hub)
    resolved = await provider.resolve(_gsm8k_ref())

    records = [record async for record in provider.iter_records(resolved, offset=0, limit=3)]

    assert len(records) == 3
    assert call_count["rows"] >= 1


@pytest.mark.asyncio
async def test_iter_records_stops_on_empty_page() -> None:
    handler = _handler_with_override(
        {"rows": httpx.Response(200, json={"rows": [], "num_rows_total": 0})}
    )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    hub = _FakeHub(datasets={"openai/gsm8k": _dataset_info_from_fixture(GSM8K_DATASET_INFO)})
    provider = HuggingFaceDatasetProvider(client=client, hub=hub)
    resolved = await provider.resolve(_gsm8k_ref())

    records = [record async for record in provider.iter_records(resolved, offset=0, limit=None)]

    assert records == []


# --- search() -----------------------------------------------------------------


@pytest.mark.asyncio
async def test_search_maps_hub_results_to_search_hits() -> None:
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    hub = _FakeHub(
        search_results=(
            _FakeDatasetInfo(
                id="openai/gsm8k",
                sha="740312add88f781978c0658806c59bc2815b9866",
                private=False,
                gated=False,
                downloads=934833,
                tags=["language:en", "license:mit"],
                card_data={"license": ["mit"]},
            ),
        )
    )
    provider = HuggingFaceDatasetProvider(client=client, hub=hub)

    page = await provider.search("gsm8k", limit=5)

    assert len(page.hits) == 1
    hit = page.hits[0]
    assert hit.dataset_id == "openai/gsm8k"
    assert hit.provider == "huggingface"
    assert hit.revision == "740312add88f781978c0658806c59bc2815b9866"
    assert hit.downloads == 934833
    assert hit.gated is False
    assert hit.private is False
    assert "license:mit" in hit.tags
    assert hub.list_datasets_calls[0]["search"] == "gsm8k"
    assert hub.list_datasets_calls[0]["limit"] == 5
    await client.aclose()


# --- healthcheck() --------------------------------------------------------------


@pytest.mark.asyncio
async def test_healthcheck_ok_reports_latency() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/is-valid")
        assert request.url.params["dataset"] == "openai/gsm8k"
        return httpx.Response(200, json=GSM8K_IS_VALID)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = HuggingFaceDatasetProvider(client=client, hub=_FakeHub(sha="deadbeef"))

    health = await provider.healthcheck()

    assert health.status == "ok"
    assert health.latency_ms is not None
    assert health.latency_ms >= 0
    await client.aclose()


@pytest.mark.asyncio
async def test_healthcheck_error_reports_error_status() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("boom", request=request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = HuggingFaceDatasetProvider(
        client=client, hub=_FakeHub(sha="deadbeef"), sleep=_no_op_sleep, max_retries=0
    )

    health = await provider.healthcheck()

    assert health.status == "error"
    assert health.error_code == "dataset_provider_unavailable"
    await client.aclose()


@pytest.mark.asyncio
async def test_healthcheck_rate_limited_reports_degraded() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, headers={"Retry-After": "1"}, json={"error": "slow down"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = HuggingFaceDatasetProvider(
        client=client, hub=_FakeHub(sha="deadbeef"), sleep=_no_op_sleep, max_retries=0
    )

    health = await provider.healthcheck()

    assert health.status == "degraded"
    assert health.error_code == "dataset_rate_limited"
    await client.aclose()


@pytest.mark.asyncio
async def test_healthcheck_reports_degraded_when_no_capability_is_usable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"preview": False, "viewer": False, "search": False, "filter": False},
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = HuggingFaceDatasetProvider(client=client, hub=_FakeHub(sha="deadbeef"))

    health = await provider.healthcheck()

    assert health.status == "degraded"
    assert health.error_code == "dataset_provider_unavailable"
    await client.aclose()


# --- Additional edge cases: malformed responses and alternate shapes --------


@pytest.mark.asyncio
async def test_check_is_valid_rejects_all_capabilities_false() -> None:
    handler = _handler_with_override(
        {"is-valid": httpx.Response(200, json={"preview": False, "viewer": False})}
    )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    hub = _FakeHub(sha="deadbeef")
    provider = HuggingFaceDatasetProvider(client=client, hub=hub, sleep=_no_op_sleep, max_retries=0)

    with pytest.raises(DatasetProviderUnavailable):
        await provider.resolve(_gsm8k_ref())
    await client.aclose()


@pytest.mark.asyncio
async def test_malformed_retry_after_header_falls_back_to_jittered_backoff() -> None:
    """A non-numeric Retry-After must not crash retry scheduling."""
    attempts = {"is-valid": 0}

    def is_valid_bad_retry_after_then_ok(request: httpx.Request) -> httpx.Response:
        attempts["is-valid"] += 1
        if attempts["is-valid"] == 1:
            return httpx.Response(
                429, headers={"Retry-After": "not-a-number"}, json={"error": "slow down"}
            )
        return httpx.Response(200, json=GSM8K_IS_VALID)

    handler = _handler_with_override({"is-valid": is_valid_bad_retry_after_then_ok})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    hub = _FakeHub(datasets={"openai/gsm8k": _dataset_info_from_fixture(GSM8K_DATASET_INFO)})
    provider = HuggingFaceDatasetProvider(client=client, hub=hub, sleep=_no_op_sleep)

    resolved = await provider.resolve(_gsm8k_ref())

    assert resolved.dataset_id == "openai/gsm8k"
    assert attempts["is-valid"] == 2
    await client.aclose()


@pytest.mark.asyncio
async def test_malformed_splits_shape_raises_provider_unavailable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/is-valid"):
            return httpx.Response(200, json=GSM8K_IS_VALID)
        if request.url.path.endswith("/splits"):
            return httpx.Response(200, json={"splits": "not-a-list"})
        raise AssertionError(f"unexpected request {request.url}")

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    hub = _FakeHub(datasets={"openai/gsm8k": _dataset_info_from_fixture(GSM8K_DATASET_INFO)})
    provider = HuggingFaceDatasetProvider(client=client, hub=hub, sleep=_no_op_sleep, max_retries=0)

    with pytest.raises(DatasetProviderUnavailable):
        await provider.resolve(_gsm8k_ref())
    await client.aclose()


@pytest.mark.asyncio
async def test_dataset_info_unexpected_exception_raises_provider_unavailable() -> None:
    handler = _handler_with_override()

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    hub = _FakeHub(datasets={"openai/gsm8k": RuntimeError("Hub is down")})
    provider = HuggingFaceDatasetProvider(client=client, hub=hub, sleep=_no_op_sleep, max_retries=0)

    with pytest.raises(DatasetProviderUnavailable):
        await provider.resolve(_gsm8k_ref())
    await client.aclose()


@pytest.mark.asyncio
async def test_explicit_config_and_split_not_in_splits_raises_config_required() -> None:
    client = httpx.AsyncClient(transport=_gsm8k_transport())
    hub = _FakeHub(datasets={"openai/gsm8k": _dataset_info_from_fixture(GSM8K_DATASET_INFO)})
    provider = HuggingFaceDatasetProvider(client=client, hub=hub)

    with pytest.raises(DatasetConfigRequired):
        await provider.resolve(_gsm8k_ref(config="main", split="nonexistent"))
    await client.aclose()


@pytest.mark.asyncio
async def test_config_given_split_omitted_infers_unique_split() -> None:
    client = httpx.AsyncClient(transport=_swe_transport())
    hub = _FakeHub(
        datasets={"princeton-nlp/SWE-bench_Verified": _dataset_info_from_fixture(SWE_DATASET_INFO)}
    )
    provider = HuggingFaceDatasetProvider(client=client, hub=hub)

    resolved = await provider.resolve(_swe_ref(split=None))

    assert resolved.config == "default"
    assert resolved.split == "test"
    await client.aclose()


@pytest.mark.asyncio
async def test_search_forwards_filters_and_maps_hub_failure() -> None:
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    hub = _FakeHub(search_results=())
    provider = HuggingFaceDatasetProvider(client=client, hub=hub)

    await provider.search("gsm8k", filters={"language": "en"}, limit=3)

    assert hub.list_datasets_calls[0]["language"] == "en"
    await client.aclose()


@pytest.mark.asyncio
async def test_search_hub_failure_raises_provider_unavailable() -> None:
    class _FailingHub(_FakeHub):
        def list_datasets(self, **kwargs: Any) -> tuple[_FakeDatasetInfo, ...]:
            raise RuntimeError("Hub search is down")

    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    provider = HuggingFaceDatasetProvider(client=client, hub=_FailingHub())

    with pytest.raises(DatasetProviderUnavailable):
        await provider.search("gsm8k")
    await client.aclose()


class _RealisticCardData:
    """Mimics ``huggingface_hub.repocard_data.DatasetCardData``'s ``to_dict()`` shape."""

    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    def to_dict(self) -> dict[str, Any]:
        return dict(self._payload)


@pytest.mark.asyncio
async def test_card_data_object_with_to_dict_is_converted() -> None:
    client = httpx.AsyncClient(transport=_gsm8k_transport())
    info = _FakeDatasetInfo(
        id="openai/gsm8k",
        sha=GSM8K_DATASET_INFO["sha"],
        private=False,
        gated=False,
        card_data=_RealisticCardData({"license": ["mit"], "citation": "@misc{gsm8k}"}),  # type: ignore[arg-type]
    )
    hub = _FakeHub(datasets={"openai/gsm8k": info})
    provider = HuggingFaceDatasetProvider(client=client, hub=hub)

    resolved = await provider.resolve(_gsm8k_ref())

    assert resolved.license == "mit"
    assert resolved.citation == "@misc{gsm8k}"
    await client.aclose()


@pytest.mark.asyncio
async def test_iter_records_stops_exactly_at_limit_mid_page() -> None:
    """The caller limit falls inside a page rather than on a page boundary."""

    handler = _handler_with_override(
        {
            "rows": httpx.Response(
                200,
                json={
                    "rows": [
                        {"row_idx": i, "row": {"question": f"q{i}", "answer": f"a{i}"}}
                        for i in range(5)
                    ],
                    "num_rows_total": 1319,
                },
            )
        }
    )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    hub = _FakeHub(datasets={"openai/gsm8k": _dataset_info_from_fixture(GSM8K_DATASET_INFO)})
    provider = HuggingFaceDatasetProvider(client=client, hub=hub)
    resolved = await provider.resolve(_gsm8k_ref())

    records = [record async for record in provider.iter_records(resolved, offset=0, limit=2)]

    assert [record.row_id for record in records] == ["0", "1"]


@pytest.mark.asyncio
async def test_iter_records_stops_exactly_at_upstream_total() -> None:
    """current_offset reaching num_rows_total exactly must stop, not overshoot."""

    handler = _handler_with_override(
        {
            "rows": httpx.Response(
                200,
                json={
                    "rows": [{"row_idx": 0, "row": {"question": "q", "answer": "a"}}],
                    "num_rows_total": 1,
                },
            )
        }
    )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    hub = _FakeHub(datasets={"openai/gsm8k": _dataset_info_from_fixture(GSM8K_DATASET_INFO)})
    provider = HuggingFaceDatasetProvider(client=client, hub=hub)
    resolved = await provider.resolve(_gsm8k_ref())

    records = [record async for record in provider.iter_records(resolved, offset=0, limit=None)]

    assert len(records) == 1


# --- create() async context manager ------------------------------------------


@pytest.mark.asyncio
async def test_create_returns_context_manager_owning_its_client() -> None:
    async with HuggingFaceDatasetProvider.create() as provider:
        assert isinstance(provider, HuggingFaceDatasetProvider)
        assert provider.api_version == "1"


def test_select_config_and_split_says_when_nothing_matches() -> None:
    splits = [{"config": "default", "split": "train"}]
    ref = DatasetRef(provider="huggingface", dataset_id="o/d", config="nope")
    with pytest.raises(DatasetConfigRequired, match="no config/split combination matching"):
        _select_config_and_split(ref, splits)


def test_select_config_and_split_says_when_several_match() -> None:
    splits = [{"config": "a", "split": "train"}, {"config": "b", "split": "train"}]
    ref = DatasetRef(provider="huggingface", dataset_id="o/d")
    with pytest.raises(DatasetConfigRequired, match="multiple config/split combinations"):
        _select_config_and_split(ref, splits)


# --- Concurrency: max_concurrency validation, two-phase resolve, prefetching ---


def _pending_background_tasks() -> list[asyncio.Task[Any]]:
    current = asyncio.current_task()
    return [t for t in asyncio.all_tasks() if t is not current and not t.done()]


@pytest.mark.parametrize("bad_value", [0, -1, -10, False])
def test_max_concurrency_validation_rejects_invalid_values(bad_value: Any) -> None:
    client = httpx.AsyncClient(transport=_gsm8k_transport())
    hub = _FakeHub(sha="deadbeef")

    with pytest.raises(ValueError, match="max_concurrency"):
        HuggingFaceDatasetProvider(client=client, hub=hub, max_concurrency=bad_value)

    with pytest.raises(ValueError, match="max_concurrency"):
        HuggingFaceDatasetProvider.create(hub=hub, max_concurrency=bad_value)


@pytest.mark.asyncio
async def test_create_forwards_max_concurrency() -> None:
    async with HuggingFaceDatasetProvider.create(max_concurrency=2) as provider:
        assert provider._max_concurrency == 2


@pytest.mark.asyncio
async def test_resolve_runs_in_two_concurrent_phases() -> None:
    """Six delayed calls complete in ~2 delay intervals, not 6 sequential ones."""
    delay = 0.05
    in_flight = 0
    peak_phase1 = 0
    peak_phase2 = 0
    phase2_endpoints = {"size", "statistics", "parquet"}
    payloads: dict[str, dict[str, Any]] = {
        "is-valid": GSM8K_IS_VALID,
        "splits": GSM8K_SPLITS,
        "size": GSM8K_SIZE,
        "statistics": GSM8K_STATISTICS,
        "parquet": GSM8K_PARQUET,
    }

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal in_flight, peak_phase1, peak_phase2
        endpoint = request.url.path.rsplit("/", 1)[-1]
        in_flight += 1
        if endpoint in phase2_endpoints:
            peak_phase2 = max(peak_phase2, in_flight)
        else:
            peak_phase1 = max(peak_phase1, in_flight)
        try:
            await asyncio.sleep(delay)
            return httpx.Response(200, json=payloads[endpoint])
        finally:
            in_flight -= 1

    class _DelayedHub(_FakeHub):
        def dataset_info(
            self, repo_id: str, *, revision: str | None = None, **kwargs: Any
        ) -> _FakeDatasetInfo:
            nonlocal in_flight, peak_phase1
            in_flight += 1
            peak_phase1 = max(peak_phase1, in_flight)
            try:
                time.sleep(delay)
                return super().dataset_info(repo_id, revision=revision, **kwargs)
            finally:
                in_flight -= 1

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    hub = _DelayedHub(datasets={"openai/gsm8k": _dataset_info_from_fixture(GSM8K_DATASET_INFO)})
    provider = HuggingFaceDatasetProvider(client=client, hub=hub)

    started = time.monotonic()
    resolved = await provider.resolve(_gsm8k_ref())
    elapsed = time.monotonic() - started

    assert resolved.row_count == 1319
    assert resolved.schema_metadata["size_available"] is True
    assert resolved.schema_metadata["statistics_available"] is True
    assert resolved.schema_metadata["parquet_available"] is True
    assert peak_phase1 == 3
    assert peak_phase2 == 3
    # Two concurrent phases should finish far faster than 6 sequential delays (0.30s).
    assert elapsed < delay * 4.5
    assert _pending_background_tasks() == []
    await client.aclose()


@pytest.mark.asyncio
async def test_resolve_phase_one_precedence_is_deterministic() -> None:
    """Simultaneous phase-one failures follow precedence: is-valid > dataset_info > splits."""
    gate = asyncio.Event()

    async def all_fail_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/is-valid"):
            await gate.wait()
            return httpx.Response(404, json={"error": "not found"})
        if request.url.path.endswith("/splits"):
            gate.set()
            return httpx.Response(422, json={"error": "bad config"})
        raise AssertionError(f"unexpected request {request.url}")

    client = httpx.AsyncClient(transport=httpx.MockTransport(all_fail_handler))
    hub = _FakeHub(datasets={"openai/gsm8k": RuntimeError("hub down")})
    provider = HuggingFaceDatasetProvider(client=client, hub=hub, sleep=_no_op_sleep, max_retries=0)

    # _check_is_valid (DatasetNotFound) takes precedence over dataset_info and splits.
    with pytest.raises(DatasetNotFound):
        await provider.resolve(_gsm8k_ref())
    assert _pending_background_tasks() == []
    await client.aclose()

    # When /is-valid succeeds, _fetch_dataset_info takes precedence over /splits.
    info_gate = asyncio.Event()

    async def info_and_splits_fail(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/is-valid"):
            return httpx.Response(200, json=GSM8K_IS_VALID)
        if request.url.path.endswith("/splits"):
            await info_gate.wait()
            return httpx.Response(422, json={"error": "bad config"})
        raise AssertionError(f"unexpected request {request.url}")

    class _SignalingFailingHub(_FakeHub):
        def dataset_info(
            self, repo_id: str, *, revision: str | None = None, **kwargs: Any
        ) -> _FakeDatasetInfo:
            info_gate.set()
            return super().dataset_info(repo_id, revision=revision, **kwargs)

    client2 = httpx.AsyncClient(transport=httpx.MockTransport(info_and_splits_fail))
    hub2 = _SignalingFailingHub(datasets={"openai/gsm8k": DatasetNotFound(message="missing")})
    provider2 = HuggingFaceDatasetProvider(
        client=client2, hub=hub2, sleep=_no_op_sleep, max_retries=0
    )

    with pytest.raises(DatasetNotFound):
        await provider2.resolve(_gsm8k_ref())
    assert _pending_background_tasks() == []
    await client2.aclose()


@pytest.mark.asyncio
async def test_resolve_phase_one_cancels_slow_siblings_on_failure() -> None:
    """When /is-valid fails immediately, a slow /splits sibling is cancelled cleanly."""
    splits_started = asyncio.Event()
    splits_cancelled = False

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal splits_cancelled
        if request.url.path.endswith("/is-valid"):
            await splits_started.wait()
            return httpx.Response(403, json={"error": "forbidden"})
        if request.url.path.endswith("/splits"):
            splits_started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                splits_cancelled = True
                raise
        raise AssertionError(f"unexpected request {request.url}")

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    hub = _FakeHub(datasets={"openai/gsm8k": _dataset_info_from_fixture(GSM8K_DATASET_INFO)})
    provider = HuggingFaceDatasetProvider(client=client, hub=hub, sleep=_no_op_sleep, max_retries=0)

    with pytest.raises(DatasetAccessDenied):
        await provider.resolve(_gsm8k_ref())

    assert splits_cancelled is True
    assert _pending_background_tasks() == []
    await client.aclose()


@pytest.mark.asyncio
async def test_resolve_phase_two_out_of_order_is_deterministic() -> None:
    """Phase-two helpers return isolated metadata/digests regardless of arrival order."""
    delays = {"parquet": 0.0, "statistics": 0.02, "size": 0.04}
    payloads: dict[str, dict[str, Any]] = {
        "is-valid": GSM8K_IS_VALID,
        "splits": GSM8K_SPLITS,
        "size": GSM8K_SIZE,
        "statistics": GSM8K_STATISTICS,
        "parquet": GSM8K_PARQUET,
    }

    async def handler(request: httpx.Request) -> httpx.Response:
        endpoint = request.url.path.rsplit("/", 1)[-1]
        if endpoint in delays:
            await asyncio.sleep(delays[endpoint])
        return httpx.Response(200, json=payloads[endpoint])

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    hub = _FakeHub(datasets={"openai/gsm8k": _dataset_info_from_fixture(GSM8K_DATASET_INFO)})
    provider = HuggingFaceDatasetProvider(client=client, hub=hub)

    resolved = await provider.resolve(_gsm8k_ref())

    assert resolved.row_count == 1319
    assert list(resolved.provider_response_digests.keys()) == ["size", "statistics", "parquet"]
    assert resolved.schema_metadata["size_available"] is True
    assert resolved.schema_metadata["statistics_available"] is True
    assert resolved.schema_metadata["parquet_available"] is True
    assert len(resolved.selected_files) > 0
    await client.aclose()


@pytest.mark.asyncio
async def test_resolve_external_cancellation_cleans_up_child_tasks() -> None:
    """Cancelling resolve() during phase 1 or phase 2 leaves no leaked tasks."""
    phase1_entered = asyncio.Event()
    phase1_cancelled = False

    async def phase1_hang(request: httpx.Request) -> httpx.Response:
        nonlocal phase1_cancelled
        if request.url.path.endswith("/splits"):
            phase1_entered.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                phase1_cancelled = True
                raise
        return httpx.Response(200, json=GSM8K_IS_VALID)

    client1 = httpx.AsyncClient(transport=httpx.MockTransport(phase1_hang))
    hub = _FakeHub(datasets={"openai/gsm8k": _dataset_info_from_fixture(GSM8K_DATASET_INFO)})
    provider1 = HuggingFaceDatasetProvider(client=client1, hub=hub)

    task1 = asyncio.create_task(provider1.resolve(_gsm8k_ref()))
    await phase1_entered.wait()
    task1.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task1
    assert phase1_cancelled is True
    assert _pending_background_tasks() == []
    await client1.aclose()

    phase2_entered = asyncio.Event()
    phase2_cancelled = False

    async def phase2_hang(request: httpx.Request) -> httpx.Response:
        nonlocal phase2_cancelled
        endpoint = request.url.path.rsplit("/", 1)[-1]
        if endpoint == "is-valid":
            return httpx.Response(200, json=GSM8K_IS_VALID)
        if endpoint == "splits":
            return httpx.Response(200, json=GSM8K_SPLITS)
        if endpoint == "size":
            phase2_entered.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                phase2_cancelled = True
                raise
        payload = GSM8K_STATISTICS if endpoint == "statistics" else GSM8K_PARQUET
        return httpx.Response(200, json=payload)

    client2 = httpx.AsyncClient(transport=httpx.MockTransport(phase2_hang))
    provider2 = HuggingFaceDatasetProvider(client=client2, hub=hub)

    task2 = asyncio.create_task(provider2.resolve(_gsm8k_ref()))
    await phase2_entered.wait()
    task2.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task2
    assert phase2_cancelled is True
    assert _pending_background_tasks() == []
    await client2.aclose()


def _make_rows_response(offset: int, length: int, total_rows: int | None) -> httpx.Response:
    actual_len = length if total_rows is None else max(0, min(length, total_rows - offset))
    payload: dict[str, Any] = {
        "rows": [{"row_idx": offset + i, "row": {"idx": offset + i}} for i in range(actual_len)],
    }
    if total_rows is not None:
        payload["num_rows_total"] = total_rows
    return httpx.Response(200, json=payload)


@pytest.mark.asyncio
async def test_iter_records_prefetches_concurrently_and_preserves_order() -> None:
    """Pages overlap up to max_concurrency and yield in exact order despite reverse delays."""
    in_flight = 0
    peak_in_flight = 0
    requested_pages: list[tuple[int, int]] = []
    total_rows = 500

    async def rows_handler(request: httpx.Request) -> httpx.Response:
        nonlocal in_flight, peak_in_flight
        if not request.url.path.endswith("/rows"):
            return _handler_with_override()(request)
        offset = int(request.url.params["offset"])
        length = int(request.url.params["length"])
        requested_pages.append((offset, length))
        in_flight += 1
        peak_in_flight = max(peak_in_flight, in_flight)
        try:
            # Earlier pages sleep longer so later pages complete out of order.
            page_index = offset // 100
            await asyncio.sleep(max(0.005, 0.04 - page_index * 0.008))
            return _make_rows_response(offset, length, total_rows)
        finally:
            in_flight -= 1

    client = httpx.AsyncClient(transport=httpx.MockTransport(rows_handler))
    hub = _FakeHub(datasets={"openai/gsm8k": _dataset_info_from_fixture(GSM8K_DATASET_INFO)})
    provider = HuggingFaceDatasetProvider(client=client, hub=hub, max_concurrency=3)
    resolved = await provider.resolve(_gsm8k_ref())
    resolved = resolved.model_copy(update={"row_count": total_rows})

    records = [record async for record in provider.iter_records(resolved, offset=0, limit=None)]

    assert peak_in_flight == 3
    assert [record.row_id for record in records] == [str(i) for i in range(total_rows)]
    assert requested_pages == [(0, 100), (100, 100), (200, 100), (300, 100), (400, 100)]
    assert _pending_background_tasks() == []
    await client.aclose()


@pytest.mark.asyncio
async def test_iter_records_avoids_speculative_fetches_past_limit_or_row_count() -> None:
    """Known page plan never schedules pages beyond limit or dataset.row_count."""
    requested_pages: list[tuple[int, int]] = []

    def rows_handler(request: httpx.Request) -> httpx.Response:
        offset = int(request.url.params["offset"])
        length = int(request.url.params["length"])
        requested_pages.append((offset, length))
        return _make_rows_response(offset, length, 500)

    handler = _handler_with_override({"rows": rows_handler})
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    hub = _FakeHub(datasets={"openai/gsm8k": _dataset_info_from_fixture(GSM8K_DATASET_INFO)})
    provider = HuggingFaceDatasetProvider(client=client, hub=hub, max_concurrency=4)
    resolved = (await provider.resolve(_gsm8k_ref())).model_copy(update={"row_count": 500})

    # 1. Limit of 250 plans exactly 3 pages and does not fetch offset=300.
    records = [r async for r in provider.iter_records(resolved, offset=0, limit=250)]
    assert len(records) == 250
    assert requested_pages == [(0, 100), (100, 100), (200, 50)]

    # 2. Offset near row_count plans only the remaining slice.
    requested_pages.clear()
    tail = [r async for r in provider.iter_records(resolved, offset=450, limit=None)]
    assert len(tail) == 50
    assert requested_pages == [(450, 50)]

    # 3. Zero limit or offset >= row_count makes zero requests.
    requested_pages.clear()
    assert [r async for r in provider.iter_records(resolved, offset=0, limit=0)] == []
    assert [r async for r in provider.iter_records(resolved, offset=500, limit=None)] == []
    assert requested_pages == []

    # 4. Unknown row_count with explicit limit plans exactly limit rows.
    requested_pages.clear()
    unknown_size = resolved.model_copy(update={"row_count": None})
    limited = [r async for r in provider.iter_records(unknown_size, offset=10, limit=150)]
    assert len(limited) == 150
    assert requested_pages == [(10, 100), (110, 50)]
    await client.aclose()


@pytest.mark.asyncio
async def test_iter_records_awaits_first_page_when_limit_and_row_count_are_none() -> None:
    """When both limit and row_count are None, page 0 runs alone before concurrent follow-ups."""
    in_flight = 0
    peak_during_first = 0
    peak_after_first = 0
    first_page_done = False
    requested_pages: list[tuple[int, int]] = []

    async def rows_handler(request: httpx.Request) -> httpx.Response:
        nonlocal in_flight, peak_during_first, peak_after_first, first_page_done
        if not request.url.path.endswith("/rows"):
            return _handler_with_override({"size": httpx.Response(500, json={"error": "no size"})})(
                request
            )
        offset = int(request.url.params["offset"])
        length = int(request.url.params["length"])
        requested_pages.append((offset, length))
        in_flight += 1
        if not first_page_done:
            peak_during_first = max(peak_during_first, in_flight)
        else:
            peak_after_first = max(peak_after_first, in_flight)
        try:
            await asyncio.sleep(0.02)
            return _make_rows_response(offset, length, 350)
        finally:
            in_flight -= 1
            if offset == 0:
                first_page_done = True

    client = httpx.AsyncClient(transport=httpx.MockTransport(rows_handler))
    hub = _FakeHub(datasets={"openai/gsm8k": _dataset_info_from_fixture(GSM8K_DATASET_INFO)})
    provider = HuggingFaceDatasetProvider(
        client=client, hub=hub, sleep=_no_op_sleep, max_retries=0, max_concurrency=3
    )
    resolved = await provider.resolve(_gsm8k_ref())
    assert resolved.row_count is None

    records = [r async for r in provider.iter_records(resolved, offset=0, limit=None)]

    assert peak_during_first == 1
    assert peak_after_first == 3
    assert requested_pages == [(0, 100), (100, 100), (200, 100), (300, 50)]
    assert [r.row_id for r in records] == [str(i) for i in range(350)]
    assert _pending_background_tasks() == []
    await client.aclose()


@pytest.mark.asyncio
async def test_iter_records_early_close_cancels_pending_prefetch_tasks() -> None:
    """Closing the iterator early cancels and awaits all in-flight prefetch tasks."""
    cancelled_offsets: list[int] = []
    prefetch_started = asyncio.Event()
    started_prefetch_count = 0

    async def rows_handler(request: httpx.Request) -> httpx.Response:
        nonlocal started_prefetch_count
        if not request.url.path.endswith("/rows"):
            return _handler_with_override()(request)
        offset = int(request.url.params["offset"])
        length = int(request.url.params["length"])
        if offset == 0:
            await prefetch_started.wait()
            return _make_rows_response(offset, length, 500)
        started_prefetch_count += 1
        if started_prefetch_count == 3:
            prefetch_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled_offsets.append(offset)
            raise
        raise AssertionError("unreachable")

    client = httpx.AsyncClient(transport=httpx.MockTransport(rows_handler))
    hub = _FakeHub(datasets={"openai/gsm8k": _dataset_info_from_fixture(GSM8K_DATASET_INFO)})
    provider = HuggingFaceDatasetProvider(client=client, hub=hub, max_concurrency=4)
    resolved = (await provider.resolve(_gsm8k_ref())).model_copy(update={"row_count": 500})

    async with contextlib.aclosing(provider.iter_records(resolved, offset=0, limit=None)) as stream:
        first = await anext(stream)
        assert first.row_id == "0"

    assert sorted(cancelled_offsets) == [100, 200, 300]
    assert _pending_background_tasks() == []
    await client.aclose()


@pytest.mark.asyncio
async def test_iter_records_short_page_and_error_cancel_pending_prefetch_tasks() -> None:
    """A short page (without total_rows) or page error cancels remaining prefetch tasks."""
    # Case 1: short page with total_rows=None cancels prefetched pages.
    short_cancelled: list[int] = []
    short_started = asyncio.Event()
    short_prefetch_count = 0

    async def short_page_handler(request: httpx.Request) -> httpx.Response:
        nonlocal short_prefetch_count
        if not request.url.path.endswith("/rows"):
            return _handler_with_override()(request)
        offset = int(request.url.params["offset"])
        if offset == 0:
            await short_started.wait()
            return _make_rows_response(0, 30, None)
        short_prefetch_count += 1
        if short_prefetch_count == 2:
            short_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            short_cancelled.append(offset)
            raise
        raise AssertionError("unreachable")

    client1 = httpx.AsyncClient(transport=httpx.MockTransport(short_page_handler))
    hub = _FakeHub(datasets={"openai/gsm8k": _dataset_info_from_fixture(GSM8K_DATASET_INFO)})
    provider1 = HuggingFaceDatasetProvider(client=client1, hub=hub, max_concurrency=3)
    resolved1 = (await provider1.resolve(_gsm8k_ref())).model_copy(update={"row_count": 500})

    records = [r async for r in provider1.iter_records(resolved1, offset=0, limit=None)]
    assert len(records) == 30
    assert sorted(short_cancelled) == [100, 200]
    assert _pending_background_tasks() == []
    await client1.aclose()

    # Case 2: error on head page cancels prefetched pages and propagates typed error.
    error_cancelled: list[int] = []
    error_started = asyncio.Event()
    error_prefetch_count = 0

    async def error_page_handler(request: httpx.Request) -> httpx.Response:
        nonlocal error_prefetch_count
        if not request.url.path.endswith("/rows"):
            return _handler_with_override()(request)
        offset = int(request.url.params["offset"])
        if offset == 0:
            await error_started.wait()
            return httpx.Response(503, json={"error": "overloaded"})
        error_prefetch_count += 1
        if error_prefetch_count == 2:
            error_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            error_cancelled.append(offset)
            raise
        raise AssertionError("unreachable")

    client2 = httpx.AsyncClient(transport=httpx.MockTransport(error_page_handler))
    provider2 = HuggingFaceDatasetProvider(
        client=client2, hub=hub, sleep=_no_op_sleep, max_retries=0, max_concurrency=3
    )
    resolved2 = (await provider2.resolve(_gsm8k_ref())).model_copy(update={"row_count": 500})

    with pytest.raises(DatasetProviderUnavailable):
        _ = [r async for r in provider2.iter_records(resolved2, offset=0, limit=None)]
    assert sorted(error_cancelled) == [100, 200]
    assert _pending_background_tasks() == []
    await client2.aclose()
