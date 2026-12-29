"""Tests for LocalDatasetProvider: the dataset provider that reads datasets
from the local filesystem (as opposed to a remote source like HuggingFace).
Checks both that it behaves correctly on its own (raises the right errors on
bad input, pages and iterates records correctly) and that the same dataset
stored in different file formats -- JSONL, CSV, YAML -- decodes to identical
data (plan Task 5)."""

import json
import os
import threading
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from agentic_evalkit.datasets import local as local_mod
from agentic_evalkit.datasets.local import LocalDatasetProvider
from agentic_evalkit.errors import DatasetIntegrityError, DatasetSchemaMismatch
from agentic_evalkit.models import DatasetRef, ResolvedDataset


@pytest.mark.asyncio
async def test_resolve_preview_and_iterate_jsonl(tmp_path: Path) -> None:
    source = tmp_path / "items.jsonl"
    source.write_text('{"id":"a","prompt":"alpha"}\n{"id":"b","prompt":"beta"}\n')
    provider = LocalDatasetProvider(allowed_roots=(tmp_path,))
    resolved = await provider.resolve(DatasetRef(provider="local", dataset_id=str(source)))
    page = await provider.preview(resolved, offset=1, limit=1)
    records = [record async for record in provider.iter_records(resolved, offset=0, limit=None)]
    assert resolved.revision.startswith("sha256:")
    assert page.total_rows == 2
    assert page.records[0].data["id"] == "b"
    assert [record.row_id for record in records] == ["0", "1"]


@pytest.mark.asyncio
async def test_rejects_path_outside_allowed_roots(tmp_path: Path) -> None:
    provider = LocalDatasetProvider(allowed_roots=(tmp_path / "allowed",))
    with pytest.raises(ValueError, match="outside allowed roots"):
        await provider.resolve(DatasetRef(provider="local", dataset_id=str(tmp_path / "x.json")))


_FIXTURES_DIR = Path(__file__).resolve().parents[2] / "fixtures" / "datasets"


@pytest.mark.asyncio
@pytest.mark.parametrize("filename", ["items.jsonl", "items.csv", "items.yaml"])
async def test_fixture_formats_decode_two_rows(filename: str) -> None:
    provider = LocalDatasetProvider(allowed_roots=(_FIXTURES_DIR,))
    resolved = await provider.resolve(
        DatasetRef(provider="local", dataset_id=str(_FIXTURES_DIR / filename))
    )
    page = await provider.preview(resolved, offset=0, limit=10)
    assert page.total_rows == 2
    assert [record.data for record in page.records] == [
        {"id": "a", "prompt": "alpha"},
        {"id": "b", "prompt": "beta"},
    ]


@pytest.mark.asyncio
async def test_fixture_formats_have_identical_data_but_different_revisions() -> None:
    provider = LocalDatasetProvider(allowed_roots=(_FIXTURES_DIR,))
    resolved_by_format = {
        filename: await provider.resolve(
            DatasetRef(provider="local", dataset_id=str(_FIXTURES_DIR / filename))
        )
        for filename in ("items.jsonl", "items.csv", "items.yaml")
    }

    pages = {
        filename: await provider.preview(resolved, limit=10)
        for filename, resolved in resolved_by_format.items()
    }

    canonical_data = {
        filename: tuple(record.data for record in page.records) for filename, page in pages.items()
    }
    data_values = list(canonical_data.values())
    assert all(value == data_values[0] for value in data_values), canonical_data

    canonical_digests = {
        filename: tuple(record.digest for record in page.records)
        for filename, page in pages.items()
    }
    unique_digest_shapes = set(canonical_digests.values())
    assert len(unique_digest_shapes) == 1, canonical_digests

    revisions = {resolved.revision for resolved in resolved_by_format.values()}
    assert len(revisions) == 3, revisions


@pytest.mark.asyncio
async def test_json_object_with_records_key(tmp_path: Path) -> None:
    source = tmp_path / "items.json"
    source.write_text('{"records": [{"id": "a"}, {"id": "b"}]}')
    provider = LocalDatasetProvider(allowed_roots=(tmp_path,))
    resolved = await provider.resolve(DatasetRef(provider="local", dataset_id=str(source)))
    page = await provider.preview(resolved, offset=0, limit=10)
    assert [record.data["id"] for record in page.records] == ["a", "b"]


@pytest.mark.asyncio
async def test_json_list_of_objects(tmp_path: Path) -> None:
    source = tmp_path / "items.json"
    source.write_text('[{"id": "a"}, {"id": "b"}]')
    provider = LocalDatasetProvider(allowed_roots=(tmp_path,))
    resolved = await provider.resolve(DatasetRef(provider="local", dataset_id=str(source)))
    page = await provider.preview(resolved, offset=0, limit=10)
    assert [record.data["id"] for record in page.records] == ["a", "b"]


@pytest.mark.asyncio
async def test_malformed_jsonl_raises_schema_mismatch_not_empty(tmp_path: Path) -> None:
    source = tmp_path / "broken.jsonl"
    source.write_text('{"id":"a"}\nnot json at all\n')
    provider = LocalDatasetProvider(allowed_roots=(tmp_path,))
    with pytest.raises(DatasetSchemaMismatch):
        await provider.resolve(DatasetRef(provider="local", dataset_id=str(source)))


@pytest.mark.asyncio
async def test_scalar_yaml_raises_schema_mismatch_not_empty(tmp_path: Path) -> None:
    source = tmp_path / "scalar.yaml"
    source.write_text("just a string\n")
    provider = LocalDatasetProvider(allowed_roots=(tmp_path,))
    with pytest.raises(DatasetSchemaMismatch):
        await provider.resolve(DatasetRef(provider="local", dataset_id=str(source)))


@pytest.mark.asyncio
async def test_search_returns_empty_successful_page(tmp_path: Path) -> None:
    provider = LocalDatasetProvider(allowed_roots=(tmp_path,))
    page = await provider.search("anything")
    assert page.hits == ()
    assert page.total_hits == 0


@pytest.mark.asyncio
async def test_healthcheck_reports_ok_for_readable_roots(tmp_path: Path) -> None:
    provider = LocalDatasetProvider(allowed_roots=(tmp_path,))
    health = await provider.healthcheck()
    assert health.status == "ok"


@pytest.mark.asyncio
async def test_healthcheck_reports_error_for_missing_root(tmp_path: Path) -> None:
    provider = LocalDatasetProvider(allowed_roots=(tmp_path / "does-not-exist",))
    health = await provider.healthcheck()
    assert health.status == "error"


@pytest.mark.asyncio
async def test_rejects_directory_path(tmp_path: Path) -> None:
    (tmp_path / "subdir").mkdir()
    provider = LocalDatasetProvider(allowed_roots=(tmp_path,))
    with pytest.raises(ValueError, match="directory"):
        await provider.resolve(DatasetRef(provider="local", dataset_id=str(tmp_path / "subdir")))


@pytest.mark.asyncio
async def test_rejects_unsupported_suffix(tmp_path: Path) -> None:
    source = tmp_path / "items.txt"
    source.write_text("hello")
    provider = LocalDatasetProvider(allowed_roots=(tmp_path,))
    with pytest.raises(ValueError, match="unsupported suffix"):
        await provider.resolve(DatasetRef(provider="local", dataset_id=str(source)))


# ---------------------------------------------------------------------------
# Malformed-input contract.
#
# Every decoder below reads a file the caller supplied, so every one of them
# is a boundary against untrusted bytes: a dataset file can be truncated,
# mis-encoded, or shaped like something other than a table, and none of those
# may escape as a raw ValueError, UnicodeDecodeError, or yaml.YAMLError. The
# contract is that malformed input always surfaces as DatasetSchemaMismatch
# carrying enough context to name the offending file and row -- the same
# typed-error contract the cache read path holds. These tests pin that
# contract per decoder and per failure mode rather than trusting one
# representative case to stand in for the rest.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_json_row_that_is_not_an_object_names_the_offending_row(tmp_path: Path) -> None:
    """A scalar sitting among otherwise valid rows is rejected, and the error
    says which row index and which type, so the file can be fixed without
    bisecting it by hand."""
    source = tmp_path / "items.json"
    source.write_text('[{"id": "a"}, 42]', encoding="utf-8")
    provider = LocalDatasetProvider(allowed_roots=(tmp_path,))
    with pytest.raises(DatasetSchemaMismatch) as raised:
        await provider.resolve(DatasetRef(provider="local", dataset_id=str(source)))
    assert raised.value.context["row_index"] == 1
    assert raised.value.context["row_type"] == "int"


@pytest.mark.asyncio
async def test_yaml_non_string_key_is_rejected(tmp_path: Path) -> None:
    """YAML -- unlike JSON -- can express a mapping keyed by an integer, so it
    is the only decoder that can produce a dict whose keys are not strings.
    That would break canonical digesting downstream (json.dumps refuses to
    sort mixed-type keys), so it is rejected at the boundary instead."""
    source = tmp_path / "items.yaml"
    source.write_text("- 1: alpha\n", encoding="utf-8")
    provider = LocalDatasetProvider(allowed_roots=(tmp_path,))
    with pytest.raises(DatasetSchemaMismatch, match="non-string key"):
        await provider.resolve(DatasetRef(provider="local", dataset_id=str(source)))


@pytest.mark.asyncio
async def test_truncated_json_file_is_rejected(tmp_path: Path) -> None:
    """A half-written .json file must not decode to an empty dataset -- a run
    over zero samples that reports success is the failure mode this guards."""
    source = tmp_path / "items.json"
    source.write_text('[{"id": "a"}', encoding="utf-8")
    provider = LocalDatasetProvider(allowed_roots=(tmp_path,))
    with pytest.raises(DatasetSchemaMismatch, match="not valid JSON"):
        await provider.resolve(DatasetRef(provider="local", dataset_id=str(source)))


@pytest.mark.asyncio
async def test_json_object_without_a_records_list_is_rejected(tmp_path: Path) -> None:
    """The object form of a .json dataset carries its rows under "records".
    A near-miss key must fail loudly rather than silently yielding no rows."""
    source = tmp_path / "items.json"
    source.write_text('{"rows": [{"id": "a"}]}', encoding="utf-8")
    provider = LocalDatasetProvider(allowed_roots=(tmp_path,))
    with pytest.raises(DatasetSchemaMismatch, match="'records' list"):
        await provider.resolve(DatasetRef(provider="local", dataset_id=str(source)))


@pytest.mark.asyncio
async def test_json_scalar_payload_is_rejected(tmp_path: Path) -> None:
    """A bare JSON string is valid JSON but is not a table; the error records
    what the payload actually decoded to."""
    source = tmp_path / "items.json"
    source.write_text('"just a string"', encoding="utf-8")
    provider = LocalDatasetProvider(allowed_roots=(tmp_path,))
    with pytest.raises(DatasetSchemaMismatch) as raised:
        await provider.resolve(DatasetRef(provider="local", dataset_id=str(source)))
    assert raised.value.context["payload_type"] == "str"


@pytest.mark.asyncio
async def test_invalid_yaml_is_rejected(tmp_path: Path) -> None:
    """A YAML parse error is converted to the typed error rather than leaking
    yaml.YAMLError, which callers outside this package cannot be expected to
    catch."""
    source = tmp_path / "items.yaml"
    source.write_text("[unclosed\n", encoding="utf-8")
    provider = LocalDatasetProvider(allowed_roots=(tmp_path,))
    with pytest.raises(DatasetSchemaMismatch, match="not valid YAML"):
        await provider.resolve(DatasetRef(provider="local", dataset_id=str(source)))


@pytest.mark.parametrize("filename", ["items.jsonl", "items.csv", "items.yaml"])
@pytest.mark.asyncio
async def test_non_utf8_bytes_are_rejected_by_every_text_decoder(
    tmp_path: Path, filename: str
) -> None:
    """A file saved in a non-UTF-8 encoding (or a binary file with the right
    extension) reaches a bytes-to-text decode in every text decoder. Each one
    must convert UnicodeDecodeError into the typed error -- including the CSV
    decoder, whose utf-8-sig codec differs from the others."""
    source = tmp_path / filename
    source.write_bytes(b"\xff\xfe{not text}")
    provider = LocalDatasetProvider(allowed_roots=(tmp_path,))
    with pytest.raises(DatasetSchemaMismatch) as raised:
        await provider.resolve(DatasetRef(provider="local", dataset_id=str(source)))
    assert raised.value.context["path"] == str(source)


@pytest.mark.asyncio
async def test_blank_lines_in_jsonl_are_skipped_without_shifting_row_ids(tmp_path: Path) -> None:
    """Blank and whitespace-only lines are separators, not rows. They must not
    become empty records, and the surviving rows must still be numbered
    contiguously from zero -- a gap in row_id would misalign a dataset against
    any per-row expectations keyed on position."""
    source = tmp_path / "items.jsonl"
    source.write_text('{"id":"a"}\n\n   \n{"id":"b"}\n', encoding="utf-8")
    provider = LocalDatasetProvider(allowed_roots=(tmp_path,))
    resolved = await provider.resolve(DatasetRef(provider="local", dataset_id=str(source)))
    page = await provider.preview(resolved, offset=0, limit=10)
    assert resolved.row_count == 2
    assert [record.row_id for record in page.records] == ["0", "1"]
    assert [record.data["id"] for record in page.records] == ["a", "b"]


@pytest.mark.asyncio
async def test_csv_row_with_more_fields_than_the_header_is_rejected(tmp_path: Path) -> None:
    """csv.DictReader parks surplus values under a None key instead of
    failing, which would produce a row this package cannot digest. The extra
    field is treated as corruption and named by row index."""
    source = tmp_path / "items.csv"
    source.write_text("id,prompt\na,alpha\nb,beta,surplus\n", encoding="utf-8")
    provider = LocalDatasetProvider(allowed_roots=(tmp_path,))
    with pytest.raises(DatasetSchemaMismatch) as raised:
        await provider.resolve(DatasetRef(provider="local", dataset_id=str(source)))
    assert raised.value.context["row_index"] == 1


@pytest.mark.asyncio
async def test_missing_file_with_a_supported_suffix_is_rejected(tmp_path: Path) -> None:
    """A supported extension is not enough: the path check runs to the end and
    still rejects a file that is not there, so a typo in a dataset id fails at
    resolve time rather than as an OSError deeper in the read."""
    provider = LocalDatasetProvider(allowed_roots=(tmp_path,))
    with pytest.raises(ValueError, match="does not exist"):
        await provider.resolve(
            DatasetRef(provider="local", dataset_id=str(tmp_path / "absent.jsonl"))
        )


@pytest.mark.asyncio
async def test_resolved_dataset_with_no_selected_file_is_rejected(tmp_path: Path) -> None:
    """A ResolvedDataset can arrive from a cache or a manifest rather than from
    this provider's own resolve(), so the read path re-checks that it names a
    file instead of indexing an empty tuple."""
    provider = LocalDatasetProvider(allowed_roots=(tmp_path,))
    orphan = ResolvedDataset(dataset_id=str(tmp_path / "items.jsonl"), revision="sha256:0")
    with pytest.raises(DatasetSchemaMismatch, match="no selected file"):
        await provider.preview(orphan, offset=0, limit=10)


@pytest.mark.asyncio
async def test_file_changed_after_resolve_raises_integrity_error(tmp_path: Path) -> None:
    """The read path re-hashes the file and compares it with the revision
    pinned at resolve time, so a dataset edited between resolve and run fails
    loudly instead of silently evaluating different rows."""
    source = tmp_path / "items.jsonl"
    source.write_text('{"id":"a"}\n', encoding="utf-8")
    provider = LocalDatasetProvider(allowed_roots=(tmp_path,))
    resolved = await provider.resolve(DatasetRef(provider="local", dataset_id=str(source)))
    source.write_text('{"id":"tampered"}\n', encoding="utf-8")
    with pytest.raises(DatasetIntegrityError, match="changed after resolution"):
        await provider.preview(resolved, offset=0, limit=10)


@pytest.mark.asyncio
async def test_healthcheck_reports_error_when_a_root_is_not_a_directory(tmp_path: Path) -> None:
    """An allowed root that exists but cannot be listed -- here a regular file
    passed where a directory belongs -- is unhealthy, not healthy. The
    readability probe catches the OSError rather than letting it escape a
    healthcheck, whose whole job is to answer instead of raise."""
    not_a_directory = tmp_path / "roots.txt"
    not_a_directory.write_text("not a directory", encoding="utf-8")
    provider = LocalDatasetProvider(allowed_roots=(not_a_directory,))
    health = await provider.healthcheck()
    assert health.status == "error"
    assert health.error_code == "dataset_provider_unavailable"


def _write_jsonl_rows(path: Path, count: int) -> None:
    lines = [json.dumps({"id": f"row-{i}", "prompt": f"prompt-{i}"}) for i in range(count)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.mark.asyncio
async def test_resolve_then_preview_parses_once_and_hashes_only_slice(tmp_path: Path) -> None:
    source = tmp_path / "items.jsonl"
    _write_jsonl_rows(source, 50)
    provider = LocalDatasetProvider(allowed_roots=(tmp_path,))

    with (
        patch.object(local_mod, "_decode_rows", wraps=local_mod._decode_rows) as decode_spy,
        patch.object(
            local_mod, "canonical_row_digest", wraps=local_mod.canonical_row_digest
        ) as digest_spy,
    ):
        resolved = await provider.resolve(DatasetRef(provider="local", dataset_id=str(source)))
        page = await provider.preview(resolved, offset=0, limit=5)

    assert decode_spy.call_count == 1
    assert digest_spy.call_count == 5
    assert page.total_rows == 50
    assert [record.row_id for record in page.records] == ["0", "1", "2", "3", "4"]
    assert [record.data["id"] for record in page.records] == [f"row-{i}" for i in range(5)]


@pytest.mark.asyncio
async def test_resolve_then_iter_records_parses_once_and_hashes_only_limit(
    tmp_path: Path,
) -> None:
    source = tmp_path / "items.jsonl"
    _write_jsonl_rows(source, 50)
    provider = LocalDatasetProvider(allowed_roots=(tmp_path,))

    with (
        patch.object(local_mod, "_decode_rows", wraps=local_mod._decode_rows) as decode_spy,
        patch.object(
            local_mod, "canonical_row_digest", wraps=local_mod.canonical_row_digest
        ) as digest_spy,
    ):
        resolved = await provider.resolve(DatasetRef(provider="local", dataset_id=str(source)))
        records = [record async for record in provider.iter_records(resolved, offset=3, limit=5)]

    assert decode_spy.call_count == 1
    assert digest_spy.call_count == 5
    assert [record.row_id for record in records] == ["3", "4", "5", "6", "7"]


@pytest.mark.asyncio
async def test_iter_records_early_break_hashes_only_yielded_rows(tmp_path: Path) -> None:
    source = tmp_path / "items.jsonl"
    _write_jsonl_rows(source, 50)
    provider = LocalDatasetProvider(allowed_roots=(tmp_path,))

    with (
        patch.object(local_mod, "_decode_rows", wraps=local_mod._decode_rows) as decode_spy,
        patch.object(
            local_mod, "canonical_row_digest", wraps=local_mod.canonical_row_digest
        ) as digest_spy,
    ):
        resolved = await provider.resolve(DatasetRef(provider="local", dataset_id=str(source)))
        collected = []
        async for record in provider.iter_records(resolved, offset=0, limit=None):
            collected.append(record)
            if len(collected) == 4:
                break

    assert decode_spy.call_count == 1
    assert digest_spy.call_count == 4
    assert [record.row_id for record in collected] == ["0", "1", "2", "3"]


@pytest.mark.asyncio
async def test_same_length_rapid_edit_raises_integrity_error_for_preview_and_iter(
    tmp_path: Path,
) -> None:
    source = tmp_path / "items.jsonl"
    source.write_text('{"id":"aaa","prompt":"alpha"}\n', encoding="utf-8")
    provider = LocalDatasetProvider(allowed_roots=(tmp_path,))
    resolved = await provider.resolve(DatasetRef(provider="local", dataset_id=str(source)))

    # Same byte length overwrite immediately after resolve (within the same clock tick).
    stat_before = source.stat()
    source.write_text('{"id":"bbb","prompt":"alpha"}\n', encoding="utf-8")
    os.utime(source, ns=(stat_before.st_atime_ns, stat_before.st_mtime_ns))

    with pytest.raises(DatasetIntegrityError, match="changed after resolution"):
        await provider.preview(resolved, offset=0, limit=1)

    with pytest.raises(DatasetIntegrityError, match="changed after resolution"):
        async for _ in provider.iter_records(resolved, offset=0, limit=1):
            pass


@pytest.mark.asyncio
async def test_aged_file_cache_hit_skips_file_rehash_and_reparse(tmp_path: Path) -> None:
    source = tmp_path / "items.jsonl"
    _write_jsonl_rows(source, 20)
    past = time.time() - 2.0
    os.utime(source, (past, past))
    provider = LocalDatasetProvider(allowed_roots=(tmp_path,))

    with (
        patch.object(local_mod, "sha256_digest", wraps=local_mod.sha256_digest) as sha_spy,
        patch.object(local_mod, "_decode_rows", wraps=local_mod._decode_rows) as decode_spy,
    ):
        resolved = await provider.resolve(DatasetRef(provider="local", dataset_id=str(source)))
        page = await provider.preview(resolved, offset=0, limit=3)
        records = [rec async for rec in provider.iter_records(resolved, offset=0, limit=3)]

    assert sha_spy.call_count == 1
    assert decode_spy.call_count == 1
    assert len(page.records) == 3
    assert len(records) == 3


@pytest.mark.asyncio
async def test_future_mtime_retriggers_digest_verification_without_reparsing(
    tmp_path: Path,
) -> None:
    source = tmp_path / "items.jsonl"
    _write_jsonl_rows(source, 5)
    future = time.time() + 60.0
    os.utime(source, (future, future))
    provider = LocalDatasetProvider(allowed_roots=(tmp_path,))

    with (
        patch.object(local_mod, "sha256_digest", wraps=local_mod.sha256_digest) as sha_spy,
        patch.object(local_mod, "_decode_rows", wraps=local_mod._decode_rows) as decode_spy,
    ):
        resolved = await provider.resolve(DatasetRef(provider="local", dataset_id=str(source)))
        page = await provider.preview(resolved, offset=0, limit=2)

    assert sha_spy.call_count == 2
    assert decode_spy.call_count == 1
    assert len(page.records) == 2


@pytest.mark.asyncio
async def test_external_resolved_dataset_without_prior_resolve_on_provider(
    tmp_path: Path,
) -> None:
    source = tmp_path / "items.jsonl"
    _write_jsonl_rows(source, 6)
    past = time.time() - 2.0
    os.utime(source, (past, past))

    provider_a = LocalDatasetProvider(allowed_roots=(tmp_path,))
    resolved = await provider_a.resolve(DatasetRef(provider="local", dataset_id=str(source)))

    # A fresh provider instance has an empty cache and must still load and verify.
    provider_b = LocalDatasetProvider(allowed_roots=(tmp_path,))
    with patch.object(local_mod, "_decode_rows", wraps=local_mod._decode_rows) as decode_spy:
        page = await provider_b.preview(resolved, offset=1, limit=2)
        records = [rec async for rec in provider_b.iter_records(resolved, offset=1, limit=2)]

    assert decode_spy.call_count == 1
    assert [r.row_id for r in page.records] == ["1", "2"]
    assert [r.row_id for r in records] == ["1", "2"]


@pytest.mark.asyncio
async def test_lru_cache_evicts_least_recently_used_entry(tmp_path: Path) -> None:
    past = time.time() - 2.0
    files = {}
    for name in ("a", "b", "c"):
        path = tmp_path / f"{name}.jsonl"
        _write_jsonl_rows(path, 3)
        os.utime(path, (past, past))
        files[name] = path

    provider = LocalDatasetProvider(allowed_roots=(tmp_path,), max_cache_entries=2)
    resolved_a = await provider.resolve(DatasetRef(provider="local", dataset_id=str(files["a"])))
    resolved_b = await provider.resolve(DatasetRef(provider="local", dataset_id=str(files["b"])))

    # Access A so B becomes the least-recently-used entry.
    await provider.preview(resolved_a, offset=0, limit=1)
    # Resolving C evicts B while retaining A and C.
    resolved_c = await provider.resolve(DatasetRef(provider="local", dataset_id=str(files["c"])))

    with patch.object(local_mod, "_decode_rows", wraps=local_mod._decode_rows) as decode_spy:
        await provider.preview(resolved_a, offset=0, limit=1)
        await provider.preview(resolved_c, offset=0, limit=1)
        assert decode_spy.call_count == 0
        await provider.preview(resolved_b, offset=0, limit=1)
        assert decode_spy.call_count == 1


@pytest.mark.asyncio
async def test_cache_disabled_and_invalid_max_cache_entries(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="non-negative"):
        LocalDatasetProvider(allowed_roots=(tmp_path,), max_cache_entries=-1)

    source = tmp_path / "items.jsonl"
    _write_jsonl_rows(source, 4)
    past = time.time() - 2.0
    os.utime(source, (past, past))

    provider = LocalDatasetProvider(allowed_roots=(tmp_path,), max_cache_entries=0)
    with patch.object(local_mod, "_decode_rows", wraps=local_mod._decode_rows) as decode_spy:
        resolved = await provider.resolve(DatasetRef(provider="local", dataset_id=str(source)))
        await provider.preview(resolved, offset=0, limit=2)

    assert decode_spy.call_count == 2


@pytest.mark.asyncio
async def test_provider_offloads_filesystem_and_decode_work_to_worker_threads(
    tmp_path: Path,
) -> None:
    source = tmp_path / "items.jsonl"
    _write_jsonl_rows(source, 10)
    provider = LocalDatasetProvider(allowed_roots=(tmp_path,))
    loop_thread_id = threading.get_ident()
    observed_threads: dict[str, int] = {}

    orig_resolve_sync = provider._resolve_sync
    orig_load_rows_sync = provider._load_rows_sync
    orig_check_health = provider._check_health

    def spy_resolve(ref: DatasetRef) -> ResolvedDataset:
        observed_threads["resolve"] = threading.get_ident()
        return orig_resolve_sync(ref)

    def spy_load(dataset: ResolvedDataset):
        observed_threads[f"load_{len(observed_threads)}"] = threading.get_ident()
        return orig_load_rows_sync(dataset)

    def spy_health():
        observed_threads["healthcheck"] = threading.get_ident()
        return orig_check_health()

    with (
        patch.object(provider, "_resolve_sync", side_effect=spy_resolve),
        patch.object(provider, "_load_rows_sync", side_effect=spy_load),
        patch.object(provider, "_check_health", side_effect=spy_health),
    ):
        resolved = await provider.resolve(DatasetRef(provider="local", dataset_id=str(source)))
        await provider.preview(resolved, offset=0, limit=2)
        _ = [rec async for rec in provider.iter_records(resolved, offset=0, limit=2)]
        health = await provider.healthcheck()

    assert health.status == "ok"
    assert set(observed_threads) == {"resolve", "load_1", "load_2", "healthcheck"}
    assert all(tid != loop_thread_id for tid in observed_threads.values())
