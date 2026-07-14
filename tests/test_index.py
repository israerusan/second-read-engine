"""The index: upsert, delete, rename, query, compaction, and the empty-index case."""

from __future__ import annotations

import os

import numpy as np
import pytest

from sidecar import index as index_module
from sidecar.index import COMPACT_DEAD_RATIO, ChunkIndex
from sidecar.jsonrpc import BAD_REQUEST, UNSUPPORTED, Cancelled, RpcError

from .conftest import FakeEmbedder


def make_index(tmp_path, embedder: FakeEmbedder) -> ChunkIndex:
    return ChunkIndex(tmp_path / "idx", embedder.dim, embedder.engine, embedder.model)


def chunks(*texts: str, start: int = 0) -> list[dict]:
    from sidecar.chunk import chunk_key

    return [
        {"key": chunk_key(t), "ord": start + i, "text": t, "heading": "H"}
        for i, t in enumerate(texts)
    ]


def test_query_on_an_empty_index_returns_empty_hit_lists(tmp_path, embedder):
    index = make_index(tmp_path, embedder)
    vectors = embedder.encode(["anything at all", "and another"])

    results = index.query("notes", vectors, k=5, min_score=0.0)

    # Two texts in, two (empty) hit-lists out — NOT an error, and not one list.
    # A brand-new vault queries before it has finished indexing, every single time.
    assert results == [[], []]
    assert index.total_chunks() == 0
    assert index.dead_rows() == 0


def test_upsert_embeds_once_and_skips_unchanged_chunks(tmp_path, embedder):
    index = make_index(tmp_path, embedder)
    body = chunks("alpha text", "beta text", "gamma text")

    first = index.upsert("notes", "a.md", 1000, body, embedder.encode)
    assert first == {"embedded": 3, "skipped": 0, "removed": 0}
    assert index.total_chunks() == 3

    # Re-upserting identical content must not call the model at all.
    embedder.calls.clear()
    second = index.upsert("notes", "a.md", 2000, body, embedder.encode)
    assert second == {"embedded": 0, "skipped": 3, "removed": 0}
    assert embedder.calls == []


def test_upsert_only_embeds_the_chunk_that_changed(tmp_path, embedder):
    index = make_index(tmp_path, embedder)
    index.upsert("notes", "a.md", 1000, chunks("alpha", "beta", "gamma"), embedder.encode)

    embedder.calls.clear()
    result = index.upsert("notes", "a.md", 2000, chunks("alpha", "BETA EDITED", "gamma"), embedder.encode)

    assert result == {"embedded": 1, "skipped": 2, "removed": 0}
    assert embedder.calls == [["BETA EDITED"]], "only the edited chunk should reach the model"


def test_upsert_reuses_the_vector_of_an_identical_chunk_in_another_note(tmp_path, embedder):
    """Content-hashed ids mean duplicated prose is embedded once, not once per note."""
    index = make_index(tmp_path, embedder)
    index.upsert("notes", "a.md", 1000, chunks("a shared boilerplate paragraph"), embedder.encode)

    embedder.calls.clear()
    result = index.upsert("notes", "b.md", 1000, chunks("a shared boilerplate paragraph"), embedder.encode)

    assert result == {"embedded": 0, "skipped": 1, "removed": 0}
    assert embedder.calls == []
    assert index.total_chunks() == 2  # two rows, one embedding


def test_upsert_drops_stale_chunks_when_a_note_shrinks(tmp_path, embedder):
    index = make_index(tmp_path, embedder)
    index.upsert("notes", "a.md", 1000, chunks("one", "two", "three", "four"), embedder.encode)

    result = index.upsert("notes", "a.md", 2000, chunks("one", "two"), embedder.encode)

    assert result["removed"] == 2
    assert index.total_chunks() == 2

    # The dropped chunks must be unreachable, not merely unlinked. (2 dead of 4 rows is
    # over the 30% ratio, so this upsert also compacted — hence dead_rows() == 0 rather
    # than 2. The freelist behaviour below the threshold has its own test.)
    hits = index.query("notes", embedder.encode(["three"]), k=10, min_score=0.99)[0]
    assert hits == []
    assert index.dead_rows() == 0


def test_query_ranks_by_cosine_and_honours_k_and_min_score(tmp_path, embedder):
    index = make_index(tmp_path, embedder)
    index.upsert("notes", "a.md", 1, chunks("needle"), embedder.encode)
    index.upsert("notes", "b.md", 1, chunks("haystack one"), embedder.encode)
    index.upsert("notes", "c.md", 1, chunks("haystack two"), embedder.encode)

    hits = index.query("notes", embedder.encode(["needle"]), k=3, min_score=0.0)[0]

    assert hits[0]["note"] == "a.md"
    assert hits[0]["score"] == pytest.approx(1.0, abs=1e-4)
    assert [h["score"] for h in hits] == sorted((h["score"] for h in hits), reverse=True)
    assert len(index.query("notes", embedder.encode(["needle"]), k=1, min_score=0.0)[0]) == 1

    # minScore above the best possible score filters everything out.
    assert index.query("notes", embedder.encode(["needle"]), k=3, min_score=1.01)[0] == []


def test_query_respects_namespace_exclude_and_newer_than(tmp_path, embedder):
    index = make_index(tmp_path, embedder)
    index.upsert("notes", "old.md", 1_000, chunks("target"), embedder.encode)
    index.upsert("notes", "new.md", 9_000, chunks("target"), embedder.encode)
    index.upsert("questions", "q.md", 5_000, chunks("target"), embedder.encode)

    probe = embedder.encode(["target"])

    everything = index.query("notes", probe, k=10, min_score=0.0)[0]
    assert {h["note"] for h in everything} == {"old.md", "new.md"}, "the questions ns must not leak"

    excluded = index.query("notes", probe, k=10, min_score=0.0, exclude=["old.md"])[0]
    assert {h["note"] for h in excluded} == {"new.md"}

    recent = index.query("notes", probe, k=10, min_score=0.0, newer_than=5_000)[0]
    assert {h["note"] for h in recent} == {"new.md"}


def test_query_returns_one_hit_list_per_text_in_order(tmp_path, embedder):
    index = make_index(tmp_path, embedder)
    index.upsert("notes", "a.md", 1, chunks("first topic"), embedder.encode)
    index.upsert("notes", "b.md", 1, chunks("second topic"), embedder.encode)

    results = index.query("notes", embedder.encode(["first topic", "second topic"]), k=1, min_score=0.0)

    assert len(results) == 2
    assert results[0][0]["note"] == "a.md"
    assert results[1][0]["note"] == "b.md"


def test_delete_frees_rows_and_removes_hits(tmp_path, embedder):
    index = make_index(tmp_path, embedder)
    index.upsert("notes", "a.md", 1, chunks("one", "two"), embedder.encode)
    index.upsert("notes", "b.md", 1, chunks("three"), embedder.encode)

    assert index.delete("notes", ["a.md"]) == 2
    assert index.total_chunks() == 1
    assert index.query("notes", embedder.encode(["one"]), k=5, min_score=0.0)[0] == [] or all(
        h["note"] != "a.md" for h in index.query("notes", embedder.encode(["one"]), k=5, min_score=0.0)[0]
    )
    assert index.delete("notes", ["never-existed.md"]) == 0


def test_rename_moves_metadata_without_re_embedding(tmp_path, embedder):
    index = make_index(tmp_path, embedder)
    index.upsert("notes", "a.md", 1, chunks("one", "two"), embedder.encode)

    embedder.calls.clear()
    assert index.rename("notes", "a.md", "moved/b.md") == 2
    assert embedder.calls == [], "a rename must not touch the model — chunk keys are content hashes"

    hits = index.query("notes", embedder.encode(["one"]), k=5, min_score=0.0)[0]
    assert {h["note"] for h in hits} == {"moved/b.md"}
    assert index.total_chunks() == 2


def test_rename_onto_an_existing_note_replaces_it(tmp_path, embedder):
    index = make_index(tmp_path, embedder)
    index.upsert("notes", "a.md", 1, chunks("source one", "source two"), embedder.encode)
    index.upsert("notes", "b.md", 1, chunks("doomed"), embedder.encode)

    assert index.rename("notes", "a.md", "b.md") == 2
    # The clobbered note's chunk is gone; the source's two are now under b.md.
    assert index.total_chunks() == 2
    hits = index.query("notes", embedder.encode(["doomed"]), k=5, min_score=0.99)[0]
    assert hits == []


def test_compaction_reclaims_dead_rows_and_preserves_results(tmp_path, embedder):
    index = make_index(tmp_path, embedder)
    keep = ["survivor one", "survivor two"]
    index.upsert("notes", "keep.md", 1, chunks(*keep), embedder.encode)
    for i in range(8):
        index.upsert("notes", f"doomed{i}.md", 1, chunks(f"doomed text {i}"), embedder.encode)

    before = index.query("notes", embedder.encode(["survivor one"]), k=1, min_score=0.0)[0]
    assert before[0]["note"] == "keep.md"

    # 8 dead of 10 rows is well past the 30% threshold, so delete() compacts inline.
    index.delete("notes", [f"doomed{i}.md" for i in range(8)])

    assert index.dead_rows() == 0, "compaction should have cleared the freelist"
    assert index.total_chunks() == 2
    assert index.vec_path.stat().st_size == 2 * index.dim * 4, "the vector file should have shrunk"

    after = index.query("notes", embedder.encode(["survivor one"]), k=1, min_score=0.0)[0]
    assert after[0]["note"] == "keep.md"
    assert after[0]["key"] == before[0]["key"]
    assert after[0]["score"] == pytest.approx(before[0]["score"], abs=1e-5)


def test_compaction_threshold_is_not_tripped_early(tmp_path, embedder):
    index = make_index(tmp_path, embedder)
    index.upsert("notes", "a.md", 1, chunks(*[f"chunk {i}" for i in range(10)]), embedder.encode)
    index.upsert("notes", "a.md", 2, chunks(*[f"chunk {i}" for i in range(8)]), embedder.encode)

    # 2 dead of 10 == 0.20, under the 0.30 ratio: the rows stay on the freelist for reuse.
    assert 2 / 10 <= COMPACT_DEAD_RATIO
    assert index.dead_rows() == 2


def test_freed_rows_are_reused_before_the_file_grows(tmp_path, embedder):
    index = make_index(tmp_path, embedder)
    index.upsert("notes", "a.md", 1, chunks("one", "two", "three", "four"), embedder.encode)
    index.upsert("notes", "a.md", 2, chunks("one", "two", "three"), embedder.encode)
    assert index.dead_rows() == 1

    index.upsert("notes", "b.md", 1, chunks("fresh content"), embedder.encode)

    assert index.dead_rows() == 0, "the freed row should have been recycled, not appended past"
    assert index.total_chunks() == 4


def test_reopening_an_index_with_a_different_model_is_unsupported(tmp_path, embedder):
    index = make_index(tmp_path, embedder)
    index.upsert("notes", "a.md", 1, chunks("content"), embedder.encode)
    index.close()

    # A potion vector and a MiniLM vector are not comparable. Reading a 256-dim index as
    # 384-dim would not error — it would silently return garbage neighbours forever.
    with pytest.raises(RpcError) as caught:
        ChunkIndex(tmp_path / "idx", 384, "onnx", "all-MiniLM-L6-v2")
    assert caught.value.code == UNSUPPORTED
    assert "Rebuild the index" in caught.value.message


def test_index_survives_a_reopen(tmp_path, embedder):
    index = make_index(tmp_path, embedder)
    index.upsert("notes", "a.md", 1, chunks("persistent content"), embedder.encode)
    assert index.created is True
    index.close()

    reopened = make_index(tmp_path, embedder)
    assert reopened.created is False
    assert reopened.total_chunks() == 1
    hits = reopened.query("notes", embedder.encode(["persistent content"]), k=1, min_score=0.0)[0]
    assert hits[0]["note"] == "a.md"
    assert hits[0]["score"] == pytest.approx(1.0, abs=1e-4)


def test_stats_counts_both_namespaces(tmp_path, embedder):
    index = make_index(tmp_path, embedder)
    index.upsert("notes", "a.md", 1, chunks("one", "two"), embedder.encode)
    index.upsert("notes", "b.md", 1, chunks("three"), embedder.encode)
    index.upsert("questions", "q.md", 1, chunks("why"), embedder.encode)

    counts = index.counts()
    assert counts["notes"] == {"chunks": 3, "notes": 2}
    assert counts["questions"] == {"chunks": 1, "notes": 1}
    assert index.bytes_on_disk() > 0


def test_preview_is_flattened_and_capped(tmp_path, embedder):
    index = make_index(tmp_path, embedder)
    long_text = "word " * 100
    index.upsert("notes", "a.md", 1, chunks(long_text), embedder.encode)

    hit = index.query("notes", embedder.encode([long_text]), k=1, min_score=0.0)[0][0]
    assert len(hit["preview"]) <= 160
    assert "\n" not in hit["preview"]


# ------------------------------------------------- upsert is all-or-nothing


def test_a_cancelled_upsert_leaks_no_rows(tmp_path, embedder):
    """The designed hot path: every keystroke cancels the in-flight upsert.

    Rows used to be allocated BEFORE the embed loop and the chunk metadata INSERTed after
    it, with the connection in autocommit. So a cancel mid-embed left every allocated row
    committed as consumed, referenced by nothing, and on no freelist: orphaned forever.

    And the leak disabled its own remedy. ``maybe_compact()`` fires on
    ``dead_rows / _rows``; leaked rows inflate the denominator and contribute nothing to
    the numerator, so the more the index leaked the *less* likely compaction became.
    ``vectors.f32`` grew without bound and ``query()``'s matmul ran over the zeroed
    garbage on every single query, forever. Results stayed correct — which is exactly why
    nobody would notice until the index was 150 MB of zeros.

    Measured before the fix: 5 cancelled upserts of a 40-chunk note took ``_rows`` from
    2 to 202. Two hundred leaked rows, 0/202 dead, ``maybe_compact() -> False``.
    """
    index = make_index(tmp_path, embedder)
    index.upsert("notes", "seed.md", 1, chunks("seed one", "seed two"), embedder.encode)
    assert index._rows == 2

    body = chunks(*[f"paragraph number {i}" for i in range(40)])
    batches = {"n": 0}

    def cancel_part_way_through() -> None:
        batches["n"] += 1
        if batches["n"] > 1:  # let the first batch of 32 land, then supersede it
            raise Cancelled()

    for _ in range(5):
        batches["n"] = 0
        with pytest.raises(Cancelled):
            index.upsert(
                "notes", "big.md", 2, body, embedder.encode,
                should_cancel=cancel_part_way_through, batch_size=32,
            )

    assert index._rows == 2, f"5 cancelled upserts leaked {index._rows - 2} rows"
    assert index.total_chunks() == 2, "the cancelled note must not be half-written"
    assert index.dead_rows() == 0
    assert index.maybe_compact() is False

    # And the state is not merely accounted for — it is genuinely unchanged.
    assert index.query("notes", embedder.encode(["paragraph number 3"]), k=5, min_score=0.99)[0] == []
    reopened = ChunkIndex(tmp_path / "idx", embedder.dim, embedder.engine, embedder.model)
    assert reopened._rows == 2, "the leak was persisted to meta.rows and survived restarts"


def test_an_embedder_that_dies_mid_upsert_leaves_no_partial_state(tmp_path, embedder):
    """OOM, a model blowing up — same missing transaction, no cancel involved."""
    index = make_index(tmp_path, embedder)
    index.upsert("notes", "a.md", 1, chunks("one", "two"), embedder.encode)
    before = index.total_chunks()

    def die_on_the_second_batch(texts):  # noqa: ANN001, ANN202
        if "paragraph number 32" in texts:
            raise MemoryError("out of memory")
        return embedder.encode(texts)

    body = chunks(*[f"paragraph number {i}" for i in range(40)])
    with pytest.raises(MemoryError):
        index.upsert("notes", "big.md", 2, body, die_on_the_second_batch, batch_size=32)

    assert index._rows == 2
    assert index.total_chunks() == before
    assert index.counts().get("notes") == {"chunks": 2, "notes": 1}, "big.md must not exist at all"


def test_duplicate_ords_are_refused_before_anything_is_written(tmp_path, embedder):
    """Two chunks at one ord violate ``chunks_ident``, and the violation used to land
    HALF WAY THROUGH the write: one chunk committed, one row orphaned, the ``notes`` row
    never written. The server turned the IntegrityError into a transient IO_ERROR, so the
    client retried — against a note that was now permanently half-indexed."""
    index = make_index(tmp_path, embedder)
    body = [
        {"key": "a" * 16, "ord": 0, "text": "first", "heading": ""},
        {"key": "b" * 16, "ord": 0, "text": "second", "heading": ""},
    ]

    with pytest.raises(RpcError) as caught:
        index.upsert("notes", "a.md", 1, body, embedder.encode)

    assert caught.value.code == BAD_REQUEST
    assert index._rows == 0, "nothing may be allocated for a request we refuse"
    assert index.total_chunks() == 0
    assert index.dead_rows() == 0
    assert index.counts() == {}


# --------------------------------------------------- compaction is detectable


def test_a_compaction_torn_by_a_crash_is_detected_on_reopen(tmp_path, embedder, monkeypatch):
    """``compact()`` renumbers two independent stores. A crash between them used to leave
    ``vectors.f32`` on the new numbering and ``chunks.row`` on the old one — and nothing
    downstream would ever notice. No error, no checksum, no epoch: every query would just
    return confidently wrong neighbours, forever.

    Here the machine dies in the one window that can still tear: the SQL renumbering has
    committed and the vector file rename has not.
    """
    index = make_index(tmp_path, embedder)
    index.upsert("notes", "a.md", 1, chunks(*[f"chunk {i}" for i in range(10)]), embedder.encode)
    index.upsert("notes", "a.md", 2, chunks(*[f"chunk {i}" for i in range(8)]), embedder.encode)
    assert index.dead_rows() == 2, "2 of 10 is under the ratio, so nothing has compacted yet"

    real_replace = os.replace

    def the_machine_goes_away(src, dst):  # noqa: ANN001, ANN202
        if str(dst) == str(index.vec_path):
            raise OSError("the machine went away")
        return real_replace(src, dst)

    monkeypatch.setattr(index_module.os, "replace", the_machine_goes_away)
    with pytest.raises(OSError):
        index.compact()  # the SQL renumbering has committed; the vector file has not moved
    monkeypatch.undo()
    index.close()

    with pytest.raises(RpcError) as caught:
        ChunkIndex(tmp_path / "idx", embedder.dim, embedder.engine, embedder.model)

    assert caught.value.code == UNSUPPORTED
    assert "Rebuild the index" in caught.value.message


def test_a_failed_compaction_leaves_the_index_exactly_as_it_was(tmp_path, embedder, monkeypatch):
    """The vector file is written LAST now, so a rolled-back compaction is a non-event.

    In the old order ``os.replace`` landed the repacked vectors *before* the transaction
    that renumbered the rows, so a ROLLBACK could not put them back: the index was left
    torn, and silently.
    """
    index = make_index(tmp_path, embedder)
    index.upsert("notes", "a.md", 1, chunks(*[f"chunk {i}" for i in range(10)]), embedder.encode)
    index.upsert("notes", "a.md", 2, chunks(*[f"chunk {i}" for i in range(8)]), embedder.encode)
    rows_before = index._rows
    before = index.query("notes", embedder.encode(["chunk 3"]), k=1, min_score=0.0)[0]

    def disk_full(*_args, **_kwargs) -> None:
        raise RuntimeError("disk full")

    monkeypatch.setattr(index, "_set_meta", disk_full)  # fires inside compact's transaction
    with pytest.raises(RuntimeError):
        index.compact()
    monkeypatch.undo()

    assert not index.vec_path.with_suffix(".f32.tmp").exists(), "a failed compaction left a temp file"
    assert index._rows == rows_before
    assert index.dead_rows() == 2
    assert index._meta_int("vec_generation", -1) == index._read_generation()
    assert index.query("notes", embedder.encode(["chunk 3"]), k=1, min_score=0.0)[0] == before

    # And it reopens without a false "rebuild the index" — nothing was torn.
    index.close()
    reopened = ChunkIndex(tmp_path / "idx", embedder.dim, embedder.engine, embedder.model)
    assert reopened.total_chunks() == 8


def test_vectors_are_l2_normalized_on_disk(tmp_path, embedder):
    """Cosine == dot product is the assumption the entire search rests on."""
    index = make_index(tmp_path, embedder)
    index.upsert("notes", "a.md", 1, chunks("one", "two", "three"), embedder.encode)
    index.flush()

    raw = np.fromfile(index.vec_path, dtype=np.float32).reshape(-1, index.dim)
    norms = np.linalg.norm(raw[: index.total_chunks()], axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)
