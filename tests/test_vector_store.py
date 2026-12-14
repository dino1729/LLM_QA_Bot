"""
Unit tests for helper_functions/vector_store.py
Tests for SimpleVectorStore, Document, chunk_text, read_documents_from_directory
"""
import pytest
from unittest.mock import Mock
from helper_functions.vector_store import (
    SimpleVectorStore, Document, RetrievalResult, VectorStoreReadError,
    chunk_text, read_documents_from_directory
)


def _cosine(a, b):
    import numpy as np
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


class TestDocument:
    def test_creation_defaults(self):
        doc = Document(text="hello")
        assert doc.text == "hello"
        assert doc.metadata == {}
        assert doc.doc_id is not None

    def test_creation_with_metadata(self):
        doc = Document(text="test", metadata={"key": "val"}, doc_id="abc")
        assert doc.text == "test"
        assert doc.metadata == {"key": "val"}
        assert doc.doc_id == "abc"

    def test_get_content(self):
        doc = Document(text="content here")
        assert doc.get_content() == "content here"


class TestRetrievalResult:
    def test_creation(self):
        r = RetrievalResult(text="result", metadata={"k": "v"}, score=0.9, doc_id="id1")
        assert r.text == "result"
        assert r.score == 0.9
        assert r.doc_id == "id1"
        assert r.get_content() == "result"


class TestChunkText:
    def test_short_text_no_split(self):
        text = "This is short."
        chunks = chunk_text(text, chunk_size=1000)
        assert len(chunks) == 1
        assert chunks[0] == text

    def test_long_text_splits(self):
        text = "First sentence. Second sentence. Third sentence. Fourth sentence. Fifth sentence."
        chunks = chunk_text(text, chunk_size=40, overlap=10)
        assert len(chunks) > 1

    def test_empty_text(self):
        chunks = chunk_text("", chunk_size=100)
        assert chunks == []

    def test_single_sentence(self):
        text = "Just one sentence."
        chunks = chunk_text(text, chunk_size=10, overlap=5)
        assert len(chunks) >= 1

    def test_unpunctuated_text_never_exceeds_chunk_size(self):
        """Regression: caption text with no sentence punctuation became one chunk."""
        text = " ".join(f"word{i}" for i in range(20000))
        chunks = chunk_text(text, chunk_size=6000, overlap=500)
        assert len(chunks) > 1
        assert max(len(chunk) for chunk in chunks) <= 6000
        assert chunks[0].split()[0] == "word0"
        assert chunks[-1].split()[-1] == "word19999"

    def test_splits_on_newlines_and_keeps_line_layout(self):
        text = "\n".join(f"[00:{i:02d}] caption line {i} without punctuation" for i in range(40))
        chunks = chunk_text(text, chunk_size=200, overlap=50)
        assert all(len(chunk) <= 200 for chunk in chunks)
        assert all(line.startswith("[00:") for chunk in chunks for line in chunk.split("\n"))

    def test_hard_splits_single_oversize_word(self):
        chunks = chunk_text("x" * 25, chunk_size=10, overlap=3)
        assert chunks == ["x" * 10, "x" * 10, "x" * 5]

    def test_consecutive_chunks_overlap(self):
        text = " ".join(f"Sentence number {i}." for i in range(50))
        chunks = chunk_text(text, chunk_size=100, overlap=40)
        assert all(len(chunk) <= 100 for chunk in chunks)
        for previous, current in zip(chunks, chunks[1:]):
            assert current.split(". ")[0] in previous


class TestReadDocumentsFromDirectory:
    def test_reads_txt_files(self, tmp_path):
        (tmp_path / "doc.txt").write_text("Hello world")
        docs = read_documents_from_directory(str(tmp_path))
        assert len(docs) == 1
        assert docs[0].text == "Hello world"
        assert docs[0].metadata["filename"] == "doc.txt"

    def test_reads_multiple_files(self, tmp_path):
        (tmp_path / "a.txt").write_text("First")
        (tmp_path / "b.txt").write_text("Second")
        docs = read_documents_from_directory(str(tmp_path))
        assert len(docs) == 2

    def test_skips_empty_files(self, tmp_path):
        (tmp_path / "empty.txt").write_text("")
        (tmp_path / "real.txt").write_text("Content")
        docs = read_documents_from_directory(str(tmp_path))
        assert len(docs) == 1

    def test_nonexistent_directory(self):
        docs = read_documents_from_directory("/nonexistent/path")
        assert docs == []


class TestSimpleVectorStore:
    @pytest.fixture
    def embed_fn(self):
        """Mock embedding function that returns a simple vector based on text length."""
        def fn(text, input_type="passage"):
            # Return a simple deterministic vector
            n = len(text) % 10
            return [float(n)] * 4
        return fn

    def test_create_empty_store(self, tmp_path):
        store = SimpleVectorStore(persist_dir=str(tmp_path / "store"))
        assert len(store) == 0

    def test_insert_and_persist(self, tmp_path, embed_fn):
        store_dir = str(tmp_path / "store")
        store = SimpleVectorStore(persist_dir=store_dir, embed_fn=embed_fn)
        doc = Document(text="test document", metadata={"key": "val"}, doc_id="d1")
        store.insert(doc)
        assert len(store) == 1

        # Verify persistence
        store2 = SimpleVectorStore(persist_dir=store_dir, embed_fn=embed_fn)
        assert len(store2) == 1

    def test_insert_many(self, tmp_path, embed_fn):
        store = SimpleVectorStore(persist_dir=str(tmp_path / "store"), embed_fn=embed_fn)
        docs = [
            Document(text="doc one", doc_id="d1"),
            Document(text="doc two", doc_id="d2"),
        ]
        store.insert_many(docs)
        assert len(store) == 2

    def test_instances_merge_writes_and_hot_reload(self, tmp_path, embed_fn):
        store_dir = str(tmp_path / "store")
        first = SimpleVectorStore(persist_dir=store_dir, embed_fn=embed_fn)
        second = SimpleVectorStore(persist_dir=store_dir, embed_fn=embed_fn)

        first.insert(Document(text="first", doc_id="d1"))
        second.insert(Document(text="second", doc_id="d2"))

        assert set(first.docs) == {"d1", "d2"}
        assert set(second.docs) == {"d1", "d2"}

    def test_insert_many_embedding_failure_is_atomic(self, tmp_path):
        calls = 0

        def failing_embed(text, input_type="passage"):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("embedding failed")
            return [1.0, 0.0]

        store_dir = str(tmp_path / "store")
        store = SimpleVectorStore(persist_dir=store_dir, embed_fn=failing_embed)
        with pytest.raises(RuntimeError, match="embedding failed"):
            store.insert_many(
                [Document(text="first", doc_id="d1"), Document(text="second", doc_id="d2")]
            )

        reloaded = SimpleVectorStore(persist_dir=store_dir)
        assert len(reloaded) == 0

    def test_search(self, tmp_path, embed_fn):
        store = SimpleVectorStore(persist_dir=str(tmp_path / "store"), embed_fn=embed_fn)
        store.insert(Document(text="machine learning", doc_id="d1"))
        store.insert(Document(text="deep learning", doc_id="d2"))
        results = store.search("learning", top_k=2)
        assert len(results) <= 2
        for r in results:
            assert isinstance(r, RetrievalResult)
            assert r.score is not None

    def test_search_results_ordered_by_similarity(self, tmp_path):
        """Test that search results are returned in descending similarity order."""
        # Use an embedding function that produces distinct vectors per text
        def directional_embed(text, input_type="passage"):
            if "artificial intelligence" in text.lower():
                return [0.9, 0.1, 0.0, 0.0]
            elif "machine learning" in text.lower():
                return [0.7, 0.3, 0.0, 0.0]
            elif "cooking recipes" in text.lower():
                return [0.0, 0.0, 0.9, 0.1]
            return [0.5, 0.5, 0.0, 0.0]  # default / query

        store = SimpleVectorStore(persist_dir=str(tmp_path / "store"), embed_fn=directional_embed)
        store.insert(Document(text="cooking recipes for dinner", doc_id="d1"))
        store.insert(Document(text="artificial intelligence research", doc_id="d2"))
        store.insert(Document(text="machine learning algorithms", doc_id="d3"))

        results = store.search("artificial intelligence overview", top_k=3)
        assert len(results) >= 2
        # Results must be in descending similarity order
        for i in range(len(results) - 1):
            assert results[i].score >= results[i + 1].score

    def test_search_scores_match_cosine_and_respect_top_k(self, tmp_path):
        vectors = {
            "a": [1.0, 0.0, 0.0],
            "b": [0.6, 0.8, 0.0],
            "c": [0.0, 0.0, 1.0],
            "zero": [0.0, 0.0, 0.0],
            "q": [1.0, 0.2, 0.0],
        }

        def embed(text, input_type="passage"):
            return vectors[text]

        store = SimpleVectorStore(persist_dir=str(tmp_path / "store"), embed_fn=embed)
        for key in ("c", "zero", "b", "a"):
            store.insert(Document(text=key, doc_id=key))

        results = store.search("q", top_k=2)

        assert [r.doc_id for r in results] == ["a", "b"]
        assert results[0].score == pytest.approx(_cosine(vectors["q"], vectors["a"]))
        assert results[1].score == pytest.approx(_cosine(vectors["q"], vectors["b"]))
        assert store.search("q", top_k=0) == []

    def test_search_ties_keep_insertion_order(self, tmp_path):
        store = SimpleVectorStore(
            persist_dir=str(tmp_path / "store"),
            embed_fn=lambda text, input_type="passage": [1.0, 1.0],
        )
        for doc_id in ("first", "second", "third"):
            store.insert(Document(text=doc_id, doc_id=doc_id))
        assert [r.doc_id for r in store.search("q", top_k=3)] == ["first", "second", "third"]

    def test_insert_many_uses_batch_embedding_when_available(self, tmp_path):
        single = Mock(return_value=[0.0, 1.0])
        batch = Mock(side_effect=lambda texts, input_type="passage": [[float(len(t)), 1.0] for t in texts])
        store = SimpleVectorStore(
            persist_dir=str(tmp_path / "store"), embed_fn=single, embed_batch_fn=batch
        )

        store.insert_many([Document(text="a", doc_id="d1"), Document(text="bbb", doc_id="d2")])

        batch.assert_called_once_with(["a", "bbb"], input_type="passage")
        single.assert_not_called()
        assert store.docs["d1"]["embedding"] == [1.0, 1.0]
        assert store.docs["d2"]["embedding"] == [3.0, 1.0]

    def test_insert_many_rejects_short_batch_response(self, tmp_path):
        store_dir = str(tmp_path / "store")
        store = SimpleVectorStore(
            persist_dir=store_dir,
            embed_fn=Mock(),
            embed_batch_fn=lambda texts, input_type="passage": [[1.0]],
        )
        with pytest.raises(ValueError, match="1 vectors for 2 documents"):
            store.insert_many([Document(text="a", doc_id="d1"), Document(text="b", doc_id="d2")])
        assert len(SimpleVectorStore(persist_dir=store_dir)) == 0

    def test_search_empty_store(self, tmp_path, embed_fn):
        store = SimpleVectorStore(persist_dir=str(tmp_path / "store"), embed_fn=embed_fn)
        results = store.search("query", top_k=5)
        assert results == []

    def test_search_no_embed_fn(self, tmp_path):
        store = SimpleVectorStore(persist_dir=str(tmp_path / "store"))
        results = store.search("query")
        assert results == []

    def test_get_document(self, tmp_path, embed_fn):
        store = SimpleVectorStore(persist_dir=str(tmp_path / "store"), embed_fn=embed_fn)
        store.insert(Document(text="hello", metadata={"k": "v"}, doc_id="d1"))
        doc = store.get_document("d1")
        assert doc is not None
        assert doc.text == "hello"
        assert doc.doc_id == "d1"

    def test_get_document_not_found(self, tmp_path):
        store = SimpleVectorStore(persist_dir=str(tmp_path / "store"))
        assert store.get_document("nonexistent") is None

    def test_delete_document(self, tmp_path, embed_fn):
        store = SimpleVectorStore(persist_dir=str(tmp_path / "store"), embed_fn=embed_fn)
        store.insert(Document(text="to delete", doc_id="d1"))
        assert len(store) == 1
        assert store.delete_document("d1") is True
        assert len(store) == 0

    def test_delete_document_not_found(self, tmp_path):
        store = SimpleVectorStore(persist_dir=str(tmp_path / "store"))
        assert store.delete_document("nonexistent") is False

    def test_docs_property(self, tmp_path, embed_fn):
        store = SimpleVectorStore(persist_dir=str(tmp_path / "store"), embed_fn=embed_fn)
        store.insert(Document(text="doc1", doc_id="d1"))
        store.insert(Document(text="doc2", doc_id="d2"))
        docs = store.docs
        assert "d1" in docs
        assert "d2" in docs

    def test_from_documents(self, tmp_path, embed_fn):
        docs = [
            Document(text="first", doc_id="d1"),
            Document(text="second", doc_id="d2"),
        ]
        store = SimpleVectorStore.from_documents(docs, persist_dir=str(tmp_path / "store"), embed_fn=embed_fn)
        assert len(store) == 2

    def test_corrupted_store_file(self, tmp_path):
        store_dir = tmp_path / "store"
        store_dir.mkdir()
        (store_dir / "vector_store.json").write_text("not valid json")
        store = SimpleVectorStore(persist_dir=str(store_dir))
        assert len(store) == 0

    def test_corrupt_file_is_copied_aside_and_never_overwritten(self, tmp_path, embed_fn):
        store_dir = tmp_path / "store"
        store_dir.mkdir()
        store_file = store_dir / "vector_store.json"
        store_file.write_text("{truncated")
        store = SimpleVectorStore(persist_dir=str(store_dir), embed_fn=embed_fn)

        backups = list(store_dir.glob("vector_store.json.corrupt-*"))
        assert len(backups) == 1
        assert backups[0].read_text() == "{truncated"

        for write in (
            lambda: store.insert(Document(text="new", doc_id="d1")),
            lambda: store.insert_many([Document(text="new", doc_id="d1")]),
            lambda: store.delete_document("d1"),
            lambda: store.update_metadata("d1", {"k": "v"}),
            lambda: store.replace_many([Document(text="new", doc_id="d1")], []),
        ):
            with pytest.raises(VectorStoreReadError):
                write()
        assert store_file.read_text() == "{truncated"
        # Repeated failures reuse the same backup instead of piling up copies.
        assert len(list(store_dir.glob("vector_store.json.corrupt-*"))) == 1

    def test_corruption_after_load_blocks_writes(self, tmp_path, embed_fn):
        store_dir = tmp_path / "store"
        store = SimpleVectorStore(persist_dir=str(store_dir), embed_fn=embed_fn)
        store.insert(Document(text="keep me", doc_id="d1"))
        store_file = store_dir / "vector_store.json"
        good = store_file.read_text()
        store_file.write_text(good[: len(good) // 2])

        with pytest.raises(VectorStoreReadError):
            store.insert(Document(text="second", doc_id="d2"))
        assert store_file.read_text() == good[: len(good) // 2]
        assert list(store_dir.glob("vector_store.json.corrupt-*"))

    def test_deferred_inserts_survive_refresh_from_other_writer(self, tmp_path, embed_fn):
        """Regression: insert(persist=False) reloaded from disk and dropped earlier inserts."""
        store_dir = str(tmp_path / "store")
        batch = SimpleVectorStore(persist_dir=store_dir, embed_fn=embed_fn)
        other = SimpleVectorStore(persist_dir=store_dir, embed_fn=embed_fn)

        batch.insert(Document(text="pending one", doc_id="p1"), persist=False)
        other.insert(Document(text="other writer", doc_id="o1"))
        batch.insert(Document(text="pending two", doc_id="p2"), persist=False)

        assert {"p1", "p2", "o1"} <= set(batch.docs)
        batch.persist()

        reloaded = SimpleVectorStore(persist_dir=store_dir)
        assert set(reloaded.docs) == {"p1", "p2", "o1"}

    def test_persist_only_flushes_pending_entries(self, tmp_path, embed_fn):
        """Regression: persist() overlaid stale loaded docs over newer disk state."""
        store_dir = str(tmp_path / "store")
        seed = SimpleVectorStore(persist_dir=store_dir, embed_fn=embed_fn)
        seed.insert(Document(text="lesson a", metadata={"is_forgotten": False}, doc_id="a"))
        seed.insert(Document(text="lesson b", metadata={"is_forgotten": False}, doc_id="b"))
        seed.insert(Document(text="lesson c", doc_id="c"))

        audit = SimpleVectorStore(persist_dir=store_dir, embed_fn=embed_fn)
        assert set(audit.docs) == {"a", "b", "c"}

        bot = SimpleVectorStore(persist_dir=store_dir, embed_fn=embed_fn)
        bot.update_metadata("a", {"is_forgotten": True})
        bot.delete_document("c")

        audit.insert(
            Document(text="lesson b rewritten", metadata={"is_forgotten": False}, doc_id="b"),
            persist=False,
        )
        audit.persist()

        final = SimpleVectorStore(persist_dir=store_dir).docs
        assert final["a"]["metadata"]["is_forgotten"] is True
        assert "c" not in final
        assert final["b"]["text"] == "lesson b rewritten"

    def test_rewrite_keeps_concurrent_forget(self, tmp_path, embed_fn):
        """A text rewrite of a lesson forgotten elsewhere stays forgotten."""
        store_dir = str(tmp_path / "store")
        audit = SimpleVectorStore(persist_dir=store_dir, embed_fn=embed_fn)
        audit.insert(Document(text="old", metadata={"is_forgotten": False}, doc_id="a"))

        bot = SimpleVectorStore(persist_dir=store_dir, embed_fn=embed_fn)
        bot.update_metadata("a", {"is_forgotten": True})

        audit.insert(
            Document(text="new", metadata={"is_forgotten": False, "tags": "x"}, doc_id="a"),
            persist=False,
        )
        audit.persist()

        final = SimpleVectorStore(persist_dir=store_dir).docs["a"]
        assert final["text"] == "new"
        assert final["metadata"] == {"is_forgotten": True, "tags": "x"}

    def test_persist_without_pending_does_not_write(self, tmp_path, embed_fn):
        store_dir = tmp_path / "store"
        store = SimpleVectorStore(persist_dir=str(store_dir), embed_fn=embed_fn)
        store.persist()
        assert not (store_dir / "vector_store.json").exists()

    def test_replace_many_remove_where_runs_against_latest_file(self, tmp_path, embed_fn):
        store_dir = str(tmp_path / "store")
        first = SimpleVectorStore(persist_dir=store_dir, embed_fn=embed_fn)
        second = SimpleVectorStore(persist_dir=store_dir, embed_fn=embed_fn)
        second.insert(Document(text="old copy", metadata={"kind": "old"}, doc_id="old"))
        second.insert(Document(text="keep", metadata={"kind": "keep"}, doc_id="keep"))

        first.replace_many(
            [Document(text="new copy", metadata={"kind": "old"}, doc_id="new")],
            remove_where=lambda doc_id, data: data["metadata"].get("kind") == "old",
        )

        assert set(SimpleVectorStore(persist_dir=store_dir).docs) == {"new", "keep"}

    def test_concurrent_threads_share_one_instance(self, tmp_path, embed_fn):
        import threading

        store = SimpleVectorStore(persist_dir=str(tmp_path / "store"), embed_fn=embed_fn)
        errors = []

        def worker(n):
            try:
                for i in range(10):
                    store.insert(Document(text=f"t{n}-{i}", doc_id=f"{n}-{i}"), persist=(i % 2 == 0))
                    store.search("query", top_k=3)
            except Exception as exc:  # pragma: no cover - surfaced below
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(n,)) for n in range(6)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        store.persist()

        assert errors == []
        assert len(SimpleVectorStore(persist_dir=str(tmp_path / "store"))) == 60
