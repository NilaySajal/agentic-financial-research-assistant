import pytest

from finresearch.vectorstore import InMemoryVectorStore, Record, clean_metadata, to_chroma_where


def _store():
    store = InMemoryVectorStore()
    store.upsert(
        [
            Record("a:0", "Supplier disruption in Taiwan could delay robot shipments.", {"doc_id": "a", "ticker": "ACME", "source_type": "filing"}),
            Record("b:0", "Revenue grew 18% to $812 million in fiscal 2026.", {"doc_id": "b", "ticker": "ACME", "source_type": "filing"}),
            Record("c:0", "Grocery chain signs robot contract.", {"doc_id": "c", "ticker": "ACME", "source_type": "news"}),
            Record("d:0", "Supplier disruption hits another company.", {"doc_id": "d", "ticker": "OTHER", "source_type": "filing"}),
        ]
    )
    return store


def test_query_ranks_relevant_chunk_first():
    hits = _store().query("supplier disruption risk Taiwan", k=2, where={"ticker": "ACME"})
    assert hits[0].id == "a:0"
    assert all(h.metadata["ticker"] == "ACME" for h in hits)


def test_where_in_filter():
    hits = _store().query("robots", k=5, where={"doc_id": {"$in": ["b", "c"]}})
    assert {h.id for h in hits} == {"b:0", "c:0"}


def test_upsert_is_idempotent_and_has_document():
    store = _store()
    store.upsert([Record("a:0", "updated text", {"doc_id": "a", "ticker": "ACME"})])
    assert store.count() == 4
    assert store.has_document("a") and not store.has_document("zzz")


def test_metadata_cleaning_and_chroma_where():
    assert clean_metadata({"a": None, "b": 1, "c": ["x"]}) == {"b": 1, "c": "['x']"}
    assert to_chroma_where({"ticker": "A"}) == {"ticker": "A"}
    assert to_chroma_where({"ticker": "A", "doc_id": {"$in": ["x"]}}) == {
        "$and": [{"ticker": "A"}, {"doc_id": {"$in": ["x"]}}]
    }


def test_chroma_store_roundtrip(tmp_path):
    pytest.importorskip("chromadb")
    pytest.importorskip("sentence_transformers")
    from finresearch.vectorstore import ChromaVectorStore

    store = ChromaVectorStore(str(tmp_path), "test", "sentence-transformers/all-MiniLM-L6-v2")
    store.upsert([Record("a:0", "Supplier risk in Taiwan.", {"doc_id": "a", "ticker": "ACME"})])
    hits = store.query("Taiwan supplier", k=1, where={"ticker": "ACME", "doc_id": {"$in": ["a"]}})
    assert hits and hits[0].id == "a:0" and store.has_document("a")
