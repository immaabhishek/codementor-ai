import json

import pytest

from rag_store import RAGEngine


class FakeCollection:
    def __init__(self, existing=None):
        self.existing = existing or {}
        self.upsert_calls = []
        self.deleted_ids = []

    def get(self, include=None):
        ids = list(self.existing.keys())

        return {
            "ids": ids,
            "metadatas": [
                self.existing[doc_id]
                for doc_id in ids
            ]
        }

    def upsert(self, ids, embeddings, documents, metadatas):
        self.upsert_calls.append({
            "ids": ids,
            "embeddings": embeddings,
            "documents": documents,
            "metadatas": metadatas
        })

        for doc_id, metadata in zip(ids, metadatas):
            self.existing[doc_id] = metadata

    def delete(self, ids):
        self.deleted_ids.extend(ids)

        for doc_id in ids:
            self.existing.pop(doc_id, None)


@pytest.fixture
def engine():
    rag = RAGEngine.__new__(RAGEngine)

    rag.documents = []
    rag.vectors = []
    rag.initialized = False
    rag.client = None
    rag.chroma_client = None
    rag.collection = None
    rag.chroma_available = False

    return rag


def sample_document(doc_id="doc_1"):
    return {
        "id": doc_id,
        "language": "c",
        "title": "C Buffer Safety",
        "pattern_description": "Buffer overflow prevention.",
        "common_triggers": ["gets", "strcpy"],
        "recommendation": "Use bounded input functions."
    }


def test_load_knowledge_base_loads_all_documents(
    engine,
    monkeypatch,
    tmp_path
):
    files = {
        "dsa_patterns.json": [{"id": "dsa_001"}],
        "language_guidelines.json": [{"id": "lang_c_001"}],
        "bug_antipatterns.json": [{"id": "bug_001"}]
    }

    for filename, documents in files.items():
        (tmp_path / filename).write_text(
            json.dumps(documents),
            encoding="utf-8"
        )

    monkeypatch.setattr(
        "rag_store.KNOWLEDGE_BASE_DIR",
        str(tmp_path)
    )

    engine.load_knowledge_base()

    assert len(engine.documents) == 3
    assert {
        doc["id"] for doc in engine.documents
    } == {
        "dsa_001",
        "lang_c_001",
        "bug_001"
    }


def test_load_knowledge_base_skips_invalid_json(
    engine,
    monkeypatch,
    tmp_path
):
    (tmp_path / "dsa_patterns.json").write_text(
        "{invalid json",
        encoding="utf-8"
    )

    (tmp_path / "language_guidelines.json").write_text(
        json.dumps([{"id": "lang_c_001"}]),
        encoding="utf-8"
    )

    monkeypatch.setattr(
        "rag_store.KNOWLEDGE_BASE_DIR",
        str(tmp_path)
    )

    engine.load_knowledge_base()

    assert len(engine.documents) == 1
    assert engine.documents[0]["id"] == "lang_c_001"


def test_sync_chroma_collection_skips_already_synced_documents(engine):
    doc = sample_document()

    engine.documents = [doc]
    engine.vectors = [[0.1, 0.2, 0.3]]

    fingerprint = engine._get_fingerprint()

    collection = FakeCollection({
        "doc_1": {
            "kb_fingerprint": fingerprint
        }
    })

    engine.collection = collection
    engine.chroma_available = True

    engine._sync_chroma_collection(fingerprint)

    assert collection.upsert_calls == []
    assert collection.deleted_ids == []


def test_sync_chroma_collection_upserts_documents_and_removes_stale_ids(
    engine
):
    doc = sample_document()

    engine.documents = [doc]
    engine.vectors = [[0.1, 0.2, 0.3]]

    fingerprint = engine._get_fingerprint()

    collection = FakeCollection({
        "old_document": {
            "kb_fingerprint": "old_fingerprint"
        }
    })

    engine.collection = collection
    engine.chroma_available = True

    engine._sync_chroma_collection(fingerprint)

    assert len(collection.upsert_calls) == 1
    assert collection.upsert_calls[0]["ids"] == ["doc_1"]
    assert collection.deleted_ids == ["old_document"]
    assert collection.existing["doc_1"]["kb_fingerprint"] == fingerprint


def test_sync_chroma_collection_rejects_duplicate_ids(engine):
    engine.documents = [
        sample_document("duplicate"),
        sample_document("duplicate")
    ]

    engine.vectors = [
        [0.1, 0.2],
        [0.3, 0.4]
    ]

    engine.collection = FakeCollection()
    engine.chroma_available = True

    with pytest.raises(ValueError, match="Duplicate document IDs"):
        engine._sync_chroma_collection(
            engine._get_fingerprint()
        )


def test_build_or_load_index_uses_valid_json_cache(
    engine,
    monkeypatch,
    tmp_path
):
    doc = sample_document()

    (tmp_path / "dsa_patterns.json").write_text(
        json.dumps([doc]),
        encoding="utf-8"
    )

    monkeypatch.setattr(
        "rag_store.KNOWLEDGE_BASE_DIR",
        str(tmp_path)
    )

    cache_file = tmp_path / "vector_index.json"

    monkeypatch.setattr(
        "rag_store.CACHE_FILE",
        str(cache_file)
    )

    engine.documents = [doc]
    fingerprint = engine._get_fingerprint()

    cache_file.write_text(
        json.dumps({
            "fingerprint": fingerprint,
            "documents": [doc],
            "vectors": [[0.1, 0.2, 0.3]]
        }),
        encoding="utf-8"
    )

    collection = FakeCollection()

    engine.collection = collection
    engine.chroma_available = True

    engine.build_or_load_index()

    assert engine.initialized is True
    assert len(engine.documents) == 1
    assert len(engine.vectors) == 1
    assert len(collection.upsert_calls) == 1
    assert collection.upsert_calls[0]["ids"] == ["doc_1"]


def test_build_or_load_index_uses_lexical_fallback_without_cache(
    engine,
    monkeypatch,
    tmp_path
):
    doc = sample_document()

    (tmp_path / "dsa_patterns.json").write_text(
        json.dumps([doc]),
        encoding="utf-8"
    )

    monkeypatch.setattr(
        "rag_store.KNOWLEDGE_BASE_DIR",
        str(tmp_path)
    )

    monkeypatch.setattr(
        "rag_store.CACHE_FILE",
        str(tmp_path / "missing_vector_index.json")
    )

    engine.client = None
    engine.collection = FakeCollection()
    engine.chroma_available = True

    engine.build_or_load_index()

    assert engine.initialized is True
    assert len(engine.documents) == 1
    assert engine.vectors == []
    assert engine.collection.upsert_calls == []
