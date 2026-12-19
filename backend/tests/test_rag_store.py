from types import SimpleNamespace

import pytest

from rag_store import RAGEngine


@pytest.fixture
def engine():
    rag = RAGEngine.__new__(RAGEngine)

    rag.documents = []
    rag.vectors = []
    rag.initialized = True
    rag.client = None
    rag.chroma_client = None
    rag.collection = None
    rag.chroma_available = False

    return rag


def test_prepare_query_removes_comments(engine):
    query = """
#include <stdio.h>
int main() {
    int value = 10; // inline comment
    /* block comment */
    return value;
}
"""

    result = engine._prepare_query(query)

    assert "#include" not in result
    assert "inline comment" not in result
    assert "block comment" not in result
    assert "return value" in result


def test_tokenize_excludes_stop_words(engine):
    result = engine._tokenize(
        "int find duplicate elements using nested loops"
    )

    assert "int" not in result
    assert "using" not in result
    assert "find" in result
    assert "duplicate" in result
    assert "elements" in result


def test_dsa_nested_loop_signal(engine):
    query = """
Find duplicate elements using nested loops.
for (int i = 0; i < n; i++) {
    for (int j = i + 1; j < n; j++) {
        if (arr[i] == arr[j]) return true;
    }
}
"""

    assert engine._has_dsa_pattern_signal(
        "dsa_001",
        query
    ) is True


def test_dsa_filter_rejects_unrelated_nested_loops(engine):
    query = """
for (int i = 0; i < n; i++) {
    for (int j = 0; j < n; j++) {
        cout << arr[i];
    }
}
"""

    assert engine._has_dsa_pattern_signal(
        "dsa_001",
        query
    ) is False


def test_cpp_vector_guideline_signals(engine):
    assert engine._has_cpp_vector_guideline_signal(
        "void process(vector<int> values)"
    ) is True

    assert engine._has_cpp_vector_guideline_signal(
        "for (const auto& item : values)"
    ) is True

    assert engine._has_cpp_vector_guideline_signal(
        "void process(const vector<int>& values)"
    ) is False


def test_query_rag_returns_relevant_dsa_document(engine):
    engine.documents = [
        {
            "id": "dsa_001",
            "language": "cpp",
            "title": "Nested Loop Brute Force Search",
            "pattern_description": "Find duplicate elements using nested loops.",
            "common_triggers": ["duplicate", "nested loops"]
        },
        {
            "id": "bug_002",
            "language": "cpp",
            "title": "Unchecked Mutation Inside Loops",
            "pattern_description": "Modification inside loops.",
            "common_triggers": ["mutation"]
        }
    ]

    query = """
Find duplicate elements using nested loops:
for (int i = 0; i < n; i++) {
    for (int j = i + 1; j < n; j++) {
        if (arr[i] == arr[j]) return true;
    }
}
"""

    results = engine.query_rag(
        query,
        language="cpp",
        top_k=3
    )

    assert len(results) > 0
    assert results[0]["id"] == "dsa_001"
    assert "relevance_score" in results[0]


def test_query_rag_respects_language_filter(engine):
    engine.documents = [
        {
            "id": "lang_c_001",
            "language": "c",
            "title": "Unsafe C String Functions",
            "pattern_description": "Unsafe string input and buffer handling.",
            "common_triggers": ["gets", "strcpy"]
        },
        {
            "id": "lang_cpp_001",
            "language": "cpp",
            "title": "C++ Vector Guidelines",
            "pattern_description": "Use vector references.",
            "common_triggers": ["vector"]
        }
    ]

    results = engine.query_rag(
        "gets buffer input",
        language="c",
        top_k=5
    )

    assert len(results) > 0
    assert all(
        result["language"] == "c"
        for result in results
    )


def test_chroma_distance_is_converted_to_similarity(engine):
    engine.documents = [
        {"id": "doc_1", "language": "c", "title": "Document One"},
        {"id": "doc_2", "language": "c", "title": "Document Two"}
    ]

    engine.vectors = [
        [0.1, 0.2],
        [0.3, 0.4]
    ]

    engine.client = SimpleNamespace(
        models=SimpleNamespace(
            embed_content=lambda **kwargs: SimpleNamespace(
                embeddings=[
                    SimpleNamespace(values=[0.5, 0.6])
                ]
            )
        )
    )

    class FakeCollection:
        def count(self):
            return 2

        def query(self, **kwargs):
            return {
                "ids": [["doc_1", "doc_2"]],
                "distances": [[0.2, 0.7]]
            }

    engine.collection = FakeCollection()
    engine.chroma_available = True

    scores = engine._get_semantic_scores(
        "test query",
        [(0, 1.0), (1, 1.0)]
    )

    assert scores[0] == pytest.approx(0.8)
    assert scores[1] == pytest.approx(0.3)


def test_numpy_fallback_when_chroma_query_fails(engine):
    engine.documents = [
        {"id": "doc_1"},
        {"id": "doc_2"}
    ]

    engine.vectors = [
        [1.0, 0.0],
        [0.0, 1.0]
    ]

    engine.client = SimpleNamespace(
        models=SimpleNamespace(
            embed_content=lambda **kwargs: SimpleNamespace(
                embeddings=[
                    SimpleNamespace(values=[1.0, 0.0])
                ]
            )
        )
    )

    class FakeCollection:
        def count(self):
            return 2

        def query(self, **kwargs):
            raise RuntimeError("Simulated ChromaDB failure")

    engine.collection = FakeCollection()
    engine.chroma_available = True

    scores = engine._get_semantic_scores(
        "test query",
        [(0, 1.0), (1, 1.0)]
    )

    assert scores[0] == pytest.approx(1.0)
    assert scores[1] == pytest.approx(0.0)
