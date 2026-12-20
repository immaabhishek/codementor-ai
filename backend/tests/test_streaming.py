import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import main


def parse_sse_events(response_text):
    events = []

    for block in response_text.strip().split("\n\n"):
        for line in block.splitlines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))

    return events


def test_stream_endpoint_returns_analysis_and_tokens(monkeypatch):
    monkeypatch.setattr(
        main,
        "predict_security_vulnerability",
        lambda code, language: {
            "supported": True,
            "status": "completed",
            "prediction": "Safe",
            "confidence": 95.0
        }
    )

    monkeypatch.setattr(
        main.rag_engine,
        "query_rag",
        lambda code, language, top_k=3: []
    )

    monkeypatch.setattr(
        main,
        "generate_llm_review_stream",
        lambda *args: iter([
            {"type": "token", "text": "Code looks "},
            {"type": "token", "text": "good."},
            {"type": "review_complete", "model_used": "test-model"}
        ])
    )

    client = TestClient(main.app)

    response = client.post(
        "/api/analyze/stream",
        json={
            "code": "int main() { return 0; }",
            "language": "c"
        }
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")

    events = parse_sse_events(response.text)

    assert [event["type"] for event in events] == [
        "analysis",
        "token",
        "token",
        "review_complete",
        "done"
    ]

    assert events[0]["analysis"]["time_complexity"]["complexity"] == "O(1)"
    assert events[1]["text"] == "Code looks "
    assert events[2]["text"] == "good."


def test_stream_endpoint_rejects_invalid_request():
    client = TestClient(main.app)

    response = client.post(
        "/api/analyze/stream",
        json={
            "code": "   ",
            "language": "c"
        }
    )

    assert response.status_code == 422


def test_stream_returns_error_without_api_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    events = list(
        main.generate_llm_review_stream(
            "int main() {}",
            "c",
            {},
            {},
            {},
            []
        )
    )

    assert len(events) == 1
    assert events[0]["type"] == "review_error"
    assert "API key not found" in events[0]["message"]


def test_stream_returns_gemini_chunks(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-api-key")

    captured_models = []

    class FakeModels:
        def generate_content_stream(self, model, contents):
            captured_models.append(model)

            return iter([
                SimpleNamespace(text="First chunk "),
                SimpleNamespace(text="second chunk"),
                SimpleNamespace(text=None)
            ])

    class FakeClient:
        def __init__(self, api_key):
            assert api_key == "test-api-key"
            self.models = FakeModels()

    monkeypatch.setattr(main.genai, "Client", FakeClient)

    events = list(
        main.generate_llm_review_stream(
            "int main() {}",
            "c",
            {},
            {},
            {},
            []
        )
    )

    assert events == [
        {"type": "token", "text": "First chunk "},
        {"type": "token", "text": "second chunk"},
        {
            "type": "review_complete",
            "model_used": "gemini-3.8-flash"
        }
    ]

    assert captured_models == ["gemini-3.8-flash"]


def test_stream_falls_back_to_second_model(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-api-key")

    attempted_models = []

    class FakeModels:
        def generate_content_stream(self, model, contents):
            attempted_models.append(model)

            if len(attempted_models) == 1:
                raise RuntimeError("Primary model unavailable")

            return iter([
                SimpleNamespace(text="Fallback response")
            ])

    class FakeClient:
        def __init__(self, api_key):
            self.models = FakeModels()

    monkeypatch.setattr(main.genai, "Client", FakeClient)

    events = list(
        main.generate_llm_review_stream(
            "int main() {}",
            "c",
            {},
            {},
            {},
            []
        )
    )

    assert events[0]["type"] == "token"
    assert events[0]["text"] == "Fallback response"

    assert events[1] == {
        "type": "review_complete",
        "model_used": "gemini-3.5-flash-lite"
    }

    assert len(attempted_models) == 2


def test_stream_returns_error_when_both_models_fail(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-api-key")

    class FakeModels:
        def generate_content_stream(self, model, contents):
            raise RuntimeError("Simulated model failure")

    class FakeClient:
        def __init__(self, api_key):
            self.models = FakeModels()

    monkeypatch.setattr(main.genai, "Client", FakeClient)

    events = list(
        main.generate_llm_review_stream(
            "int main() {}",
            "c",
            {},
            {},
            {},
            []
        )
    )

    assert len(events) == 1
    assert events[0]["type"] == "review_error"
    assert "All configured Gemini models failed" in events[0]["message"]


def test_stream_handles_client_initialization_failure(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-api-key")

    class FakeClient:
        def __init__(self, api_key):
            raise RuntimeError("Client initialization failed")

    monkeypatch.setattr(main.genai, "Client", FakeClient)

    events = list(
        main.generate_llm_review_stream(
            "int main() {}",
            "c",
            {},
            {},
            {},
            []
        )
    )

    assert len(events) == 1
    assert events[0]["type"] == "review_error"
    assert "Client initialization failed" in events[0]["message"]


def test_stream_reports_error_after_partial_response(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-api-key")

    attempted_models = []

    class FakeModels:
        def generate_content_stream(self, model, contents):
            attempted_models.append(model)

            def generate():
                yield SimpleNamespace(text="Partial response")
                raise RuntimeError("Stream interrupted")

            return generate()

    class FakeClient:
        def __init__(self, api_key):
            self.models = FakeModels()

    monkeypatch.setattr(main.genai, "Client", FakeClient)

    events = list(
        main.generate_llm_review_stream(
            "int main() {}",
            "c",
            {},
            {},
            {},
            []
        )
    )

    assert events[0] == {
        "type": "token",
        "text": "Partial response"
    }

    assert events[1]["type"] == "review_error"
    assert "interrupted" in events[1]["message"]
    assert len(attempted_models) == 1
