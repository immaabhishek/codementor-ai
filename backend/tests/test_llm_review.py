from types import SimpleNamespace

import main


def call_review(rag_context=None):
    return main.generate_llm_review(
        code="int main() { return 0; }",
        language="c",
        features={"loops": 0},
        time_complexity={"complexity": "O(1)"},
        ml_risk={"risk_level": "Low"},
        rag_context=rag_context
    )


def test_llm_review_disabled_without_api_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    result = call_review()

    assert result["enabled"] is False
    assert "API key not found" in result["message"]


def test_llm_review_successful_response(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-api-key")

    captured = {}

    class FakeModels:
        def generate_content(self, model, contents):
            captured["model"] = model
            captured["prompt"] = contents
            return SimpleNamespace(text="Code review completed.")

    class FakeClient:
        def __init__(self, api_key):
            assert api_key == "test-api-key"
            self.models = FakeModels()

    monkeypatch.setattr(main.genai, "Client", FakeClient)

    result = call_review([
        {
            "title": "Buffer Safety",
            "pattern_description": "Avoid unsafe buffer operations.",
            "recommendation": "Use bounded input."
        }
    ])

    assert result["enabled"] is True
    assert result["review"] == "Code review completed."
    assert result["model_used"] == "gemini-3.8-flash"
    assert "Buffer Safety" in captured["prompt"]
    assert "Use bounded input." in captured["prompt"]


def test_llm_review_falls_back_to_second_model(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-api-key")

    attempted_models = []

    class FakeModels:
        def generate_content(self, model, contents):
            attempted_models.append(model)

            if len(attempted_models) == 1:
                raise RuntimeError("Primary model unavailable")

            return SimpleNamespace(text="Fallback review.")

    class FakeClient:
        def __init__(self, api_key):
            self.models = FakeModels()

    monkeypatch.setattr(main.genai, "Client", FakeClient)

    result = call_review()

    assert result["enabled"] is True
    assert result["review"] == "Fallback review."
    assert result["model_used"] == "gemini-3.5-flash-lite"
    assert len(attempted_models) == 2


def test_llm_review_returns_error_when_all_models_fail(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-api-key")

    class FakeModels:
        def generate_content(self, model, contents):
            raise RuntimeError("Simulated model failure")

    class FakeClient:
        def __init__(self, api_key):
            self.models = FakeModels()

    monkeypatch.setattr(main.genai, "Client", FakeClient)

    result = call_review()

    assert result["enabled"] is False
    assert "All configured Gemini models failed" in result["message"]
    assert "Simulated model failure" in result["message"]


def test_llm_review_handles_empty_response(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-api-key")

    class FakeModels:
        def generate_content(self, model, contents):
            return SimpleNamespace(text="")

    class FakeClient:
        def __init__(self, api_key):
            self.models = FakeModels()

    monkeypatch.setattr(main.genai, "Client", FakeClient)

    result = call_review()

    assert result["enabled"] is False
    assert "Empty response received" in result["message"]


def test_llm_review_handles_client_initialization_failure(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-api-key")

    class FakeClient:
        def __init__(self, api_key):
            raise RuntimeError("Client initialization failed")

    monkeypatch.setattr(main.genai, "Client", FakeClient)

    result = call_review()

    assert result["enabled"] is False
    assert "client initialization failed" in result["message"].lower()
