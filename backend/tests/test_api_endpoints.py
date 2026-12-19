
import pytest
from fastapi.testclient import TestClient

import main


@pytest.fixture
def client():
    return TestClient(main.app)


def test_home_endpoint(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {
        "success": True,
        "message": "CodeMentor AI backend is running"
    }


def test_health_endpoint(client):
    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json() == {
        "success": True,
        "status": "UP",
        "service": "CodeMentor AI"
    }


def test_analyze_endpoint_returns_expected_response(
    client,
    monkeypatch
):
    def mock_security_prediction(code, language):
        return {
            "supported": True,
            "status": "completed",
            "prediction": "Safe",
            "confidence": 95.0,
            "model": "test-model",
            "threshold": 0.48,
            "diagnostics": {
                "syntax_error_count": 0,
                "has_syntax_error": False
            }
        }

    def mock_rag_query(code, language, top_k=3):
        return []

    def mock_llm_review(*args, **kwargs):
        return {
            "enabled": True,
            "review": "Mocked code review",
            "model_used": "test-model"
        }

    monkeypatch.setattr(
        main,
        "predict_security_vulnerability",
        mock_security_prediction
    )

    monkeypatch.setattr(
        main.rag_engine,
        "query_rag",
        mock_rag_query
    )

    monkeypatch.setattr(
        main,
        "generate_llm_review",
        mock_llm_review
    )

    response = client.post(
        "/api/analyze",
        json={
            "code": "int main() { return 0; }",
            "language": "c"
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["success"] is True
    assert data["language"] == "c"

    analysis = data["analysis"]

    assert "features" in analysis
    assert "time_complexity" in analysis
    assert "ml_bug_risk" in analysis
    assert "security_vulnerability" in analysis
    assert "feedback" in analysis
    assert "rag_context" in analysis
    assert "llm_review" in analysis

    assert analysis["security_vulnerability"]["status"] == "completed"
    assert analysis["rag_context"] == []
    assert analysis["llm_review"]["review"] == "Mocked code review"


@pytest.mark.parametrize(
    "payload",
    [
        {
            "code": "   ",
            "language": "c"
        },
        {
            "code": "int main() {}",
            "language": " "
        },
        {
            "code": "a" * 50001,
            "language": "c"
        }
    ]
)
def test_analyze_endpoint_rejects_invalid_requests(client, payload):
    response = client.post(
        "/api/analyze",
        json=payload
    )

    assert response.status_code == 422
