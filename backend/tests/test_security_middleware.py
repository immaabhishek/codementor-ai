
import pytest
from fastapi.testclient import TestClient

import main


@pytest.fixture
def client():
    return TestClient(main.app)


def reset_rate_limiter(monkeypatch, limit=1):
    main._rate_limit_buckets.clear()
    main._rate_limit_request_count = 0

    monkeypatch.setattr(main, "ANALYZE_RATE_LIMIT", limit)
    monkeypatch.setattr(main, "ANALYZE_RATE_WINDOW_SECONDS", 60)


def mock_analysis_dependencies(monkeypatch):
    monkeypatch.setattr(
        main,
        "predict_security_vulnerability",
        lambda code, language: {
            "supported": False,
            "status": "not_supported",
            "message": "Security model supports C only."
        }
    )

    monkeypatch.setattr(
        main.rag_engine,
        "query_rag",
        lambda code, language, top_k=3: []
    )

    monkeypatch.setattr(
        main,
        "generate_llm_review",
        lambda *args, **kwargs: {
            "enabled": True,
            "review": "Test review",
            "model_used": "test-model"
        }
    )


def test_cors_allows_local_frontend_origin(client):
    response = client.options(
        "/api/analyze",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type"
        }
    )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == (
        "http://localhost:5173"
    )
    assert "access-control-allow-credentials" not in response.headers


def test_cors_rejects_unconfigured_origin(client):
    response = client.options(
        "/api/analyze",
        headers={
            "Origin": "https://untrusted-example.com",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type"
        }
    )

    assert response.status_code == 400
    assert "access-control-allow-origin" not in response.headers


def test_analyze_endpoint_returns_429_after_rate_limit(
    client,
    monkeypatch
):
    reset_rate_limiter(monkeypatch, limit=1)
    mock_analysis_dependencies(monkeypatch)

    payload = {
        "code": "int main() { return 0; }",
        "language": "c"
    }

    first_response = client.post("/api/analyze", json=payload)

    assert first_response.status_code == 200

    second_response = client.post("/api/analyze", json=payload)

    assert second_response.status_code == 429
    assert "Retry-After" in second_response.headers
    assert int(second_response.headers["Retry-After"]) >= 1


def test_stream_endpoint_returns_429_after_rate_limit(
    client,
    monkeypatch
):
    reset_rate_limiter(monkeypatch, limit=1)
    mock_analysis_dependencies(monkeypatch)

    monkeypatch.setattr(
        main,
        "generate_llm_review_stream",
        lambda *args, **kwargs: iter([
            {
                "type": "review_complete",
                "model_used": "test-model"
            }
        ])
    )

    payload = {
        "code": "int main() { return 0; }",
        "language": "c"
    }

    first_response = client.post(
        "/api/analyze/stream",
        json=payload
    )

    assert first_response.status_code == 200
    assert '"type": "done"' in first_response.text

    second_response = client.post(
        "/api/analyze/stream",
        json=payload
    )

    assert second_response.status_code == 429
    assert "Retry-After" in second_response.headers


def test_health_endpoint_is_not_rate_limited(client, monkeypatch):
    reset_rate_limiter(monkeypatch, limit=1)

    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json()["status"] == "UP"
