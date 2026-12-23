import pytest
from mcp import Client

import mcp_server


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
async def mcp_client():
    async with Client(mcp_server.mcp, raise_exceptions=True) as client:
        yield client


@pytest.mark.anyio
async def test_mcp_server_exposes_expected_tools(mcp_client):
    response = await mcp_client.list_tools()
    tool_names = {tool.name for tool in response.tools}

    assert tool_names == {
        "analyze_code",
        "detect_vulnerabilities",
        "get_time_complexity",
        "search_knowledge_base",
        "generate_ai_review"
    }


@pytest.mark.anyio
async def test_get_time_complexity_returns_structured_result(mcp_client):
    result = await mcp_client.call_tool(
        "get_time_complexity",
        {
            "code": "def find_pair(items):\n    for item in items:\n        for other in items:\n            pass",
            "language": "python"
        }
    )

    assert result.is_error is False
    assert result.structured_content["time_complexity"]["complexity"] == "O(n^2)"


@pytest.mark.anyio
async def test_search_knowledge_base_returns_documents(mcp_client, monkeypatch):
    monkeypatch.setattr(
        mcp_server,
        "_query_knowledge_base",
        lambda query, language, top_k=3: [
            {
                "id": "dsa_001",
                "title": "Nested Loop Brute Force Search",
                "relevance_score": 0.91
            }
        ]
    )

    result = await mcp_client.call_tool(
        "search_knowledge_base",
        {
            "query": "Find duplicate values using nested loops",
            "language": "cpp",
            "top_k": 3
        }
    )

    assert result.is_error is False
    assert result.structured_content["count"] == 1
    assert result.structured_content["results"][0]["id"] == "dsa_001"


@pytest.mark.anyio
async def test_analyze_code_returns_analysis_sections(mcp_client, monkeypatch):
    monkeypatch.setattr(
        mcp_server,
        "_query_knowledge_base",
        lambda code, language, top_k=3: []
    )
    monkeypatch.setattr(
        mcp_server.application,
        "predict_security_vulnerability",
        lambda code, language: {
            "supported": False,
            "status": "not_supported",
            "message": "Security classifier supports C only."
        }
    )

    result = await mcp_client.call_tool(
        "analyze_code",
        {
            "code": "def add(a, b):\n    return a + b",
            "language": "python"
        }
    )

    assert result.is_error is False
    analysis = result.structured_content["analysis"]
    assert "features" in analysis
    assert "time_complexity" in analysis
    assert "ml_bug_risk" in analysis
    assert "security_vulnerability" in analysis
    assert "feedback" in analysis
    assert analysis["rag_context"] == []


@pytest.mark.anyio
async def test_detect_vulnerabilities_rejects_unsupported_language(mcp_client):
    result = await mcp_client.call_tool(
        "detect_vulnerabilities",
        {
            "code": "print('hello')",
            "language": "python"
        }
    )

    assert result.is_error is True


@pytest.mark.anyio
async def test_generate_ai_review_uses_existing_gemini_function(mcp_client, monkeypatch):
    monkeypatch.setattr(
        mcp_server,
        "_query_knowledge_base",
        lambda code, language, top_k=3: []
    )
    monkeypatch.setattr(
        mcp_server.application,
        "generate_llm_review",
        lambda *args, **kwargs: {
            "enabled": True,
            "review": "Mocked review",
            "model_used": "test-model"
        }
    )

    result = await mcp_client.call_tool(
        "generate_ai_review",
        {
            "code": "def add(a, b):\n    return a + b",
            "language": "python"
        }
    )

    assert result.is_error is False
    assert result.structured_content["llm_review"]["review"] == "Mocked review"
