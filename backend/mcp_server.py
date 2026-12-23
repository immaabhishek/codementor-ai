import logging
import sys
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

from mcp.server import MCPServer
from pydantic import ValidationError

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

with redirect_stdout(sys.stderr):
    import main as application
    from rag_store import rag_engine

logger = logging.getLogger("codementor.mcp")
mcp = MCPServer("CodeMentor AI")


def _validate_request(code: str, language: str) -> application.CodeRequest:
    try:
        return application.CodeRequest(code=code, language=language)
    except ValidationError as error:
        messages = [item["msg"] for item in error.errors()]
        raise ValueError("Invalid code request: " + "; ".join(messages)) from error


def _ensure_rag_ready() -> None:
    if not rag_engine.initialized:
        rag_engine.build_or_load_index()


def _query_knowledge_base(code: str, language: str, top_k: int = 3) -> list[dict[str, Any]]:
    _ensure_rag_ready()
    return rag_engine.query_rag(code, language=language, top_k=top_k)


def _security_prediction(code: str, language: str) -> dict[str, Any]:
    try:
        return application.predict_security_vulnerability(code, language)
    except Exception:
        logger.exception("MCP security prediction failed")
        return {
            "supported": language == "c",
            "status": "unavailable",
            "message": "Security vulnerability model is currently unavailable."
        }


def _review_context(code: str, language: str) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    features = application.extract_code_features(code)
    complexity = application.detect_time_complexity(features)
    rule_risk = application.predict_rule_based_risk(code, language)

    try:
        rag_context = _query_knowledge_base(code, language, top_k=3)
    except Exception:
        logger.exception("MCP RAG retrieval failed")
        rag_context = []

    return features, complexity, rule_risk, rag_context


@mcp.tool()
def analyze_code(code: str, language: str) -> dict[str, Any]:
    """Run CodeMentor AI static analysis, rule-based risk checks, C-only ML classification, and RAG retrieval."""
    request = _validate_request(code, language)
    features, complexity, rule_risk, rag_context = _review_context(
        request.code,
        request.language
    )
    security = _security_prediction(request.code, request.language)
    feedback = application.generate_feedback(features, rule_risk)

    return {
        "success": True,
        "language": request.language,
        "analysis": {
            "features": features,
            "time_complexity": complexity,
            "ml_bug_risk": rule_risk,
            "security_vulnerability": security,
            "feedback": feedback,
            "rag_context": rag_context
        }
    }


@mcp.tool()
def detect_vulnerabilities(code: str, language: str = "c") -> dict[str, Any]:
    """Run the CodeMentor AI Random Forest vulnerability classifier. The ML classifier supports C only."""
    request = _validate_request(code, language)

    if request.language != "c":
        raise ValueError(
            "The Random Forest vulnerability classifier currently supports C code only."
        )

    return {
        "language": request.language,
        "security_vulnerability": _security_prediction(
            request.code,
            request.language
        ),
        "limitations": (
            "This classifier is an assistive signal, not proof that code is safe or vulnerable. "
            "Review findings and test code independently."
        )
    }


@mcp.tool()
def get_time_complexity(code: str, language: str) -> dict[str, Any]:
    """Estimate time complexity using CodeMentor AI's existing structural heuristics."""
    request = _validate_request(code, language)
    features = application.extract_code_features(request.code)

    return {
        "language": request.language,
        "features": features,
        "time_complexity": application.detect_time_complexity(features),
        "limitation": (
            "This is a heuristic estimate based on structural patterns; "
            "it may not capture the true complexity of every program."
        )
    }


@mcp.tool()
def search_knowledge_base(query: str, language: str = "", top_k: int = 3) -> dict[str, Any]:
    """Search CodeMentor AI's ChromaDB and lexical knowledge base for relevant guidance."""
    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    if len(query) > 50000:
        raise ValueError("Search query is too large.")

    if top_k < 1 or top_k > 5:
        raise ValueError("top_k must be between 1 and 5.")

    normalized_language = language.strip().lower()
    results = _query_knowledge_base(
        query.strip(),
        normalized_language,
        top_k=top_k
    )

    return {
        "query": query.strip(),
        "language": normalized_language or None,
        "count": len(results),
        "results": results
    }


@mcp.tool()
def generate_ai_review(code: str, language: str) -> dict[str, Any]:
    """Generate a Gemini-powered CodeMentor review using static analysis and retrieved knowledge."""
    request = _validate_request(code, language)
    features, complexity, rule_risk, rag_context = _review_context(
        request.code,
        request.language
    )
    review = application.generate_llm_review(
        request.code,
        request.language,
        features,
        complexity,
        rule_risk,
        rag_context
    )

    return {
        "language": request.language,
        "llm_review": review,
        "retrieved_documents": [
            {
                "id": item.get("id"),
                "title": item.get("title"),
                "relevance_score": item.get("relevance_score")
            }
            for item in rag_context
        ]
    }


if __name__ == "__main__":
    mcp.run()
