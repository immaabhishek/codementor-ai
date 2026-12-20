import json
import logging
import os
import re
from collections import deque
from logging.handlers import RotatingFileHandler
from math import ceil
from threading import Lock
from time import monotonic, perf_counter

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, field_validator
from dotenv import load_dotenv
from google import genai

from ml.security_classifier import predict_security_vulnerability
from rag_store import rag_engine

load_dotenv()

LOG_DIR = os.path.join(os.path.dirname(__file__), "logs")
LOG_FILE = os.path.join(LOG_DIR, "codementor.log")
os.makedirs(LOG_DIR, exist_ok=True)

logger = logging.getLogger("codementor")
logger.setLevel(os.getenv("LOG_LEVEL", "INFO").upper())
logger.propagate = False

if not logger.handlers:
    log_formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(log_formatter)

    file_handler = RotatingFileHandler(
        LOG_FILE,
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8"
    )
    file_handler.setFormatter(log_formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

app = FastAPI()


@app.middleware("http")
async def request_logging_middleware(request, call_next):
    started_at = perf_counter()

    try:
        response = await call_next(request)
    except Exception:
        logger.exception(
            "Unhandled request error: %s %s",
            request.method,
            request.url.path
        )
        raise

    duration_ms = (perf_counter() - started_at) * 1000
    logger.info(
        "Request completed: %s %s status=%s duration_ms=%.2f",
        request.method,
        request.url.path,
        response.status_code,
        duration_ms
    )

    return response


@app.on_event("startup")
def startup_event():
    try:
        rag_engine.build_or_load_index()
    except Exception as error:
        logger.exception("Startup RAG index build failed")


def get_allowed_origins():
    configured_origins = os.getenv("CORS_ORIGINS", "").strip()

    if not configured_origins:
        return [
            "http://localhost:5173",
            "http://127.0.0.1:5173"
        ]

    origins = [
        origin.strip().rstrip("/")
        for origin in configured_origins.split(",")
        if origin.strip()
    ]

    if not origins or "*" in origins:
        raise ValueError(
            "CORS_ORIGINS must contain explicit origins. Wildcard origins are not allowed."
        )

    return origins


app.add_middleware(
    CORSMiddleware,
    allow_origins=get_allowed_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)


ANALYZE_RATE_LIMIT = max(1, int(os.getenv("ANALYZE_RATE_LIMIT", "10")))
ANALYZE_RATE_WINDOW_SECONDS = max(
    1,
    int(os.getenv("ANALYZE_RATE_WINDOW_SECONDS", "60"))
)

_rate_limit_buckets = {}
_rate_limit_lock = Lock()
_rate_limit_request_count = 0


def enforce_analysis_rate_limit(request: Request):
    global _rate_limit_request_count

    current_time = monotonic()
    client_ip = request.client.host if request.client else "unknown"
    bucket_key = (client_ip, request.url.path)

    with _rate_limit_lock:
        _rate_limit_request_count += 1

        if _rate_limit_request_count % 100 == 0:
            expired_keys = [
                key
                for key, timestamps in _rate_limit_buckets.items()
                if not timestamps
                or current_time - timestamps[-1] >= ANALYZE_RATE_WINDOW_SECONDS
            ]

            for key in expired_keys:
                _rate_limit_buckets.pop(key, None)

        timestamps = _rate_limit_buckets.setdefault(bucket_key, deque())

        while (
            timestamps
            and current_time - timestamps[0] >= ANALYZE_RATE_WINDOW_SECONDS
        ):
            timestamps.popleft()

        if len(timestamps) >= ANALYZE_RATE_LIMIT:
            retry_after = max(
                1,
                ceil(
                    ANALYZE_RATE_WINDOW_SECONDS
                    - (current_time - timestamps[0])
                )
            )

            raise HTTPException(
                status_code=429,
                detail=(
                    "Rate limit exceeded. Please wait before submitting "
                    "another code analysis request."
                ),
                headers={"Retry-After": str(retry_after)}
            )

        timestamps.append(current_time)


class CodeRequest(BaseModel):
    code: str
    language: str

    @field_validator("code")
    @classmethod
    def validate_code(cls, value):
        if not value.strip():
            raise ValueError("Code cannot be empty")

        if len(value) > 50000:
            raise ValueError("Code is too large")

        return value.strip()

    @field_validator("language")
    @classmethod
    def validate_language(cls, value):
        if not value.strip():
            raise ValueError("Language cannot be empty")

        return value.strip().lower()


@app.get("/")
def home():
    return {
        "success": True,
        "message": "CodeMentor AI backend is running"
    }


@app.get("/api/health")
def health():
    return {
        "success": True,
        "status": "UP",
        "service": "CodeMentor AI"
    }


def extract_code_features(code: str):
    lines = code.split("\n")

    total_lines = len(lines)
    non_empty_lines = 0
    loops = 0
    conditions = 0
    max_nested_loop = 0
    current_nested_loop = 0
    uses_sort = 0
    binary_search_pattern = 0

    input_functions = [
        "gets",
        "fgets",
        "scanf",
        "getchar",
        "getc",
        "read"
    ]

    uses_input = 0

    for line in lines:
        clean_line = line.strip().lower()

        if clean_line:
            non_empty_lines += 1

        if re.search(
            r"\b(" + "|".join(input_functions) + r")\s*\(",
            clean_line
        ):
            uses_input = 1

        if "sort(" in clean_line or ".sort(" in clean_line:
            uses_sort = 1

        if "mid" in clean_line and (
            "low" in clean_line or "high" in clean_line
        ):
            binary_search_pattern = 1

        if "while" in clean_line and (
            "/= 2" in clean_line or "= mid" in clean_line
        ):
            binary_search_pattern = 1

        if clean_line.startswith("for") or clean_line.startswith("while"):
            loops += 1
            current_nested_loop += 1
            max_nested_loop = max(
                max_nested_loop,
                current_nested_loop
            )

        if (
            clean_line.startswith("if")
            or " if " in clean_line
            or clean_line.startswith("else")
        ):
            conditions += 1

        if "}" in clean_line and current_nested_loop > 0:
            current_nested_loop -= 1

    nested_loop = 1 if max_nested_loop >= 2 else 0

    return {
        "total_lines": total_lines,
        "non_empty_lines": non_empty_lines,
        "loops": loops,
        "conditions": conditions,
        "nested_loop": nested_loop,
        "uses_sort": uses_sort,
        "binary_search_pattern": binary_search_pattern,
        "uses_input": uses_input
    }


def detect_time_complexity(features):
    loops = features["loops"]
    nested_loop = features["nested_loop"]
    uses_sort = features["uses_sort"]
    binary_search_pattern = features["binary_search_pattern"]

    if uses_sort:
        return {
            "complexity": "O(n log n)",
            "reason": "Sorting function found in the code."
        }

    if binary_search_pattern:
        return {
            "complexity": "O(log n)",
            "reason": "Binary search style pattern found."
        }

    if nested_loop:
        return {
            "complexity": "O(n^2)",
            "reason": "Nested loops found in the code."
        }

    if loops > 0:
        return {
            "complexity": "O(n)",
            "reason": "Loop-based iteration found in the code."
        }

    if features.get("uses_input", 0):
        return {
            "complexity": "Input-dependent",
            "reason": (
                "Input-reading function detected. Actual complexity "
                "depends on input size and processing logic."
            )
        }

    return {
        "complexity": "O(1)",
        "reason": (
            "No loop or sorting pattern found. "
            "Input-dependent operations may not be captured."
        )
    }


def predict_rule_based_risk(code: str, language: str):
    findings = []
    language = language.lower()

    patterns = [
        {
            "languages": ["c", "cpp", "c++"],
            "pattern": r"\b(?:gets|strcpy|strcat|sprintf|vsprintf)\s*\(",
            "severity": "High",
            "points": 4,
            "description": "Potentially unsafe C string-handling function detected."
        },
        {
            "languages": ["c", "cpp", "c++"],
            "pattern": r"\bscanf\s*\(\s*['\"][^'\"]*%s",
            "severity": "Medium",
            "points": 2,
            "description": "Unbounded string input with scanf may cause buffer overflow."
        },
        {
            "languages": ["c", "cpp", "c++"],
            "pattern": r"\bfor\s*\([^;]*;\s*[a-zA-Z_]\w*\s*<=\s*[a-zA-Z_]\w*\s*;",
            "severity": "Medium",
            "points": 3,
            "description": "Potential off-by-one loop boundary detected. Check array and container bounds."
        },
        {
            "languages": ["c", "cpp", "c++"],
            "pattern": r"\b(?:int|char|float|double|long|short|bool|void)\s*\*\s*(\w+)\s*=\s*(?:nullptr|NULL|0)\s*;[\s\S]*?\*\s*\1\b",
            "severity": "High",
            "points": 4,
            "description": "Potential null pointer dereference detected. Validate the pointer before accessing its value."
        },
        {
            "languages": ["python", "javascript", "typescript"],
            "pattern": r"\b(?:eval|exec)\s*\(",
            "severity": "High",
            "points": 4,
            "description": "Dynamic code execution detected. Validate input carefully."
        },
        {
            "languages": ["python"],
            "pattern": r"\bverify\s*=\s*False\b",
            "severity": "High",
            "points": 4,
            "description": "TLS certificate verification appears to be disabled."
        },
        {
            "languages": ["python"],
            "pattern": r"\bshell\s*=\s*True\b",
            "severity": "Medium",
            "points": 2,
            "description": "Shell execution is enabled. Review command injection risks."
        }
    ]

    for item in patterns:
        if language not in item["languages"]:
            continue

        if re.search(item["pattern"], code, re.IGNORECASE):
            findings.append({
                "severity": item["severity"],
                "description": item["description"],
                "points": item["points"]
            })

    score = min(sum(item["points"] for item in findings), 10)

    if any(item["severity"] == "High" for item in findings):
        risk_level = "High"
    elif score >= 2:
        risk_level = "Medium"
    else:
        risk_level = "Low"

    return {
        "risk_level": risk_level,
        "assessment_type": "Rule-based static analysis",
        "risk_score": score,
        "risk_factors": [
            {
                "severity": item["severity"],
                "description": item["description"]
            }
            for item in findings
        ],
        "limitations": (
            "This assessment checks a limited set of code patterns. "
            "It does not prove that code is safe or vulnerable."
        )
    }


def generate_feedback(features, ml_risk):
    feedback = []

    if features["non_empty_lines"] > 50:
        feedback.append(
            "Code is lengthy. Try breaking it into smaller functions."
        )

    if features["nested_loop"] == 1:
        feedback.append(
            "Nested loops found. Check if the solution can be optimized."
        )

    if features["loops"] >= 3:
        feedback.append(
            "Multiple loops found. Review time complexity carefully."
        )

    if features["conditions"] >= 5:
        feedback.append(
            "Many conditions found. Code may become harder to debug."
        )

    if features["uses_sort"] == 1:
        feedback.append(
            "Sorting is used. Make sure O(n log n) complexity is acceptable."
        )

    if features["binary_search_pattern"] == 1:
        feedback.append(
            "Binary search pattern detected. Check boundary conditions carefully."
        )

    if features.get("uses_input", 0):
        feedback.append(
            "Input-reading function detected. "
            "Consider how processing time scales with input size."
        )

    if ml_risk["risk_level"] == "High":
        feedback.append(
            "High-risk code patterns detected. Review the reported findings."
        )

    for finding in ml_risk.get("risk_factors", []):
        feedback.append(finding["description"])

    if not feedback:
        feedback.append(
            "Code looks simple and clean at basic level."
        )

    return feedback


def build_llm_review_prompt(
    code,
    language,
    features,
    time_complexity,
    ml_risk,
    rag_context=None
):
    if rag_context:
        rag_str = (
            "RETRIEVED KNOWLEDGE BASE CONTEXT "
            "(RAG Grounding):\n"
        )

        for idx, item in enumerate(rag_context, 1):
            title = item.get("title", "Reference Rule")
            desc = (
                item.get("pattern_description")
                or item.get("rule")
                or ""
            )
            rec = item.get("recommendation", "")

            rag_str += (
                f"{idx}. [{title}]: {desc} "
                f"Recommendation: {rec}\n"
            )
    else:
        rag_str = (
            "RETRIEVED KNOWLEDGE BASE CONTEXT "
            "(RAG Grounding):\nNone retrieved."
        )

    return f"""
You are CodeMentor AI, a helpful coding mentor.

Review the following {language} code for a beginner programmer.

CODE:
{code}

STATIC ANALYSIS:
{features}

DETECTED TIME COMPLEXITY:
{time_complexity}

RULE-BASED STATIC RISK ASSESSMENT:
{ml_risk}

{rag_str}

Provide a practical and honest code review.
Use retrieved knowledge only when relevant.
Do not force irrelevant RAG references into the review.

Follow these sections:

1. What the code does:
Explain the logic in simple language.

2. Possible bugs:
Identify actual bugs or potential problems.
Do not invent bugs.

3. Edge cases:
Mention test cases the programmer should try.

4. Time and space complexity:
Explain the complexity and whether the detected
complexity may be inaccurate.

5. Optimization suggestions:
Suggest improvements only when useful.

6. Interview explanation:
Explain how the programmer can describe
the code in a technical interview.

Use simple language.
Avoid unnecessary praise.
If the code is too short to identify a problem,
clearly say so.
"""


def generate_llm_review(
    code,
    language,
    features,
    time_complexity,
    ml_risk,
    rag_context=None
):
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        return {
            "enabled": False,
            "message": (
                "Gemini API key not found. "
                "Add GEMINI_API_KEY in .env file."
            )
        }

    prompt = build_llm_review_prompt(
        code,
        language,
        features,
        time_complexity,
        ml_risk,
        rag_context
    )

    models_to_try = [
        "gemini-3.8-flash",
        "gemini-3.5-flash-lite"
    ]

    errors = []

    try:
        client = genai.Client(api_key=api_key)

        for model_name in models_to_try:
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt
                )

                review = getattr(response, "text", None)

                if review and review.strip():
                    return {
                        "enabled": True,
                        "review": review.strip(),
                        "model_used": model_name
                    }

                errors.append(
                    f"{model_name}: Empty response received."
                )

            except Exception as error:
                errors.append(f"{model_name}: {str(error)}")

                logger.warning(
                    "Gemini model %s failed: %s",
                    model_name,
                    error
                )

        return {
            "enabled": False,
            "message": (
                "All configured Gemini models failed. "
                + " | ".join(errors)
            )
        }

    except Exception as error:
        logger.exception("Gemini client initialization failed")

        return {
            "enabled": False,
            "message": f"Gemini client initialization failed: {str(error)}"
        }


def generate_llm_review_stream(
    code,
    language,
    features,
    time_complexity,
    ml_risk,
    rag_context=None
):
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        yield {
            "type": "review_error",
            "message": (
                "Gemini API key not found. "
                "Add GEMINI_API_KEY in .env file."
            )
        }
        return

    try:
        client = genai.Client(api_key=api_key)
    except Exception as error:
        logger.exception("Gemini streaming client initialization failed")

        yield {
            "type": "review_error",
            "message": (
                "Gemini client initialization failed: "
                + str(error)
            )
        }
        return

    prompt = build_llm_review_prompt(
        code,
        language,
        features,
        time_complexity,
        ml_risk,
        rag_context
    )

    models_to_try = [
        "gemini-3.8-flash",
        "gemini-3.5-flash-lite"
    ]

    errors = []

    for model_name in models_to_try:
        emitted_text = False
        stream = None

        try:
            stream = client.models.generate_content_stream(
                model=model_name,
                contents=prompt
            )

            for chunk in stream:
                chunk_text = getattr(chunk, "text", None)

                if chunk_text:
                    emitted_text = True

                    yield {
                        "type": "token",
                        "text": chunk_text
                    }

            if emitted_text:
                yield {
                    "type": "review_complete",
                    "model_used": model_name
                }
                return

            errors.append(
                f"{model_name}: Empty response received."
            )

        except GeneratorExit:
            raise

        except Exception as error:
            errors.append(f"{model_name}: {str(error)}")

            logger.warning(
                "Gemini streaming model %s failed: %s",
                model_name,
                error
            )

            if emitted_text:
                yield {
                    "type": "review_error",
                    "message": (
                        "Gemini streaming was interrupted after "
                        "partial output: " + str(error)
                    )
                }
                return

        finally:
            close_stream = getattr(stream, "close", None)

            if callable(close_stream):
                try:
                    close_stream()
                except Exception as error:
                    logger.warning("Gemini stream cleanup failed: %s", error)

    yield {
        "type": "review_error",
        "message": (
            "All configured Gemini models failed. "
            + " | ".join(errors)
        )
    }


def encode_sse_event(data):
    return (
        "data: "
        + json.dumps(data, ensure_ascii=False)
        + "\n\n"
    )


@app.post("/api/analyze", dependencies=[Depends(enforce_analysis_rate_limit)])
def analyze_code(request: CodeRequest):
    features = extract_code_features(request.code)

    time_complexity = detect_time_complexity(features)

    ml_risk = predict_rule_based_risk(
        request.code,
        request.language
    )

    feedback = generate_feedback(features, ml_risk)

    try:
        security_vulnerability = predict_security_vulnerability(
            request.code,
            request.language
        )

    except Exception as error:
        logger.exception("Security classifier failed")

        security_vulnerability = {
            "supported": request.language == "c",
            "status": "unavailable",
            "message": (
                "Security vulnerability model is currently unavailable."
            )
        }

    try:
        rag_context = rag_engine.query_rag(
            request.code,
            request.language,
            top_k=3
        )
    except Exception as error:
        logger.exception("RAG query failed")
        rag_context = []

    llm_review = generate_llm_review(
        request.code,
        request.language,
        features,
        time_complexity,
        ml_risk,
        rag_context
    )

    return {
        "success": True,
        "language": request.language,
        "analysis": {
            "features": features,
            "time_complexity": time_complexity,
            "ml_bug_risk": ml_risk,
            "security_vulnerability": security_vulnerability,
            "feedback": feedback,
            "rag_context": rag_context,
            "llm_review": llm_review
        }
    }


@app.post(
    "/api/analyze/stream",
    dependencies=[Depends(enforce_analysis_rate_limit)]
)
def analyze_code_stream(request: CodeRequest):
    features = extract_code_features(request.code)

    time_complexity = detect_time_complexity(features)

    ml_risk = predict_rule_based_risk(
        request.code,
        request.language
    )

    feedback = generate_feedback(features, ml_risk)

    try:
        security_vulnerability = predict_security_vulnerability(
            request.code,
            request.language
        )

    except Exception as error:
        logger.exception("Security classifier failed")

        security_vulnerability = {
            "supported": request.language == "c",
            "status": "unavailable",
            "message": (
                "Security vulnerability model is currently unavailable."
            )
        }

    try:
        rag_context = rag_engine.query_rag(
            request.code,
            request.language,
            top_k=3
        )

    except Exception as error:
        logger.exception("RAG query failed")
        rag_context = []

    analysis = {
        "features": features,
        "time_complexity": time_complexity,
        "ml_bug_risk": ml_risk,
        "security_vulnerability": security_vulnerability,
        "feedback": feedback,
        "rag_context": rag_context,
        "llm_review": {
            "enabled": True,
            "review": "",
            "model_used": None
        }
    }

    def event_stream():
        llm_events = generate_llm_review_stream(
            request.code,
            request.language,
            features,
            time_complexity,
            ml_risk,
            rag_context
        )

        try:
            yield encode_sse_event({
                "type": "analysis",
                "success": True,
                "language": request.language,
                "analysis": analysis
            })

            for event in llm_events:
                yield encode_sse_event(event)

            yield encode_sse_event({
                "type": "done"
            })

        finally:
            close_stream = getattr(llm_events, "close", None)
            if callable(close_stream):
                close_stream()

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive"
        }
    )
