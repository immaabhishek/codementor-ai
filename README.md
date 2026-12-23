# CodeMentor AI

An AI-assisted code review and analysis platform that combines static code analysis, machine-learning-based vulnerability classification, retrieval-augmented generation (RAG), Gemini-powered reviews, and a local Model Context Protocol (MCP) server.

> Built to explore how traditional program analysis and modern AI can work together to help developers understand code quality, complexity, security risks, and possible improvements.

## Overview

CodeMentor AI accepts source code and a programming language, then returns a structured analysis through a FastAPI backend and React frontend. The analysis combines Tree-sitter-derived code features, heuristic complexity estimates, a rule-based bug-risk assessment, a C-only Random Forest vulnerability classifier, knowledge-base retrieval, and an optional Gemini review.

The project also exposes selected analysis capabilities through a standalone MCP server. MCP-compatible clients can use the server's tools to analyze code, estimate complexity, retrieve knowledge-base references, and request vulnerability or AI reviews.

The project is currently developed and tested locally. Production deployment, Docker, and CI/CD are not part of the current setup.

## Key capabilities

- **Code analysis API:** Submit code and a language through `POST /api/analyze`.
- **Streaming code review:** `POST /api/analyze/stream` sends the initial analysis and then streams Gemini review tokens using Server-Sent Events (SSE).
- **MCP server:** A standalone Python MCP server exposes five CodeMentor AI capabilities to MCP-compatible clients over STDIO.
- **Code metrics and complexity hints:** Tree-sitter extracts structural features; the backend provides heuristic time-complexity guidance.
- **Rule-based bug-risk assessment:** Checks a limited set of language-specific patterns and reports possible risks.
- **ML vulnerability classification for C:** A Random Forest model uses 40 Tree-sitter-derived features for C code.
- **Hybrid RAG retrieval:** Combines ChromaDB semantic retrieval with lexical relevance scoring and fallback paths.
- **Gemini code review:** Generates a practical review when `GEMINI_API_KEY` is configured and the service is available.
- **Request protection:** Explicit CORS origins and per-IP rate limiting protect the analysis endpoints.
- **Application logging:** Logs requests, response status, latency, and selected errors to the console and a rotating log file.
- **React interface:** Displays analysis results, risk information, retrieved references, and progressive AI feedback.
- **Automated tests:** The current backend suite contains 98 passing tests, including six MCP-specific tests.

## Architecture

```text
                          React + Vite frontend
                                   |
                         HTTP / fetch + SSE
                                   |
                                   v
                             FastAPI backend
                                   |
             +---------------------+---------------------+
             |                     |                     |
             v                     v                     v
       Feature and           C vulnerability        RAG retrieval
       complexity analysis   Random Forest          ChromaDB + lexical
                             (C only)                ranking
             |                     |                     |
             +---------------------+---------------------+
                                   |
                                   v
                         Optional Gemini review
                                   |
                                   v
                          Structured analysis

       MCP-compatible client -- STDIO --> MCP server
                                          |
                                          v
                               Existing CodeMentor AI
                                analysis and RAG logic
```

The MCP server is a separate local entry point. It reuses existing CodeMentor AI functionality rather than implementing a second analysis engine. The FastAPI application and MCP server can be run independently in separate terminals.

## Tech stack

| Area | Technologies |
|---|---|
| Frontend | React, Vite, JavaScript, fetch API, Server-Sent Events |
| Backend | Python, FastAPI, Pydantic, Uvicorn |
| MCP | MCP Python SDK (`mcp[cli]`), STDIO transport |
| Machine learning | scikit-learn, pandas, NumPy, joblib |
| Code parsing | Tree-sitter C |
| AI integration | Google Gemini API (`google-genai`) |
| Retrieval | ChromaDB, Gemini embeddings, cosine similarity, lexical ranking |
| Testing | pytest, pytest-cov, FastAPI TestClient |
| Logging | Python logging, rotating file handler |
| Data | JSON knowledge documents, JSON embedding cache, persistent local ChromaDB |

## Repository structure

```text
codementor-ai/
├── backend/
│   ├── main.py
│   ├── mcp_server.py
│   ├── rag_store.py
│   ├── benchmark_rag.py
│   ├── requirements.txt
│   ├── requirements-dev.txt
│   ├── data/
│   ├── logs/                         # Generated locally; ignored by Git
│   ├── reports/                      # Generated evaluation reports; ignored by Git
│   ├── knowledge_base/
│   │   ├── dsa_patterns.json
│   │   ├── language_guidelines.json
│   │   ├── bug_antipatterns.json
│   │   ├── vector_index.json         # Embedding cache
│   │   └── chroma_db/                # Persistent local database; ignored by Git
│   ├── ml/
│   │   ├── feature_extractor.py
│   │   ├── security_classifier.py
│   │   ├── train_model.py
│   │   ├── tune_model.py
│   │   ├── evaluate_final_model.py
│   │   ├── evaluate_cross_project.py
│   │   ├── experiment_normalized_features.py
│   │   ├── experiment_feature_ablation.py
│   │   └── artifacts/                # Local trained models; ignored by Git
│   └── tests/
│       ├── test_mcp_server.py
│       └── ...
└── frontend/
    ├── src/
    ├── package.json
    ├── package-lock.json
    └── ...
```

## Run locally

### Prerequisites

- Python 3.13 (the version used for the current local test run)
- Node.js and npm
- A Gemini API key for Gemini review and embedding generation; cached embeddings and lexical fallback may allow some retrieval to work without a key

### 1. Clone the repository

```bash
git clone https://github.com/immaabhishek/codementor-ai.git
cd codementor-ai
```

### 2. Set up the backend

From the repository root:

```powershell
cd backend
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Install development dependencies for tests and the MCP command-line tools:

```powershell
python -m pip install -r requirements-dev.txt
```

Create `backend/.env` and add your Gemini key:

```text
GEMINI_API_KEY=your_gemini_api_key
```

Do not commit API keys or other secrets to Git.

Start the API from the `backend` directory:

```powershell
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

The backend runs at `http://127.0.0.1:8000`.

On startup, the backend initializes the knowledge-base index. ChromaDB uses a persistent local directory at `backend/knowledge_base/chroma_db/`. The generated database and application logs are local runtime data and are ignored by Git.

### 3. Start the frontend

Open a second terminal from the repository root:

```powershell
cd frontend
npm ci
npm run dev
```

Open the local URL printed by Vite (typically `http://localhost:5173`).

### 4. Start the MCP server

The MCP server runs separately from the FastAPI application and communicates with an MCP client over STDIO.

Open another terminal, activate the backend virtual environment, and move into the backend directory:

```powershell
cd backend
.\venv\Scripts\Activate.ps1
mcp dev mcp_server.py
```

This starts the local MCP Inspector workflow so you can connect to the server and inspect or execute its tools.

If the Inspector's automatic launch does not use the project's virtual environment, configure a STDIO connection manually:

- **Transport:** STDIO
- **Command:** the Python executable inside this project's `backend/venv` directory (`backend/venv/Scripts/python.exe` on Windows)
- **Arguments:** the absolute path to `backend/mcp_server.py`

Use the same virtual environment in which `requirements-dev.txt` was installed. The MCP server is currently configured for local use; it is not deployed as a hosted service.

### MCP tools

| Tool | Purpose |
|---|---|
| `analyze_code` | Runs the combined code analysis and returns features, complexity, rule-based risk, the C vulnerability result when supported, feedback, and retrieved RAG context. |
| `detect_vulnerabilities` | Runs the Random Forest vulnerability classifier. The current classifier supports C code only. |
| `get_time_complexity` | Returns a heuristic time-complexity estimate from extracted code features. |
| `search_knowledge_base` | Searches the knowledge base and returns relevant documents. |
| `generate_ai_review` | Uses the existing Gemini review function and returns retrieved reference documents. Gemini availability, quota, and network access are required for a generated review. |

The tools expose the existing analysis and retrieval functionality. They do not make the heuristic complexity estimate or ML classifier definitive proof of code safety or vulnerability.

### 5. Local CORS and rate-limit configuration

By default, the backend allows these local frontend origins:

- `http://localhost:5173`
- `http://127.0.0.1:5173`

For another explicitly trusted origin, set `CORS_ORIGINS` to a comma-separated list of full origins. Wildcard origins are not accepted.

The analysis endpoints are limited to 10 requests per minute per client IP and per endpoint by default. The limit can be adjusted with:

```text
ANALYZE_RATE_LIMIT=10
ANALYZE_RATE_WINDOW_SECONDS=60
```

The current limiter stores counters in the backend process memory. It is suitable for local development and a single process, not a multi-instance production deployment. A shared store would be needed for distributed rate limiting.

## API

### `GET /api/health`

Returns the backend health status. This endpoint is not subject to the analysis rate limit.

### `POST /api/analyze`

Example request:

```json
{
  "code": "int add(int a, int b) { return a + b; }",
  "language": "c"
}
```

The response includes analysis sections such as:

- `features`
- `time_complexity`
- `ml_bug_risk`
- `security_vulnerability`
- `feedback`
- `rag_context`
- `llm_review`

The request validator rejects empty code, empty language values, and code longer than 50,000 characters.

### `POST /api/analyze/stream`

Uses Server-Sent Events (SSE). The stream sends an initial `analysis` event, followed by Gemini review `token` events and a terminal event such as `review_complete` or `review_error`, followed by `done` when the stream finishes normally.

The C vulnerability classifier supports C code only. Other languages are reported as unsupported by that classifier; do not interpret an unsupported result as a clean security result. The rule-based risk assessment and other analysis features are separate from the C-only ML classifier.

## Machine-learning evaluation

The C vulnerability classifier is a Random Forest model trained using the CodeXGLUE Devign code-defect dataset workflow. Tree-sitter extracts 42 structural feature fields; two parser-diagnostic fields are excluded from the classifier, leaving 40 model features.

### Existing V4 benchmark snapshot

| Metric | Result |
|---|---:|
| Accuracy | 56.15% |
| Macro precision | 56.48% |
| Macro recall | 56.49% |
| Macro F1 | 56.15% |
| Vulnerable-class precision | 51.95% |
| Vulnerable-class recall | 60.70% |
| Vulnerable-class F1 | 55.99% |
| Vulnerable-class F2 | 58.72% |
| ROC-AUC | 0.5988 |
| PR-AUC | 0.5784 |

The previously reported test confusion matrix is:

|  | Predicted secure | Predicted vulnerable |
|---|---:|---:|
| Actual secure | 770 | 703 |
| Actual vulnerable | 492 | 760 |

**Evaluation caveat:** The original test split was consulted during earlier experimentation. These figures are a historical benchmark snapshot, not a pristine independent estimate of generalization and not evidence of production-grade detection. The model's confidence score is not a calibrated probability.

### Exploratory cross-project evaluation

A later diagnostic trained on one project and evaluated on the other, using commit-grouped validation within the source project. The candidate hyperparameters and feature design had already been developed using this dataset, so this is exploratory rather than a pristine independent holdout.

Results below use the default probability threshold of `0.50` to make the two directions directly comparable:

| Train project | Evaluation project | Accuracy | Macro F1 | Vulnerable precision | Vulnerable recall | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| FFmpeg | QEMU | 57.19% | 0.5133 | 49.55% | 26.40% | 0.5547 | 0.5117 |
| QEMU | FFmpeg | 54.07% | 0.5406 | 54.99% | 54.74% | 0.5583 | 0.5961 |

The source-project-selected thresholds did not transfer reliably to the other project. In the FFmpeg-to-QEMU direction, the selected threshold caused nearly every target sample to be classified as vulnerable. In the QEMU-to-FFmpeg direction, the selected threshold produced low vulnerable-class recall.

### Feature experiments

Two controlled experiments were run without changing the production feature extractor or V4 model:

- **Feature normalization:** replacing selected raw counts with counts per 100 non-empty lines did not improve cross-project ROC-AUC, PR-AUC, or macro F1 consistently.
- **Feature ablation:** removing line counts or a wider set of code-volume proxy features reduced macro F1 in both evaluation directions compared with the 40-feature baseline.

The existing 40-feature production schema was therefore retained. These experiments do not establish that the current feature set is optimal; they show that these particular changes did not improve the measured cross-project results.

**Current ML limitation:** The available dataset contains two projects (FFmpeg and QEMU). Cross-project results are weak, and the projects were part of previous model-development experiments. More independently labelled projects and a genuinely untouched evaluation set are required before claiming robust generalization. The classifier is an assistive signal and must not replace security review or testing.

The generic application bug-risk assessment is rule-based and is separate from this Random Forest vulnerability classifier.

## Retrieval-augmented generation

The RAG component currently contains 20 knowledge documents:

- 5 DSA patterns
- 11 language guidelines
- 4 bug antipatterns

The retrieval pipeline combines:

- Gemini `gemini-embedding-001` document and query embeddings when available
- Persistent ChromaDB storage with cosine distance
- Lexical relevance scoring and relevance filters
- A JSON embedding cache with a fingerprint to detect knowledge-base changes
- NumPy cosine-similarity fallback if ChromaDB querying fails
- Lexical fallback when embedding generation or vector retrieval is unavailable

### Retrieval benchmark snapshot

A curated benchmark of 18 representative queries was run against the current knowledge base:

| Metric | Result |
|---|---:|
| Queries with an expected document in top 3 (Hit Rate@3) | 100% (18/18) |
| Macro Recall@3 | 100% |
| Mean Reciprocal Rank@3 | 1.0000 |

This is a small, hand-authored benchmark aligned to the current 20 documents. It verifies these selected retrieval cases; it should not be interpreted as 100% retrieval accuracy for arbitrary user queries.

## Automated tests

The backend test suite contains **98 tests** covering request validation, analysis helpers, feature extraction, ML classification, RAG indexing and retrieval, API endpoints, streaming, CORS, rate limiting, and MCP server tools.

Run the complete suite from the repository root:

```powershell
python -m pytest .\backend\tests\ -v
```

The latest local verification completed with **98 passed in 8.83 seconds**. The run emitted three non-blocking warnings: one from the installed AnyIO pytest plugin and two related to FastAPI's deprecated startup event API.

## Logging and operational safeguards

- Request logs include the HTTP method, path, response status, and response duration.
- Application logs are written to the console and `backend/logs/codementor.log`.
- The log file uses rotation at 5 MB with up to three backup files.
- CORS uses explicit origins; wildcard origins are rejected.
- Both analysis endpoints have a default per-IP limit of 10 requests per 60 seconds.
- Log files, local ChromaDB data, virtual environments, generated reports, and trained model artifacts are excluded from Git.

The in-memory rate limiter is not shared between multiple backend processes. Do not treat the current local configuration as a complete production deployment setup.

## Engineering considerations and limitations

- The ML vulnerability classifier currently supports C only.
- ML predictions and rule-based findings can be wrong; review results and test code independently.
- The time-complexity result is a heuristic derived from structural patterns and may not reflect the true complexity of every program.
- Gemini-powered review and embedding generation depend on a valid API key, quotas, network access, and provider availability. Temporary provider errors can prevent an AI review from being generated.
- RAG benchmark results cover 18 curated queries, not all possible code-review requests.
- Cross-project ML evaluation is exploratory and based on only two previously studied projects.
- Rate limiting is in-memory and intended for local/single-process use.
- The MCP server currently uses local STDIO transport; it is not a hosted MCP service.
- The project is a learning and portfolio project, not a certified security scanner.

## Future improvements

- Evaluate on additional independently labelled repositories with project- and commit-disjoint splits.
- Improve C vulnerability coverage and validate feature quality on genuinely unseen projects.
- Consider a shared rate-limit store if the backend is deployed with multiple workers or instances.
- Add CI/CD, Docker support, and a recorded product demo when deployment and presentation work resumes.

## Author

**Abhishek Kumar**  
B.Tech — Electronics and Communication Engineering

- GitHub: [immaabhishek](https://github.com/immaabhishek)
- Repository: [CodeMentor AI](https://github.com/immaabhishek/codementor-ai)

---

If you find this project interesting, feel free to explore the repository and share feedback.
