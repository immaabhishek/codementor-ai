# CodeMentor AI

An AI-powered code review and analysis platform that combines static code analysis, machine-learning-based vulnerability detection, retrieval-augmented generation (RAG), and Gemini-powered code reviews.

> Built to explore how traditional program analysis and modern AI can work together to help developers understand code quality, complexity, security risks, and possible improvements.

## Overview

CodeMentor AI accepts source code and returns a structured analysis through a FastAPI backend and React frontend. The analysis combines deterministic features, a rule-based bug-risk assessment, a C-language vulnerability classifier, relevant knowledge-base retrieval, and an optional LLM review.

## Key capabilities

- **Code analysis API:** Submit code and a language to the FastAPI `/api/analyze` endpoint.
- **Code metrics and complexity hints:** Extract code features and provide time-complexity guidance.
- **ML vulnerability detection for C:** A Random Forest classifier uses Tree-sitter-extracted features to classify supported C code.
- **RAG-powered references:** Retrieves relevant DSA patterns, language guidance, and bug antipatterns from a curated knowledge base.
- **Gemini code review:** Generates an additional review when a Gemini API key is configured.
- **React interface:** Presents analysis results, risk information, retrieved references, and AI feedback.

## Architecture

```text
                React + Vite frontend
                         |
                         | HTTP / Axios
                         v
                  FastAPI backend
                         |
          +--------------+--------------+
          |              |              |
          v              v              v
    Feature and      C vulnerability   RAG retrieval
    complexity       classifier        knowledge base
    analysis         Random Forest     vector + lexical
          |              |              |
          +--------------+--------------+
                         |
                         v
                 Gemini code review
                   (optional)
                         |
                         v
                 Structured response
```

## Tech stack

| Area | Technologies |
|---|---|
| Frontend | React, Vite, Axios |
| Backend | Python, FastAPI, Pydantic |
| Machine learning | scikit-learn, pandas, NumPy, joblib |
| Code parsing | Tree-sitter |
| AI integration | Google Gemini API (`google-genai`) |
| Retrieval | Gemini embeddings, cosine similarity, lexical ranking |
| Data | JSON knowledge base and generated vector index |

## Repository structure

```text
codementor-ai/
├── backend/
│   ├── main.py
│   ├── rag_store.py
│   ├── ml/
│   │   ├── feature_extractor.py
│   │   └── artifacts/
│   ├── knowledge_base/
│   │   ├── bug_antipatterns.json
│   │   ├── language_guidelines.json
│   │   └── vector_index.json
│   └── requirements.txt
└── frontend/
    ├── src/
    ├── package.json
    └── ...
```

## Run locally

### Prerequisites

- Python 3.10+
- Node.js and npm
- A Gemini API key for the optional LLM review and embedding features

### 1. Clone the repository

```bash
git clone https://github.com/immaabhishek/codementor-ai.git
cd codementor-ai
```

### 2. Start the backend

```bash
cd backend
python -m venv venv
```

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies and start the API:

```bash
pip install -r requirements.txt
uvicorn main:app --reload
```

The backend runs at `http://127.0.0.1:8000`.

### 3. Configure Gemini (optional)

Configure the Gemini API key using the environment-variable name expected by the backend configuration. Do not commit API keys or other secrets to Git.

Without a configured key, the Gemini-powered review is unavailable; the other analysis components can still provide their supported outputs.

### 4. Start the frontend

Open a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Use the local URL printed by Vite.

## API

### `POST /api/analyze`

Example request:

```json
{
  "code": "int add(int a, int b) { return a + b; }",
  "language": "c"
}
```

The response contains analysis sections such as:

- `features`
- `time_complexity`
- `ml_bug_risk`
- `security_vulnerability`
- `feedback`
- `rag_context`
- `llm_review`

The C vulnerability classifier supports C code. Other languages are reported as unsupported by that classifier; do not interpret that as a clean security result.

## Machine-learning evaluation

The C vulnerability classifier is a Random Forest model trained using the CodeXGLUE Devign code-defect dataset workflow. Tree-sitter is used to extract structural code features.

### Current V4 benchmark snapshot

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

The reported test confusion matrix is:

| | Predicted secure | Predicted vulnerable |
|---|---:|---:|
| Actual secure | 770 | 703 |
| Actual vulnerable | 492 | 760 |

**Evaluation caveat:** The test split was consulted during earlier experimentation. Treat these numbers as a benchmark snapshot, not as a pristine independent estimate of generalization or evidence of production-grade detection. The classifier is an assistive signal and must not replace security review or testing. Its confidence score is not a calibrated probability.

The generic application bug-risk assessment is rule-based and is separate from this Random Forest vulnerability classifier.

## Retrieval-augmented generation

The RAG component combines semantic similarity and lexical relevance to retrieve useful knowledge-base entries. The current knowledge base contains 20 documents, including DSA patterns, language guidelines, and bug antipatterns.

Retrieval includes query preprocessing, relevance filtering, ranking, cache fingerprint validation, and a lexical fallback when vector retrieval is unavailable.

## Engineering considerations and limitations

- The vulnerability classifier currently supports C only.
- ML predictions can be wrong; review findings and test code independently.
- Gemini-powered functionality depends on a valid API key and service availability.
- The current CORS configuration is permissive and should be restricted to trusted frontend origins before production use.
- The project is a learning and portfolio project, not a certified security scanner.

## Future improvements

- Evaluate the classifier on a fully untouched holdout dataset.
- Expand language support and improve vulnerability coverage.
- Add automated backend tests and stronger CI validation.
- Restrict CORS and add API rate limiting and request logging.
- Explore a persistent vector database for the RAG pipeline.
- Improve monitoring, deployment documentation, and reproducibility.

## Author

**Abhishek Kumar**  
B.Tech — Electronics and Communication Engineering

- GitHub: [immaabhishek](https://github.com/immaabhishek)
- Repository: [CodeMentor AI](https://github.com/immaabhishek/codementor-ai)

---

If you find this project interesting, feel free to explore the repository and share feedback.
