# CodeMentor AI

**CodeMentor AI** is a full-stack AI-assisted code review platform that combines static code analysis, machine-learning-based risk assessment, retrieval-augmented generation (RAG), and Gemini-powered code reviews.

It helps developers inspect code for potential risk patterns, understand algorithmic complexity, retrieve relevant programming guidance, and receive actionable review suggestions.

> **ML development status:** The project currently includes its existing metric-based risk-classification flow. A separate CodeXGLUE/Devign dataset preparation and cleaning pipeline has also been added for a more focused C-code vulnerability-detection model. Training, independent evaluation, and integration of that new model into the API are the next steps; the new benchmark model is not yet presented as production-integrated.

---

## Features

### Code analysis
- **Static code metrics:** Extracts features such as lines of code, loops, nesting, conditional branches, sorting calls, and binary-search patterns.
- **Time-complexity hints:** Uses code-structure patterns to estimate common complexities such as `O(1)`, `O(n)`, `O(n²)`, `O(log n)`, and `O(n log n)`.
- **Experimental risk baseline:** The existing application combines a Random Forest prediction over handcrafted code metrics with rule-based safety checks to produce a Low, Medium, or High risk result. The current baseline was initially trained on a very small hard-coded sample set and has not yet been validated with a held-out evaluation; treat its risk output as experimental, not as a calibrated probability.

### AI-assisted review
- **RAG knowledge retrieval:** Retrieves relevant DSA patterns, language guidelines, and bug anti-patterns from the project's local knowledge base using Gemini embeddings and vector similarity.
- **Gemini code review:** Generates review feedback covering logic, edge cases, possible optimizations, and interview-oriented explanations.
- **Model fallback:** Supports fallback between configured Gemini models when a model is temporarily unavailable.

### Developer experience
- **Analysis dashboard:** Displays code metrics, complexity hints, risk information, retrieved references, and AI feedback.
- **Report export:** Allows users to download review reports as text files.
- **Recent history:** Keeps recent analysis history in browser local storage.

---

## Tech Stack

| Layer | Technologies |
|---|---|
| Frontend | React, Vite, Axios, CSS |
| Backend | Python, FastAPI, Uvicorn |
| Machine Learning | scikit-learn, NumPy, pandas |
| AI / LLM | Gemini API, `google-genai` |
| Embeddings and RAG | Gemini embeddings, local knowledge base, vector similarity search |
| Dataset tooling | Hugging Face `datasets`, CSV-based preparation and audit scripts |

---

## How It Works

```text
                         Code submitted in React UI
                                    |
                                    v
                              FastAPI Backend
                                    |
             +---------------------+----------------------+
             |                     |                      |
             v                     v                      v
     Static Metrics         Complexity Analysis      RAG Retrieval
       Extractor              (heuristics)          (knowledge base)
             |                     |                      |
             v                     |                      |
      Existing ML +               |                      |
      Rule-based Risk              |                      |
        Assessment                 |                      |
             +---------------------+----------------------+
                                    |
                                    v
                           Gemini Code Reviewer
                                    |
                                    v
                     Analysis Dashboard and Report
```

The separate CodeXGLUE/Devign dataset pipeline prepares data for a focused C vulnerability classifier. It is not yet the model used by the live analysis flow.

---

## Project Structure

```text
codementor-ai/
├── backend/
│   ├── main.py                    # FastAPI routes, existing analysis and Gemini integration
│   ├── rag_store.py               # Knowledge-base embeddings and retrieval
│   ├── requirements.txt           # Main backend dependencies
│   ├── requirements-ml.txt        # Optional dataset preparation dependency
│   ├── prepare_dataset.py         # Download and export CodeXGLUE/Devign splits
│   ├── audit_dataset.py           # Dataset integrity and distribution audit
│   ├── inspect_duplicates.py      # Duplicate and conflicting-label inspection
│   ├── clean_dataset.py           # Creates a cleaned dataset without changing the raw file
│   ├── data/
│   │   └── README.md              # Dataset source, schema, and cleaning notes
│   └── knowledge_base/            # DSA patterns, language rules, and anti-patterns
│       ├── dsa_patterns.json
│       ├── language_guidelines.json
│       └── bug_antipatterns.json
│
├── frontend/
│   ├── src/
│   │   ├── App.jsx                # Main React application
│   │   └── App.css                # Application styles
│   ├── package.json
│   └── vite.config.js
│
└── README.md
```

Generated benchmark CSVs and audit reports are kept locally and excluded from Git. They are not required to run the existing application.

---

## Getting Started

### Prerequisites

- Python installed
- Node.js and npm installed
- A Gemini API key for Gemini-powered reviews and embeddings

### 1. Clone the repository

```bash
git clone https://github.com/immaabhishek/codementor-ai.git
cd codementor-ai
```

### 2. Set up the backend

```bash
cd backend
python -m venv venv
```

Activate the virtual environment.

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
source venv/bin/activate
```

Install the backend dependencies:

```bash
python -m pip install -r requirements.txt
```

Create a `.env` file in the `backend/` directory:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Start the backend from the `backend/` directory:

```bash
uvicorn main:app --reload
```

The API will be available at `http://127.0.0.1:8000`.

### 3. Set up the frontend

Open a second terminal and run:

```bash
cd frontend
npm install
npm run dev
```

Vite will print the local frontend URL, usually `http://localhost:5173`.

---

## ML Dataset Preparation

The project includes an optional pipeline for preparing the **CodeXGLUE Defect Detection (Devign)** dataset for binary C-code vulnerability classification.

- `0`: Secure code
- `1`: Vulnerable / insecure code

This benchmark is focused on C code vulnerability detection. It should not be interpreted as a general-purpose bug dataset for Python, JavaScript, Java, or C++.

### Install the optional dataset dependency

From the repository root, with the backend virtual environment activated:

```powershell
python -m pip install -r backend/requirements-ml.txt
```

### Run the preparation and audit pipeline

Run these commands from the repository root:

```powershell
python backend/prepare_dataset.py
python backend/audit_dataset.py
python backend/inspect_duplicates.py
python backend/clean_dataset.py
```

The scripts perform the following tasks:

1. Download the source dataset and preserve its provided train, validation, and test splits.
2. Export the source code and metadata to a local CSV file.
3. Audit required fields, label values, split counts, duplicates, and cross-split exact-code overlap.
4. Generate duplicate and conflicting-label inspection reports.
5. Create a separate cleaned CSV while preserving the original downloaded CSV.

### Current dataset cleaning snapshot

The current local preparation run produced the following results:

| Split | Secure (`0`) | Vulnerable (`1`) | Total |
|---|---:|---:|---:|
| Train | 11,786 | 9,964 | 21,750 |
| Validation | 1,539 | 1,184 | 2,723 |
| Test | 1,473 | 1,252 | 2,725 |
| **Total** | **14,798** | **12,400** | **27,198** |

The cleaning process excluded duplicate-code groups that had conflicting labels or appeared across multiple original splits. The original CSV is retained unchanged; the cleaned CSV is a separate generated file.

> These counts describe the current local dataset preparation run. They are not model-performance metrics. Accuracy, precision, recall, F1-score, and confusion-matrix results will be documented after the new classifier has been trained and evaluated on the held-out test split.

### Dataset files and licensing

The dataset is available from the [CodeXGLUE Defect Detection dataset page](https://huggingface.co/datasets/google/code_x_glue_cc_defect_detection). Review the dataset card and applicable C-UDA terms before redistributing any dataset contents. The raw and cleaned CSV files and generated reports are excluded from Git; only the preparation scripts and dataset documentation are intended to be version-controlled.

---

## API

### `POST /api/analyze`

Analyzes a code snippet and returns the available static analysis, risk, retrieval, and LLM review results.

**Example request:**

```json
{
  "code": "int maxProfit(vector<int>& prices) { /* implementation */ }",
  "language": "cpp"
}
```

**Illustrative response shape:**

```json
{
  "success": true,
  "language": "cpp",
  "analysis": {
    "features": {
      "total_lines": 15,
      "loops": 2,
      "nested_loop": 1
    },
    "time_complexity": {
      "complexity": "O(n²)",
      "reason": "Nested loops found."
    },
    "ml_bug_risk": {
      "risk_level": "Medium",
      "confidence": 75.0
    },
    "feedback": [
      "Nested loops found. Check whether the solution can be optimized."
    ],
    "rag_context": [
      {
        "title": "Two Pointers Technique",
        "category": "dsa",
        "recommendation": "Consider whether two pointers can reduce the time complexity."
      }
    ],
    "llm_review": {
      "enabled": true,
      "review": "Detailed AI code review..."
    }
  }
}
```

The response is illustrative; exact values and optional fields depend on the submitted code and backend configuration.

---

## Current Limitations and Roadmap

- The current UI supports code review across the languages configured in the application, but the new CodeXGLUE/Devign benchmark pipeline is C-only.
- Static complexity detection is heuristic-based and may not correctly analyze every program structure.
- The existing Low/Medium/High risk flow and the new binary vulnerability classifier represent different tasks and should not be conflated.
- The current metric-based Random Forest baseline was initially trained on only a small hard-coded sample set; reliable performance claims require the planned held-out evaluation.
- The new dataset-based model still needs feature engineering, baseline comparison, cross-validation, held-out test evaluation, and API integration.

Planned improvements:

- Improve language-aware code feature extraction.
- Train and compare baseline ML classifiers for C vulnerability detection.
- Evaluate with accuracy, per-class precision/recall/F1, macro F1, and a confusion matrix.
- Add automated backend tests.
- Add streaming responses for LLM reviews.
- Expand and improve the RAG knowledge base.
- Improve API rate limiting, logging, CI, and containerization.

---

## Security

- Keep API keys in environment variables; never commit `.env` files or credentials.
- Do not include private or sensitive source code in public benchmark datasets or reports.
- Review third-party dataset licensing conditions before sharing dataset-derived content.

---

## License

Add the repository's project license here if one is selected. The CodeXGLUE dataset has its own separate terms; see the dataset card before using or redistributing it.
