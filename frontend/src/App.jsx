
import { useEffect, useState } from "react";
import "./App.css";

function App() {
  const sampleCode = `int maxProfit(vector<int>& prices) {
    int profit = 0;

    for(int i = 0; i < prices.size(); i++) {
        for(int j = i + 1; j < prices.size(); j++) {
            if(prices[j] > prices[i]) {
                profit = max(profit, prices[j] - prices[i]);
            }
        }
    }

    return profit;
}`;

  const [code, setCode] = useState("");
  const [language, setLanguage] = useState("cpp");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [history, setHistory] = useState([]);
  const [streamError, setStreamError] = useState("");

  useEffect(() => {
    const savedHistory = localStorage.getItem("codementor-history");

    if (savedHistory) {
      try {
        const parsedHistory = JSON.parse(savedHistory);
        setHistory(Array.isArray(parsedHistory) ? parsedHistory : []);
      } catch {
        localStorage.removeItem("codementor-history");
      }
    }
  }, []);

  useEffect(() => {
    localStorage.setItem("codementor-history", JSON.stringify(history));
  }, [history]);

  const getRiskClass = (risk) => {
    if (risk === "High") return "risk-high";
    if (risk === "Medium") return "risk-medium";
    return "risk-low";
  };

  const getSecurityConfidence = () => {
    if (
      result?.security_vulnerability?.supported &&
      result.security_vulnerability.status === "completed"
    ) {
      return `${result.security_vulnerability.confidence}%`;
    }

    return "N/A";
  };

  const getSecurityPrediction = () => {
    if (
      result?.security_vulnerability?.supported &&
      result.security_vulnerability.status === "completed"
    ) {
      return result.security_vulnerability.prediction;
    }

    return "Not Available";
  };

  const analyzeCode = async () => {
    if (code.trim() === "") {
      alert("Please paste some code first");
      return;
    }

    if (loading) return;

    let reviewText = "";
    let analysisReceived = false;
    let reviewTerminalReceived = false;
    let streamDoneReceived = false;
    let reader = null;

    try {
      setLoading(true);
      setResult(null);
      setStreamError("");

      const response = await fetch(
        "http://127.0.0.1:8000/api/analyze/stream",
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            code,
            language,
          }),
        }
      );

      if (!response.ok) {
        let errorMessage = "Analysis request failed.";

        try {
          const errorData = await response.json();
          errorMessage = errorData.detail || errorMessage;
        } catch {
          errorMessage = `Server returned status ${response.status}.`;
        }

        throw new Error(errorMessage);
      }

      if (!response.body) {
        throw new Error("Streaming response is not supported by this browser.");
      }

      reader = response.body.getReader();

      const decoder = new TextDecoder();
      let buffer = "";

      const processEvent = (block) => {
        const dataLines = block
          .split(/\r?\n/)
          .filter((line) => line.startsWith("data: "))
          .map((line) => line.slice(6));

        if (dataLines.length === 0) return;

        let event;

        try {
          event = JSON.parse(dataLines.join("\n"));
        } catch {
          throw new Error("The server returned an invalid streaming event.");
        }

        if (event.type === "analysis") {
          const analysisData = event.analysis;

          if (!analysisData) {
            throw new Error("The server returned an empty analysis result.");
          }

          analysisReceived = true;

          const normalizedAnalysis = {
            ...analysisData,
            llm_review: {
              enabled: true,
              review: "",
              model_used: null,
              ...analysisData.llm_review,
            },
          };

          setResult(normalizedAnalysis);

          const newHistoryItem = {
            language,
            risk: normalizedAnalysis.ml_bug_risk.risk_level,
            complexity: normalizedAnalysis.time_complexity.complexity,
            lines: normalizedAnalysis.features.non_empty_lines,
          };

          setHistory((prev) => [newHistoryItem, ...prev].slice(0, 5));
        }

        if (event.type === "token") {
          if (!analysisReceived) {
            throw new Error("Received review text before the analysis result.");
          }

          reviewText += event.text || "";

          setResult((prev) => {
            if (!prev) return prev;

            return {
              ...prev,
              llm_review: {
                ...prev.llm_review,
                enabled: true,
                review: reviewText,
              },
            };
          });
        }

        if (event.type === "review_complete") {
          if (!analysisReceived) {
            throw new Error("Review completed without an analysis result.");
          }

          reviewTerminalReceived = true;

          setResult((prev) => {
            if (!prev) return prev;

            return {
              ...prev,
              llm_review: {
                ...prev.llm_review,
                enabled: true,
                review: reviewText,
                model_used: event.model_used || null,
                message: "",
              },
            };
          });
        }

        if (event.type === "review_error") {
          reviewTerminalReceived = true;

          const message =
            event.message || "Gemini review could not be generated.";

          setResult((prev) => {
            if (!prev) return prev;

            return {
              ...prev,
              llm_review: {
                ...prev.llm_review,
                enabled: false,
                review: reviewText,
                message,
              },
            };
          });
        }

        if (event.type === "done") {
          if (!analysisReceived) {
            throw new Error("The stream ended without an analysis result.");
          }

          if (!reviewTerminalReceived) {
            throw new Error("The stream ended before the AI review completed.");
          }

          streamDoneReceived = true;
        }
      };

      while (!streamDoneReceived) {
        const { value, done } = await reader.read();

        if (done) {
          break;
        }

        buffer += decoder.decode(value, { stream: true });

        const blocks = buffer.split(/\r?\n\r?\n/);
        buffer = blocks.pop() || "";

        for (const block of blocks) {
          processEvent(block);

          if (streamDoneReceived) break;
        }
      }

      buffer += decoder.decode();

      if (buffer.trim()) {
        processEvent(buffer);
      }

      if (!analysisReceived) {
        throw new Error("The server did not return an analysis result.");
      }

      if (!streamDoneReceived) {
        throw new Error("The connection closed before the stream completed.");
      }
    } catch (error) {
      console.error("Analysis error:", error);

      const errorMessage = error.message || "Something went wrong.";

      setStreamError(errorMessage);

      if (analysisReceived) {
        setResult((prev) => {
          if (!prev) return prev;

          return {
            ...prev,
            llm_review: {
              ...prev.llm_review,
              enabled: false,
              review: reviewText,
              message: `Review interrupted: ${errorMessage}`,
            },
          };
        });
      } else {
        alert(
          "Something went wrong. Make sure the backend is running and try again."
        );
      }
    } finally {
      if (reader) {
        if (!streamDoneReceived) {
          try {
            await reader.cancel();
          } catch {
          }
        }

        try {
          reader.releaseLock();
        } catch {
        }
      }

      setLoading(false);
    }
  };

  const clearAll = () => {
    if (loading) return;

    setCode("");
    setResult(null);
    setStreamError("");
  };

  const loadSampleCode = () => {
    if (loading) return;

    setCode(sampleCode);
    setResult(null);
    setStreamError("");
  };

  const clearHistory = () => {
    setHistory([]);
    localStorage.removeItem("codementor-history");
  };

  const downloadReport = () => {
    if (!result) {
      alert("No report available. Analyze code first.");
      return;
    }

    const report = `
CodeMentor AI - Code Review Report
==================================

Language: ${language}

Risk Level: ${result.ml_bug_risk.risk_level}
Assessment Type: ${result.ml_bug_risk.assessment_type || "Not Available"}
Security Model Confidence: ${getSecurityConfidence()}
Security Model Prediction: ${getSecurityPrediction()}
Rule Score: ${result.ml_bug_risk.risk_score ?? "Not Available"}

Time Complexity: ${result.time_complexity.complexity}
Reason: ${result.time_complexity.reason}

Code Features:
--------------
Total Lines: ${result.features.total_lines}
Non-empty Lines: ${result.features.non_empty_lines}
Loops: ${result.features.loops}
Conditions: ${result.features.conditions}
Nested Loop: ${result.features.nested_loop ? "Yes" : "No"}
Uses Sort: ${result.features.uses_sort ? "Yes" : "No"}
Binary Search Pattern: ${
      result.features.binary_search_pattern ? "Yes" : "No"
    }

Feedback:
---------
${result.feedback.map((item, index) => `${index + 1}. ${item}`).join("\n")}

Retrieved Knowledge Base Context (RAG):
--------------------------------------
${
  result.rag_context && result.rag_context.length > 0
    ? result.rag_context
        .map(
          (item, index) =>
            `${index + 1}. [${item.title}] (Category: ${item.category}):\n   - Rule: ${
              item.pattern_description || item.rule || ""
            }\n   - Recommendation: ${item.recommendation}`
        )
        .join("\n\n")
    : "No RAG context retrieved."
}

AI Code Review:
---------------
${
  result.llm_review.review ||
  result.llm_review.message ||
  "Review not available."
}

Submitted Code:
---------------
${code}
`;

    const blob = new Blob([report], { type: "text/plain" });
    const url = URL.createObjectURL(blob);

    const link = document.createElement("a");
    link.href = url;
    link.download = "codementor-ai-report.txt";
    link.click();

    URL.revokeObjectURL(url);
  };

  return (
    <div className="app">
      <header className="hero">
        <div className="badge">ML + AI + LLM Project</div>
        <h1>CodeMentor AI</h1>
        <p>
          Analyze code quality, predict bug risk using ML, and generate AI code
          reviews using Gemini.
        </p>
      </header>

      <main className="container">
        <section className="left-box">
          <div className="top-row">
            <div>
              <h2>Paste Your Code</h2>
              <p className="small-text">
                Supports C++, Python, JavaScript and Java
              </p>
            </div>

            <select
              value={language}
              disabled={loading}
              onChange={(e) => setLanguage(e.target.value)}
            >
              <option value="cpp">C++</option>
              <option value="python">Python</option>
              <option value="javascript">JavaScript</option>
              <option value="java">Java</option>
            </select>
          </div>

          <textarea
            placeholder="Paste your code here..."
            value={code}
            disabled={loading}
            onChange={(e) => setCode(e.target.value)}
          ></textarea>

          <div className="button-row">
            <button
              className="primary-btn"
              onClick={analyzeCode}
              disabled={loading}
            >
              {loading ? "Analyzing..." : "Analyze Code"}
            </button>

            <button
              className="secondary-btn"
              onClick={loadSampleCode}
              disabled={loading}
            >
              Sample Code
            </button>

            <button
              className="danger-btn"
              onClick={clearAll}
              disabled={loading}
            >
              Clear
            </button>
          </div>

          {history.length > 0 && (
            <div className="history-box">
              <div className="history-header">
                <h3>Recent Analyses</h3>

                <button className="clear-history-btn" onClick={clearHistory}>
                  Clear History
                </button>
              </div>

              {history.map((item, index) => (
                <div className="history-item" key={index}>
                  <span>{item.language.toUpperCase()}</span>
                  <span>{item.risk} Risk</span>
                  <span>{item.complexity}</span>
                  <span>{item.lines} lines</span>
                </div>
              ))}
            </div>
          )}
        </section>

        <section className="right-box">
          <div className="result-header">
            <h2>Analysis Result</h2>
            {loading && <span className="loader">AI is reviewing...</span>}
          </div>

          {!result && !loading && (
            <div className="empty-box">
              <h3>No analysis yet</h3>
              <p>Paste your code and click Analyze Code to get results.</p>
            </div>
          )}

          {loading && !result && (
            <div className="loading-box">
              <div className="spinner"></div>
              <p>Running ML risk prediction and retrieving knowledge...</p>
            </div>
          )}

          {streamError && (
            <div className="section">
              <p>{streamError}</p>
            </div>
          )}

          {result && (
            <>
              <button className="download-btn" onClick={downloadReport}>
                Download AI Review Report
              </button>

              <div className="cards">
                <div
                  className={`card ${getRiskClass(
                    result.ml_bug_risk.risk_level
                  )}`}
                >
                  <h3>Risk Level</h3>
                  <p>{result.ml_bug_risk.risk_level}</p>
                </div>

                <div className="card">
                  <h3>Security Model Confidence</h3>
                  <p>{getSecurityConfidence()}</p>
                </div>

                <div className="card">
                  <h3>Time Complexity</h3>
                  <p>{result.time_complexity.complexity}</p>
                </div>

                <div className="card">
                  <h3>Rule Score</h3>
                  <p>{result.ml_bug_risk.risk_score ?? "N/A"}</p>
                </div>
              </div>

              <div className="section">
                <h3>Time Complexity Reason</h3>
                <p>{result.time_complexity.reason}</p>
              </div>

              <div className="section">
                <h3>Code Features</h3>
                <div className="feature-grid">
                  <span>Total Lines: {result.features.total_lines}</span>
                  <span>
                    Non-empty Lines: {result.features.non_empty_lines}
                  </span>
                  <span>Loops: {result.features.loops}</span>
                  <span>Conditions: {result.features.conditions}</span>
                  <span>
                    Nested Loop: {result.features.nested_loop ? "Yes" : "No"}
                  </span>
                  <span>
                    Uses Sort: {result.features.uses_sort ? "Yes" : "No"}
                  </span>
                  <span>
                    Binary Search Pattern:{" "}
                    {result.features.binary_search_pattern ? "Yes" : "No"}
                  </span>
                  <span>
                    Security Model Prediction: {getSecurityPrediction()}
                  </span>
                </div>
              </div>

              <div className="section">
                <h3>Feedback</h3>
                <ul>
                  {result.feedback.map((item, index) => (
                    <li key={index}>{item}</li>
                  ))}
                </ul>
              </div>

              {result.rag_context && result.rag_context.length > 0 && (
                <div className="section rag-section">
                  <div className="rag-header">
                    <h3>Retrieved Reference Knowledge (RAG)</h3>
                    <span className="rag-badge">Vector DB Grounded</span>
                  </div>

                  <div className="rag-cards">
                    {result.rag_context.map((item, index) => (
                      <div className="rag-card" key={index}>
                        <div className="rag-card-top">
                          <span className="rag-card-title">{item.title}</span>
                          <span className="rag-card-category">
                            {item.category}
                          </span>
                        </div>

                        <p className="rag-card-desc">
                          {item.pattern_description || item.rule}
                        </p>

                        {item.recommendation && (
                          <div className="rag-card-rec">
                            <strong>Recommendation:</strong>{" "}
                            {item.recommendation}
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                </div>
              )}

              <div className="section ai-review">
                <h3>AI Code Review</h3>

                {result.llm_review.review && (
                  <pre>{result.llm_review.review}</pre>
                )}

                {loading && result.llm_review.enabled && (
                  <p className="small-text">Gemini is generating the review...</p>
                )}

                {!loading && result.llm_review.enabled && (
                  <p className="small-text">
                    Review completed
                    {result.llm_review.model_used
                      ? ` using ${result.llm_review.model_used}`
                      : "."}
                  </p>
                )}

                {!result.llm_review.enabled && (
                  <p>
                    {result.llm_review.message ||
                      "AI review is currently unavailable."}
                  </p>
                )}
              </div>
            </>
          )}
        </section>
      </main>
    </div>
  );
}

export default App;
