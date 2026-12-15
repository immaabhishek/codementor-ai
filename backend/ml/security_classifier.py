
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ml.feature_extractor import FEATURE_NAMES, extract_c_features


MODEL_PATH = (
    Path(__file__).resolve().parent
    / "artifacts"
    / "code_vulnerability_classifier_tuned_v4.joblib"
)

DIAGNOSTIC_FEATURES = {
    "syntax_error_count",
    "has_syntax_error",
}

_artifact = None


def load_security_model():
    global _artifact

    if _artifact is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Security model not found: {MODEL_PATH}"
            )

        artifact = joblib.load(MODEL_PATH)

        expected_features = artifact["feature_names"]
        actual_features = [
            name
            for name in FEATURE_NAMES
            if name not in DIAGNOSTIC_FEATURES
        ]

        if expected_features != actual_features:
            raise ValueError(
                "Model and feature extractor feature order mismatch."
            )

        model = artifact["model"]

        if model.n_features_in_ != len(expected_features):
            raise ValueError(
                "Model feature count does not match artifact metadata."
            )

        if artifact.get("evaluation_version") != "v4":
            raise ValueError("Expected a V4 model artifact.")

        threshold = artifact.get("threshold")

        if not isinstance(threshold, (int, float)) or not 0 < threshold < 1:
            raise ValueError("Invalid classification threshold in model artifact.")

        if not np.array_equal(model.classes_, np.array([0, 1])):
            raise ValueError("Model classes must be [0, 1].")

        _artifact = artifact

    return _artifact


def predict_security_vulnerability(code: str, language: str):
    if language.strip().lower() != "c":
        return {
            "supported": False,
            "status": "not_supported",
            "message": "Security vulnerability prediction currently supports C only."
        }

    features = extract_c_features(code)
    artifact = load_security_model()

    feature_names = artifact["feature_names"]

    input_data = pd.DataFrame(
        [[features[name] for name in feature_names]],
        columns=feature_names
    )

    model = artifact["model"]
    probabilities = model.predict_proba(input_data)[0]

    vulnerable_probability = float(probabilities[1])
    threshold = float(artifact["threshold"])

    prediction = int(vulnerable_probability >= threshold)
    confidence = (
        vulnerable_probability
        if prediction == 1
        else 1 - vulnerable_probability
    ) * 100

    label = artifact["label_mapping"][prediction]

    return {
        "supported": True,
        "status": "completed",
        "prediction": label,
        "confidence": round(confidence, 2),
        "model": artifact["model_name"],
        "threshold": threshold,
        "diagnostics": {
            "syntax_error_count": features["syntax_error_count"],
            "has_syntax_error": bool(features["has_syntax_error"])
        }
    }
