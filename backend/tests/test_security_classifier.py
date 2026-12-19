import numpy as np
import pytest

from ml import security_classifier
from ml.feature_extractor import FEATURE_NAMES


class FakeModel:
    def __init__(self, probabilities):
        self.probabilities = probabilities
        self.received_columns = []

    def predict_proba(self, input_data):
        self.received_columns = list(input_data.columns)
        return np.array([self.probabilities])


def create_test_artifact(probabilities):
    expected_features = [
        name
        for name in FEATURE_NAMES
        if name not in security_classifier.DIAGNOSTIC_FEATURES
    ]

    model = FakeModel(probabilities)

    artifact = {
        "feature_names": expected_features,
        "model": model,
        "threshold": 0.48,
        "label_mapping": {
            0: "Safe",
            1: "Vulnerable"
        },
        "model_name": "test-v4-model"
    }

    return artifact, model


def create_loader_artifact(
    feature_names=None,
    feature_count=None,
    evaluation_version="v4",
    threshold=0.48,
    classes=None
):
    expected_features = [
        name
        for name in FEATURE_NAMES
        if name not in security_classifier.DIAGNOSTIC_FEATURES
    ]

    if feature_names is None:
        feature_names = expected_features

    if feature_count is None:
        feature_count = len(feature_names)

    if classes is None:
        classes = [0, 1]

    model = type(
        "TestModel",
        (),
        {
            "n_features_in_": feature_count,
            "classes_": np.array(classes)
        }
    )()

    return {
        "feature_names": feature_names,
        "model": model,
        "evaluation_version": evaluation_version,
        "threshold": threshold,
        "label_mapping": {
            0: "Safe",
            1: "Vulnerable"
        },
        "model_name": "test-v4-model"
    }


def prepare_model_loader(monkeypatch, tmp_path, artifact):
    model_path = tmp_path / "test_model.joblib"
    model_path.write_bytes(b"test")

    monkeypatch.setattr(
        security_classifier,
        "MODEL_PATH",
        model_path
    )

    monkeypatch.setattr(
        security_classifier.joblib,
        "load",
        lambda path: artifact
    )

    monkeypatch.setattr(
        security_classifier,
        "_artifact",
        None
    )


def test_non_c_language_is_not_supported(monkeypatch):
    def unexpected_model_load():
        pytest.fail("Model should not load for unsupported languages.")

    monkeypatch.setattr(
        security_classifier,
        "load_security_model",
        unexpected_model_load
    )

    result = security_classifier.predict_security_vulnerability(
        "print('hello')",
        "python"
    )

    assert result["supported"] is False
    assert result["status"] == "not_supported"


def test_vulnerable_prediction_above_threshold(monkeypatch):
    artifact, model = create_test_artifact([0.15, 0.85])

    features = {
        name: 0
        for name in FEATURE_NAMES
    }
    features["syntax_error_count"] = 2
    features["has_syntax_error"] = 1

    monkeypatch.setattr(
        security_classifier,
        "extract_c_features",
        lambda code: features
    )

    monkeypatch.setattr(
        security_classifier,
        "load_security_model",
        lambda: artifact
    )

    result = security_classifier.predict_security_vulnerability(
        "int main() { return 0; }",
        "c"
    )

    assert result["supported"] is True
    assert result["status"] == "completed"
    assert result["prediction"] == "Vulnerable"
    assert result["confidence"] == 85.0
    assert result["threshold"] == 0.48
    assert result["model"] == "test-v4-model"
    assert model.received_columns == artifact["feature_names"]
    assert result["diagnostics"]["syntax_error_count"] == 2
    assert result["diagnostics"]["has_syntax_error"] is True


def test_safe_prediction_below_threshold(monkeypatch):
    artifact, _ = create_test_artifact([0.80, 0.20])

    features = {
        name: 0
        for name in FEATURE_NAMES
    }

    monkeypatch.setattr(
        security_classifier,
        "extract_c_features",
        lambda code: features
    )

    monkeypatch.setattr(
        security_classifier,
        "load_security_model",
        lambda: artifact
    )

    result = security_classifier.predict_security_vulnerability(
        "int main() { return 0; }",
        "c"
    )

    assert result["prediction"] == "Safe"
    assert result["confidence"] == 80.0


def test_prediction_at_threshold_is_vulnerable(monkeypatch):
    artifact, _ = create_test_artifact([0.52, 0.48])

    features = {
        name: 0
        for name in FEATURE_NAMES
    }

    monkeypatch.setattr(
        security_classifier,
        "extract_c_features",
        lambda code: features
    )

    monkeypatch.setattr(
        security_classifier,
        "load_security_model",
        lambda: artifact
    )

    result = security_classifier.predict_security_vulnerability(
        "int main() { return 0; }",
        "c"
    )

    assert result["prediction"] == "Vulnerable"
    assert result["confidence"] == 48.0


def test_load_security_model_success(monkeypatch, tmp_path):
    artifact = create_loader_artifact()

    prepare_model_loader(monkeypatch, tmp_path, artifact)

    result = security_classifier.load_security_model()

    assert result is artifact
    assert security_classifier._artifact is artifact


def test_load_security_model_rejects_missing_artifact(
    monkeypatch,
    tmp_path
):
    monkeypatch.setattr(
        security_classifier,
        "MODEL_PATH",
        tmp_path / "missing_model.joblib"
    )

    monkeypatch.setattr(
        security_classifier,
        "_artifact",
        None
    )

    with pytest.raises(FileNotFoundError, match="Security model not found"):
        security_classifier.load_security_model()


def test_load_security_model_rejects_feature_order_mismatch(
    monkeypatch,
    tmp_path
):
    artifact = create_loader_artifact(
        feature_names=["unexpected_feature"]
    )

    prepare_model_loader(monkeypatch, tmp_path, artifact)

    with pytest.raises(
        ValueError,
        match="feature order mismatch"
    ):
        security_classifier.load_security_model()


def test_load_security_model_rejects_feature_count_mismatch(
    monkeypatch,
    tmp_path
):
    artifact = create_loader_artifact(
        feature_count=len(FEATURE_NAMES) + 10
    )

    prepare_model_loader(monkeypatch, tmp_path, artifact)

    with pytest.raises(
        ValueError,
        match="feature count does not match"
    ):
        security_classifier.load_security_model()


def test_load_security_model_rejects_wrong_evaluation_version(
    monkeypatch,
    tmp_path
):
    artifact = create_loader_artifact(
        evaluation_version="v3"
    )

    prepare_model_loader(monkeypatch, tmp_path, artifact)

    with pytest.raises(ValueError, match="Expected a V4"):
        security_classifier.load_security_model()


@pytest.mark.parametrize(
    "threshold",
    [0, 1, -0.1, 1.1, "0.48", None]
)
def test_load_security_model_rejects_invalid_threshold(
    monkeypatch,
    tmp_path,
    threshold
):
    artifact = create_loader_artifact(
        threshold=threshold
    )

    prepare_model_loader(monkeypatch, tmp_path, artifact)

    with pytest.raises(
        ValueError,
        match="Invalid classification threshold"
    ):
        security_classifier.load_security_model()


def test_load_security_model_rejects_wrong_classes(
    monkeypatch,
    tmp_path
):
    artifact = create_loader_artifact(
        classes=[0, 2]
    )

    prepare_model_loader(monkeypatch, tmp_path, artifact)

    with pytest.raises(
        ValueError,
        match="Model classes must be"
    ):
        security_classifier.load_security_model()
