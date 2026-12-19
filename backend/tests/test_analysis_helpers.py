
import pytest
from pydantic import ValidationError

from main import (
    CodeRequest,
    extract_code_features,
    detect_time_complexity,
    predict_rule_based_risk,
    generate_feedback
)


def test_code_request_normalizes_code_and_language():
    request = CodeRequest(
        code="  int main() { return 0; }  ",
        language="  CPP  "
    )

    assert request.code == "int main() { return 0; }"
    assert request.language == "cpp"


def test_code_request_rejects_empty_code():
    with pytest.raises(ValidationError):
        CodeRequest(code="   ", language="c")


def test_code_request_rejects_large_code():
    with pytest.raises(ValidationError):
        CodeRequest(code="a" * 50001, language="c")


def test_code_request_rejects_empty_language():
    with pytest.raises(ValidationError):
        CodeRequest(code="int main() {}", language=" ")


def test_extract_code_features_detects_nested_loops():
    code = """
int main() {
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            if (arr[i] == arr[j]) {
                return 1;
            }
        }
    }
}
"""

    features = extract_code_features(code)

    assert features["loops"] == 2
    assert features["nested_loop"] == 1
    assert features["conditions"] == 1


def test_extract_code_features_detects_input_and_sort():
    code = """
scanf("%d", &n);
sort(arr.begin(), arr.end());
"""

    features = extract_code_features(code)

    assert features["uses_input"] == 1
    assert features["uses_sort"] == 1


@pytest.mark.parametrize(
    "features, expected",
    [
        (
            {
                "loops": 0,
                "nested_loop": 0,
                "uses_sort": 0,
                "binary_search_pattern": 0,
                "uses_input": 0
            },
            "O(1)"
        ),
        (
            {
                "loops": 1,
                "nested_loop": 0,
                "uses_sort": 0,
                "binary_search_pattern": 0,
                "uses_input": 0
            },
            "O(n)"
        ),
        (
            {
                "loops": 2,
                "nested_loop": 1,
                "uses_sort": 0,
                "binary_search_pattern": 0,
                "uses_input": 0
            },
            "O(n^2)"
        ),
        (
            {
                "loops": 1,
                "nested_loop": 0,
                "uses_sort": 0,
                "binary_search_pattern": 1,
                "uses_input": 0
            },
            "O(log n)"
        ),
        (
            {
                "loops": 0,
                "nested_loop": 0,
                "uses_sort": 1,
                "binary_search_pattern": 0,
                "uses_input": 0
            },
            "O(n log n)"
        ),
        (
            {
                "loops": 0,
                "nested_loop": 0,
                "uses_sort": 0,
                "binary_search_pattern": 0,
                "uses_input": 1
            },
            "Input-dependent"
        )
    ]
)
def test_detect_time_complexity(features, expected):
    result = detect_time_complexity(features)

    assert result["complexity"] == expected
    assert result["reason"]


def test_rule_based_risk_detects_unsafe_c_function():
    result = predict_rule_based_risk(
        "void test() { gets(buffer); }",
        "c"
    )

    assert result["risk_level"] == "High"
    assert result["risk_score"] == 4
    assert len(result["risk_factors"]) > 0


def test_rule_based_risk_detects_python_eval():
    result = predict_rule_based_risk(
        "result = eval(user_input)",
        "python"
    )

    assert result["risk_level"] == "High"
    assert result["risk_score"] == 4


def test_rule_based_risk_ignores_language_specific_pattern():
    result = predict_rule_based_risk(
        "gets(buffer);",
        "python"
    )

    assert result["risk_level"] == "Low"
    assert result["risk_score"] == 0


def test_generate_feedback_returns_default_message():
    features = extract_code_features("int main() {}")

    ml_risk = {
        "risk_level": "Low",
        "risk_factors": []
    }

    feedback = generate_feedback(features, ml_risk)

    assert feedback == [
        "Code looks simple and clean at basic level."
    ]
