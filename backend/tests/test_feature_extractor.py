
import pytest

import ml.feature_extractor as feature_extractor

from ml.feature_extractor import (
    FEATURE_NAMES,
    extract_c_features
)


def test_feature_extractor_returns_complete_feature_schema():
    features = extract_c_features(
        "int main() {\n    return 0;\n}"
    )

    assert set(features.keys()) == set(FEATURE_NAMES)
    assert all(isinstance(value, int) for value in features.values())


def test_feature_extractor_counts_lines():
    code = "\nint main() {\n\n    return 0;\n}\n"

    features = extract_c_features(code)

    assert features["total_lines"] == 5
    assert features["non_empty_lines"] == 3


def test_feature_extractor_detects_functions_and_parameters():
    code = """
int add(int first, int second) {
    int result = first + second;
    return result;
}
"""

    features = extract_c_features(code)

    assert features["function_count"] == 1
    assert features["parameter_count"] == 2
    assert features["declaration_count"] >= 1
    assert features["return_count"] == 1


def test_feature_extractor_detects_loop_types():
    code = """
void process(int n) {
    for (int i = 0; i < n; i++) {
        n--;
    }

    while (n > 0) {
        n--;
    }

    do {
        n++;
    } while (n < 10);
}
"""

    features = extract_c_features(code)

    assert features["loop_count"] == 3
    assert features["for_loop_count"] == 1
    assert features["while_loop_count"] == 1
    assert features["do_while_loop_count"] == 1


def test_feature_extractor_detects_control_nesting():
    code = """
void process(int n) {
    if (n > 0) {
        for (int i = 0; i < n; i++) {
            while (n > 1) {
                n--;
            }
        }
    }
}
"""

    features = extract_c_features(code)

    assert features["if_count"] == 1
    assert features["max_control_nesting_depth"] == 3


def test_feature_extractor_detects_switch_and_ternary():
    code = """
int choose(int a, int b) {
    int result = a > b ? a : b;

    switch (result) {
        case 0:
            break;
        case 1:
            result++;
            break;
        default:
            result--;
    }

    return result;
}
"""

    features = extract_c_features(code)

    assert features["switch_count"] == 1
    assert features["case_count"] == 3
    assert features["ternary_count"] == 1
    assert features["break_count"] == 2


def test_feature_extractor_detects_function_calls_and_apis():
    code = """
void process(char *buffer, const char *input, int n) {
    gets(buffer);
    strcpy(buffer, input);
    scanf("%d", &n);
    memcpy(buffer, input, n);
    malloc(n);
    free(buffer);
    printf("%s", buffer);
}
"""

    features = extract_c_features(code)

    assert features["function_call_count"] == 7
    assert features["unique_function_call_count"] == 7
    assert features["unsafe_string_api_call_count"] == 2
    assert features["input_api_call_count"] == 2
    assert features["memory_copy_api_call_count"] == 2
    assert features["allocation_call_count"] == 1
    assert features["deallocation_call_count"] == 1
    assert features["format_api_call_count"] == 1


def test_feature_extractor_counts_unique_function_calls():
    code = """
void process() {
    calculate();
    calculate();
    print_result();
}
"""

    features = extract_c_features(code)

    assert features["function_call_count"] == 3
    assert features["unique_function_call_count"] == 2


def test_feature_extractor_detects_arrays_and_pointers():
    code = """
struct Item {
    int value;
};

void process(struct Item *item, int *values) {
    int current = *values;
    item->value = current;
    values[0] = current;
}
"""

    features = extract_c_features(code)

    assert features["pointer_declaration_count"] >= 2
    assert features["pointer_dereference_count"] >= 1
    assert features["pointer_member_access_count"] == 1
    assert features["array_access_count"] == 1


def test_feature_extractor_detects_null_checks():
    code = """
void process(int *ptr) {
    if (ptr == NULL) {
        return;
    }

    if (!ptr) {
        return;
    }

    if (ptr != NULL) {
        return;
    }
}
"""

    features = extract_c_features(code)

    assert features["null_check_count"] == 3
    assert features["if_count"] == 3


def test_feature_extractor_detects_operators():
    code = """
void process(int a, int b) {
    int sum;
    int quotient;
    int remainder;

    sum = a + b;
    quotient = a / b;
    remainder = a % b;

    if (a >= b && a != 0) {
        sum++;
        --quotient;
    }
}
"""

    features = extract_c_features(code)

    assert features["assignment_count"] >= 3
    assert features["update_count"] >= 2
    assert features["binary_expression_count"] >= 5
    assert features["comparison_count"] >= 2
    assert features["division_modulo_count"] == 2


def test_feature_extractor_detects_control_flow_statements():
    code = """
void process(int n) {
    while (n > 0) {
        if (n == 1) {
            break;
        }

        if (n == 2) {
            continue;
        }

        goto finish;
    }

finish:
    return;
}
"""

    features = extract_c_features(code)

    assert features["return_count"] == 1
    assert features["break_count"] == 1
    assert features["continue_count"] == 1
    assert features["goto_count"] == 1


def test_feature_extractor_detects_preprocessor_directives():
    code = """
#include <stdio.h>
#define MAX_SIZE 100

int main() {
    return 0;
}
"""

    features = extract_c_features(code)

    assert features["preprocessor_directive_count"] == 3


def test_feature_extractor_detects_syntax_errors():
    code = """
int main( {
    int value = ;
    return value;
}
"""

    features = extract_c_features(code)

    assert features["has_syntax_error"] == 1
    assert features["syntax_error_count"] > 0


def test_feature_extractor_rejects_empty_code():
    with pytest.raises(ValueError, match="Code cannot be empty"):
        extract_c_features("")


def test_feature_extractor_rejects_whitespace_code():
    with pytest.raises(ValueError, match="Code cannot be empty"):
        extract_c_features("   \n   ")


def test_feature_extractor_rejects_non_string_input():
    with pytest.raises(TypeError, match="Code must be a string"):
        extract_c_features(None)


def test_feature_extractor_handles_unicode_input():
    code = """
int main() {
    int value = 10;
    return value;
}
"""

    features = extract_c_features(code)

    assert features["function_count"] == 1
    assert features["has_syntax_error"] == 0


def test_feature_extractor_handles_parser_failure(monkeypatch):
    class FakeParser:
        def parse(self, source_bytes):
            return None

    monkeypatch.setattr(
        feature_extractor,
        "create_c_parser",
        lambda: FakeParser()
    )

    with pytest.raises(
        RuntimeError,
        match="Tree-sitter parsing failed"
    ):
        extract_c_features("int main() {}")
