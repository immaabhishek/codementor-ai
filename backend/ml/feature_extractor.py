
from typing import Dict
import re

import tree_sitter_c
from tree_sitter import Language, Parser


def create_c_parser() -> Parser:
    return Parser(Language(tree_sitter_c.language()))


FEATURE_NAMES = [
    "total_lines",
    "non_empty_lines",
    "function_count",
    "parameter_count",
    "declaration_count",
    "loop_count",
    "for_loop_count",
    "while_loop_count",
    "do_while_loop_count",
    "if_count",
    "switch_count",
    "ternary_count",
    "case_count",
    "max_control_nesting_depth",
    "function_call_count",
    "unique_function_call_count",
    "array_access_count",
    "pointer_dereference_count",
    "pointer_member_access_count",
    "pointer_declaration_count",
    "assignment_count",
    "update_count",
    "binary_expression_count",
    "unary_expression_count",
    "return_count",
    "break_count",
    "continue_count",
    "goto_count",
    "preprocessor_directive_count",
    "syntax_error_count",
    "has_syntax_error",
    "unsafe_string_api_call_count",
    "input_api_call_count",
    "memory_copy_api_call_count",
    "allocation_call_count",
    "deallocation_call_count",
    "format_api_call_count",
    "null_check_count",
    "comparison_count",
    "division_modulo_count",
    "sizeof_count",
    "cast_expression_count",
]


LOOP_TYPES = {
    "for_statement",
    "while_statement",
    "do_statement",
}

CONTROL_TYPES = {
    "if_statement",
    "switch_statement",
    "for_statement",
    "while_statement",
    "do_statement",
    "conditional_expression",
}

UNSAFE_STRING_APIS = {
    "gets",
    "strcpy",
    "strcat",
    "sprintf",
    "vsprintf",
}

INPUT_APIS = {
    "scanf",
    "fscanf",
    "sscanf",
    "gets",
    "fgets",
    "fread",
    "read",
    "recv",
    "recvfrom",
}

MEMORY_COPY_APIS = {
    "memcpy",
    "memmove",
    "strcpy",
    "strncpy",
    "strcat",
    "strncat",
    "bcopy",
}

ALLOCATION_APIS = {
    "malloc",
    "calloc",
    "realloc",
    "aligned_alloc",
}

DEALLOCATION_APIS = {
    "free",
}

FORMAT_APIS = {
    "printf",
    "fprintf",
    "sprintf",
    "snprintf",
    "vprintf",
    "vfprintf",
    "vsprintf",
    "vsnprintf",
}

COMPARISON_OPERATORS = {
    "==",
    "!=",
    "<",
    ">",
    "<=",
    ">=",
}


def get_node_text(node, source_bytes: bytes) -> str:
    return source_bytes[
        node.start_byte:node.end_byte
    ].decode("utf-8", errors="replace")


def has_operator(node, operator: str, source_bytes: bytes) -> bool:
    expected = operator.encode("utf-8")

    return any(
        source_bytes[child.start_byte:child.end_byte] == expected
        for child in node.children
    )


def extract_function_name(call_node, source_bytes: bytes):
    function_node = call_node.child_by_field_name("function")

    if function_node is None:
        return None

    function_text = get_node_text(
        function_node,
        source_bytes
    )

    identifiers = re.findall(
        r"[A-Za-z_][A-Za-z0-9_]*",
        function_text
    )

    return identifiers[-1] if identifiers else None


def is_null_check(condition_text: str) -> bool:
    has_null_literal = bool(
        re.search(r"\b(NULL|nullptr)\b", condition_text)
    )

    has_null_comparison = bool(
        re.search(r"==|!=", condition_text)
    )

    has_negated_identifier = bool(
        re.search(r"!\s*\(*\s*[A-Za-z_][A-Za-z0-9_]*", condition_text)
    )

    return (
        has_null_literal and has_null_comparison
    ) or has_negated_identifier


def extract_c_features(code: str) -> Dict[str, int]:

    if not isinstance(code, str):
        raise TypeError("Code must be a string.")

    if not code.strip():
        raise ValueError("Code cannot be empty.")

    source_bytes = code.encode(
        "utf-8",
        errors="replace"
    )

    tree = create_c_parser().parse(source_bytes)

    if tree is None:
        raise RuntimeError("Tree-sitter parsing failed.")

    root = tree.root_node

    features = {
        name: 0
        for name in FEATURE_NAMES
    }

    lines = code.splitlines()

    features["total_lines"] = len(lines)

    features["non_empty_lines"] = sum(
        1 for line in lines if line.strip()
    )

    unique_function_names = set()

    max_control_depth = 0

    stack = [(root, 0)]

    while stack:

        node, parent_depth = stack.pop()

        node_type = node.type

        current_depth = parent_depth

        if node_type in CONTROL_TYPES:

            current_depth += 1

            max_control_depth = max(
                max_control_depth,
                current_depth
            )

        if node_type == "function_definition":
            features["function_count"] += 1

        elif node_type == "parameter_declaration":
            features["parameter_count"] += 1

        elif node_type == "declaration":
            features["declaration_count"] += 1

        elif node_type == "pointer_declarator":
            features["pointer_declaration_count"] += 1

        if node_type in LOOP_TYPES:
            features["loop_count"] += 1

        if node_type == "for_statement":
            features["for_loop_count"] += 1

        elif node_type == "while_statement":
            features["while_loop_count"] += 1

        elif node_type == "do_statement":
            features["do_while_loop_count"] += 1

        if node_type == "if_statement":
            features["if_count"] += 1

            condition = node.child_by_field_name("condition")

            if condition is not None:

                condition_text = get_node_text(
                    condition,
                    source_bytes
                )

                if is_null_check(condition_text):
                    features["null_check_count"] += 1

        elif node_type == "switch_statement":
            features["switch_count"] += 1

        elif node_type == "conditional_expression":
            features["ternary_count"] += 1

        elif node_type == "case_statement":
            features["case_count"] += 1

        if node_type == "call_expression":

            features["function_call_count"] += 1

            function_name = extract_function_name(
                node,
                source_bytes
            )

            if function_name:

                unique_function_names.add(function_name)

                if function_name in UNSAFE_STRING_APIS:
                    features["unsafe_string_api_call_count"] += 1

                if function_name in INPUT_APIS:
                    features["input_api_call_count"] += 1

                if function_name in MEMORY_COPY_APIS:
                    features["memory_copy_api_call_count"] += 1

                if function_name in ALLOCATION_APIS:
                    features["allocation_call_count"] += 1

                if function_name in DEALLOCATION_APIS:
                    features["deallocation_call_count"] += 1

                if function_name in FORMAT_APIS:
                    features["format_api_call_count"] += 1

        if node_type == "subscript_expression":
            features["array_access_count"] += 1

        if node_type == "pointer_expression":

            if has_operator(node, "*", source_bytes):
                features["pointer_dereference_count"] += 1

        if node_type == "field_expression":

            if has_operator(node, "->", source_bytes):
                features["pointer_member_access_count"] += 1

        if node_type == "assignment_expression":
            features["assignment_count"] += 1

        elif node_type == "update_expression":
            features["update_count"] += 1

        elif node_type == "binary_expression":

            features["binary_expression_count"] += 1

            if any(
                has_operator(node, operator, source_bytes)
                for operator in COMPARISON_OPERATORS
            ):
                features["comparison_count"] += 1

            if (
                has_operator(node, "/", source_bytes)
                or has_operator(node, "%", source_bytes)
            ):
                features["division_modulo_count"] += 1

        elif node_type == "unary_expression":
            features["unary_expression_count"] += 1

        if node_type == "sizeof_expression":
            features["sizeof_count"] += 1

        if node_type == "cast_expression":
            features["cast_expression_count"] += 1

        if node_type == "return_statement":
            features["return_count"] += 1

        elif node_type == "break_statement":
            features["break_count"] += 1

        elif node_type == "continue_statement":
            features["continue_count"] += 1

        elif node_type == "goto_statement":
            features["goto_count"] += 1

        if node_type.startswith("preproc_"):
            features["preprocessor_directive_count"] += 1

        if node.is_error or node.is_missing:
            features["syntax_error_count"] += 1

        for child in reversed(node.children):
            stack.append((child, current_depth))

    features["max_control_nesting_depth"] = max_control_depth

    features["unique_function_call_count"] = len(
        unique_function_names
    )

    features["has_syntax_error"] = int(root.has_error)

    return features


if __name__ == "__main__":

    sample_code = """
    #include <string.h>
    #include <stdio.h>

    void process(char *buffer, const char *input, int size) {
        if (buffer == NULL) {
            return;
        }

        strcpy(buffer, input);

        for (int i = 0; i < size; i++) {
            if (buffer[i] != '\\0') {
                buffer[i] = 'A';
            }
        }

        printf("%s", buffer);
    }
    """

    result = extract_c_features(sample_code)

    print("CODEMENTOR AI - SECURITY FEATURE TEST")
    print("=" * 45)

    for feature, value in result.items():
        print(f"{feature}: {value}")

    print("=" * 45)
    print("Feature extraction completed successfully.")
