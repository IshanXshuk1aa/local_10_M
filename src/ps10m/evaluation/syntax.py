from __future__ import annotations

import ast
from typing import Sequence


def check_python_syntax(code: str) -> tuple[bool, str | None]:
    """
    Check if Python code parses into a valid abstract syntax tree (AST).

    Returns:
        (is_valid, error_message)
    """
    if not code or not code.strip():
        return False, "Empty code"

    try:
        ast.parse(code)
        return True, None
    except SyntaxError as err:
        return False, f"SyntaxError at line {err.lineno}: {err.msg}"
    except Exception as err:
        return False, f"ParseException: {str(err)}"


def check_cpp_syntax(code: str) -> tuple[bool, str | None]:
    """
    Basic static syntactic validation for C++ code snippets.
    Verifies bracket/parenthesis/brace nesting balance and token structure.
    """
    if not code or not code.strip():
        return False, "Empty code"

    matching = {")": "(", "}": "{", "]": "["}
    stack: list[str] = []

    in_line_comment = False
    in_block_comment = False
    in_string = False
    string_char = ""
    i = 0
    chars = list(code)
    n = len(chars)

    while i < n:
        c = chars[i]
        next_c = chars[i + 1] if i + 1 < n else ""

        if in_line_comment:
            if c == "\n":
                in_line_comment = False
            i += 1
            continue

        if in_block_comment:
            if c == "*" and next_c == "/":
                in_block_comment = False
                i += 2
                continue
            i += 1
            continue

        if in_string:
            if c == "\\" and i + 1 < n:
                i += 2
                continue
            if c == string_char:
                in_string = False
            i += 1
            continue

        if c == "/" and next_c == "/":
            in_line_comment = True
            i += 2
            continue

        if c == "/" and next_c == "*":
            in_block_comment = True
            i += 2
            continue

        if c in ('"', "'"):
            in_string = True
            string_char = c
            i += 1
            continue

        if c in ("(", "{", "["):
            stack.append(c)
        elif c in (")", "}", "]"):
            if not stack or stack[-1] != matching[c]:
                return False, f"Mismatched bracket '{c}' at position {i}"
            stack.pop()

        i += 1

    if stack:
        return False, f"Unclosed bracket '{stack[-1]}'"

    return True, None


def evaluate_python_syntax_batch(codes: Sequence[str]) -> dict[str, float]:
    """
    Compute syntax pass rate over a batch of Python code samples.
    """
    if not codes:
        return {"total": 0.0, "valid": 0.0, "pass_rate": 0.0}

    valid_count = 0
    for code in codes:
        is_valid, _ = check_python_syntax(code)
        if is_valid:
            valid_count += 1

    total = len(codes)
    return {
        "total": float(total),
        "valid": float(valid_count),
        "pass_rate": float(valid_count / total),
    }
