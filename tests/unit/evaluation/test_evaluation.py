from __future__ import annotations

import pytest

from ps10m.evaluation.syntax import (
    check_cpp_syntax,
    check_python_syntax,
    evaluate_python_syntax_batch,
)
from ps10m.evaluation.execution import (
    evaluate_code_execution_batch,
    execute_python_code,
)
from ps10m.evaluation.code_metrics import CodeEvaluationReport


def test_python_syntax_checker():
    valid_code = "def add(x: int, y: int) -> int:\n    return x + y\n"
    is_valid, err = check_python_syntax(valid_code)
    assert is_valid is True
    assert err is None

    invalid_code = "def broken(:\n    pass"
    is_valid, err = check_python_syntax(invalid_code)
    assert is_valid is False
    assert err is not None

    empty_valid, err = check_python_syntax("   ")
    assert empty_valid is False


def test_cpp_syntax_checker():
    valid_cpp = "int main() { std::vector<int> v; return 0; }"
    is_valid, err = check_cpp_syntax(valid_cpp)
    assert is_valid is True

    mismatched = "int main() { std::vector<int> v; return 0; "
    is_valid, err = check_cpp_syntax(mismatched)
    assert is_valid is False


def test_syntax_batch():
    batch = [
        "x = 10",
        "y = [1, 2, 3]",
        "def bad( return 0",
    ]
    res = evaluate_python_syntax_batch(batch)
    assert res["total"] == 3.0
    assert res["valid"] == 2.0
    assert abs(res["pass_rate"] - (2.0 / 3.0)) < 1e-4


def test_safe_execution_success():
    code = "def multiply(a, b): return a * b"
    test = "assert multiply(3, 4) == 12"
    res = execute_python_code(code, test, timeout_seconds=2.0)
    assert res["passed"] is True
    assert res["error"] is None
    assert res["timed_out"] is False


def test_safe_execution_assertion_failure():
    code = "def multiply(a, b): return a + b"
    test = "assert multiply(3, 4) == 12"
    res = execute_python_code(code, test, timeout_seconds=2.0)
    assert res["passed"] is False
    assert "AssertionFailed" in res["error"]


def test_safe_execution_timeout():
    infinite_loop = "while True: pass"
    test = "assert True"
    res = execute_python_code(infinite_loop, test, timeout_seconds=0.5)
    assert res["passed"] is False
    assert res["timed_out"] is True


def test_evaluation_report_dataclass():
    report = CodeEvaluationReport(
        validation_loss=2.5,
        perplexity=12.18,
        syntax_pass_rate=0.95,
        execution_pass_rate=0.80,
        total_samples=100,
    )
    d = report.as_dict()
    assert d["validation_loss"] == 2.5
    assert d["syntax_pass_rate"] == 0.95
    assert d["execution_pass_rate"] == 0.80
