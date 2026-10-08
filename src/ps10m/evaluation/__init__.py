"""Evaluation suite for code generation models."""

from .code_metrics import CodeEvaluationReport, evaluate_code_model
from .execution import (
    evaluate_code_execution_batch,
    execute_python_code,
)
from .syntax import (
    check_cpp_syntax,
    check_python_syntax,
    evaluate_python_syntax_batch,
)

__all__ = [
    "check_python_syntax",
    "check_cpp_syntax",
    "evaluate_python_syntax_batch",
    "execute_python_code",
    "evaluate_code_execution_batch",
    "CodeEvaluationReport",
    "evaluate_code_model",
]
