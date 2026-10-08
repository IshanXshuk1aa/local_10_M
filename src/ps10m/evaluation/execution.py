from __future__ import annotations

import concurrent.futures
from typing import Any, Sequence

# Restricted builtins dictionary preventing access to destructive operations
SAFE_BUILTINS = {
    "None": None,
    "True": True,
    "False": False,
    "__build_class__": __build_class__,
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "chr": chr,
    "dict": dict,
    "divmod": divmod,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "format": format,
    "frozenset": frozenset,
    "int": int,
    "isinstance": isinstance,
    "issubclass": issubclass,
    "iter": iter,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "next": next,
    "ord": ord,
    "pow": pow,
    "print": print,
    "range": range,
    "repr": repr,
    "reversed": reversed,
    "round": round,
    "set": set,
    "slice": slice,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "AssertionError": AssertionError,
    "Exception": Exception,
    "IndexError": IndexError,
    "KeyError": KeyError,
    "ValueError": ValueError,
    "TypeError": TypeError,
    "ZeroDivisionError": ZeroDivisionError,
}


def _run_sandboxed(code: str, test_code: str) -> dict[str, Any]:
    safe_builtins = SAFE_BUILTINS.copy()
    safe_globals = {
        "__builtins__": safe_builtins,
        "__name__": "__main__",
    }
    local_scope: dict[str, Any] = {}

    try:
        # Execute generated code within restricted sandbox
        exec(code, safe_globals, local_scope)

        # Merge local definitions into globals for test execution
        safe_globals.update(local_scope)

        # Execute unit test assertions
        exec(test_code, safe_globals, local_scope)

        return {"passed": True, "error": None, "timed_out": False}
    except AssertionError as err:
        return {"passed": False, "error": f"AssertionFailed: {err}", "timed_out": False}
    except Exception as err:
        return {"passed": False, "error": f"{type(err).__name__}: {err}", "timed_out": False}


def execute_python_code(
    code: str,
    test_code: str,
    timeout_seconds: float = 2.0,
) -> dict[str, Any]:
    """
    Safely execute generated Python code against test assertions within a restricted
    sandbox and with strict execution timeout.

    Returns:
        {
            "passed": bool,
            "error": str | None,
            "timed_out": bool,
        }
    """
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(_run_sandboxed, code, test_code)
        try:
            return future.result(timeout=timeout_seconds)
        except concurrent.futures.TimeoutError:
            return {
                "passed": False,
                "error": f"Execution timed out after {timeout_seconds}s",
                "timed_out": True,
            }


def evaluate_code_execution_batch(
    test_cases: Sequence[tuple[str, str]],
    timeout_seconds: float = 2.0,
) -> dict[str, float]:
    """
    Evaluate a sequence of (generated_code, test_assertions) pairs.
    Returns:
        {"total": N, "passed": M, "pass_rate": M / N, "timeouts": T}
    """
    if not test_cases:
        return {"total": 0.0, "passed": 0.0, "pass_rate": 0.0, "timeouts": 0.0}

    passed_count = 0
    timeout_count = 0

    for code, test in test_cases:
        res = execute_python_code(code, test, timeout_seconds=timeout_seconds)
        if res["passed"]:
            passed_count += 1
        if res.get("timed_out"):
            timeout_count += 1

    total = len(test_cases)
    return {
        "total": float(total),
        "passed": float(passed_count),
        "pass_rate": float(passed_count / total),
        "timeouts": float(timeout_count),
    }
