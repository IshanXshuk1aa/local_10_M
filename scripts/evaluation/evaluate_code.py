from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import torch

from ps10m.config import load_model_config
from ps10m.data.code_dataset import CodeDataset
from ps10m.data.collator import CausalLanguageModelCollator
from ps10m.evaluation.code_metrics import evaluate_code_model
from ps10m.evaluation.execution import evaluate_code_execution_batch
from ps10m.evaluation.syntax import (
    check_cpp_syntax,
    check_python_syntax,
    evaluate_python_syntax_batch,
)
from ps10m.model.architecture import build_architecture
from ps10m.training.checkpoint import load_checkpoint
from ps10m.training.utils.device import get_device


def get_predefined_execution_cases() -> list[tuple[str, str]]:
    """Standard unit test benchmark cases for code evaluation."""
    return [
        (
            "def add(a, b):\n    return a + b",
            "assert add(2, 3) == 5\nassert add(-1, 1) == 0",
        ),
        (
            "def is_even(n):\n    return n % 2 == 0",
            "assert is_even(4) is True\nassert is_even(5) is False",
        ),
        (
            "def reverse_str(s):\n    return s[::-1]",
            "assert reverse_str('hello') == 'olleh'\nassert reverse_str('') == ''",
        ),
        (
            "def max_in_list(lst):\n    return max(lst) if lst else None",
            "assert max_in_list([1, 5, 3]) == 5\nassert max_in_list([]) is None",
        ),
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate PS-10M on code benchmarks.")
    parser.add_argument(
        "--model-config",
        type=Path,
        default=Path("configs/model/ps10m.yaml"),
        help="Path to model configuration YAML",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to trained checkpoint (.pt)",
    )
    parser.add_argument(
        "--val-data",
        type=Path,
        default=Path("data/code/splits/validation.jsonl"),
        help="Validation JSONL split path",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Device to use",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device(args.device)
    print(f"Running PS-10M Code Evaluation on device: {device}")

    # 1. Run Predefined Unit Test Execution Benchmark
    print("\n--- Running Safe Execution Benchmark ---")
    exec_cases = get_predefined_execution_cases()
    exec_stats = evaluate_code_execution_batch(exec_cases)
    print(f"Execution Test Cases: {int(exec_stats['total'])}")
    print(f"Passed: {int(exec_stats['passed'])}")
    print(f"Pass Rate: {exec_stats['pass_rate'] * 100:.1f}%")

    # 2. Syntax Evaluation on Validation Split
    print("\n--- Running Syntax Validity Evaluation ---")
    py_valid = 0
    py_total = 0
    cpp_valid = 0
    cpp_total = 0
    python_samples: list[str] = []

    if args.val_data.exists():
        with args.val_data.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                record = json.loads(line)
                code_text = str(record.get("completion") or record.get("text") or record.get("code") or "")
                prompt_text = str(record.get("prompt") or "").lower()

                is_cpp = (
                    "c++" in prompt_text
                    or "#include" in code_text
                    or "std::" in code_text
                    or code_text.strip().startswith(("long long ", "int ", "template", "bool ", "void "))
                )

                if is_cpp:
                    cpp_total += 1
                    ok, _ = check_cpp_syntax(code_text)
                    if ok:
                        cpp_valid += 1
                else:
                    py_total += 1
                    python_samples.append(code_text)
                    ok, _ = check_python_syntax(code_text)
                    if ok:
                        py_valid += 1

        total_samples = py_total + cpp_total
        total_valid = py_valid + cpp_valid
        overall_rate = (total_valid / total_samples * 100.0) if total_samples > 0 else 0.0

        if py_total > 0:
            print(f"Python: {py_valid}/{py_total} valid ({py_valid / py_total * 100:.1f}%)")
        if cpp_total > 0:
            print(f"C++:    {cpp_valid}/{cpp_total} valid ({cpp_valid / cpp_total * 100:.1f}%)")
        print(f"Overall Syntax Pass Rate: {overall_rate:.1f}% ({total_valid}/{total_samples})")
    else:
        print(f"Validation dataset not found at {args.val_data}")

    # 3. Model Perplexity & Loss Evaluation (if checkpoint provided)
    if args.checkpoint is not None and args.checkpoint.exists() and args.model_config.exists():
        print(f"\n--- Evaluating Checkpoint: {args.checkpoint} ---")
        cfg = load_model_config(args.model_config)
        model = build_architecture(cfg)
        load_checkpoint(args.checkpoint, model=model)
        model.to(device)

        # Build validation loader if dataset exists
        if args.val_data.exists():
            val_dataset = CodeDataset(args.val_data, max_length=cfg.max_position_embeddings)
            collator = CausalLanguageModelCollator()
            val_loader = [collator([val_dataset[i]]) for i in range(min(len(val_dataset), 50))]

            report = evaluate_code_model(
                model=model,
                val_batches=val_loader,
                device=device,
                python_samples=python_samples,
                execution_cases=exec_cases,
            )
            print(f"Validation Loss: {report.validation_loss:.4f}")
            print(f"Perplexity: {report.perplexity:.4f}")


if __name__ == "__main__":
    main()
