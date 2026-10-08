from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence
import torch
from torch import Tensor, nn

from ps10m.training.evaluator import evaluate_model
from .execution import evaluate_code_execution_batch
from .syntax import evaluate_python_syntax_batch


@dataclass
class CodeEvaluationReport:
    """Comprehensive evaluation metrics for code generation models."""

    validation_loss: float
    perplexity: float
    syntax_pass_rate: float
    execution_pass_rate: float
    total_samples: int

    def as_dict(self) -> dict[str, float | int]:
        return {
            "validation_loss": self.validation_loss,
            "perplexity": self.perplexity,
            "syntax_pass_rate": self.syntax_pass_rate,
            "execution_pass_rate": self.execution_pass_rate,
            "total_samples": self.total_samples,
        }


def evaluate_code_model(
    model: nn.Module,
    val_batches: Iterable[dict[str, Tensor]] | None,
    device: torch.device,
    python_samples: Sequence[str] | None = None,
    execution_cases: Sequence[tuple[str, str]] | None = None,
    max_eval_batches: int = 50,
) -> CodeEvaluationReport:
    """
    Compute validation loss/perplexity, syntax validity rate, and test execution correctness.
    """
    val_loss = 0.0
    perplexity = 1.0

    if val_batches is not None:
        lm_metrics = evaluate_model(
            model=model,
            batches=val_batches,
            device=device,
            max_batches=max_eval_batches,
        )
        val_loss = lm_metrics["loss"]
        perplexity = lm_metrics["perplexity"]

    syntax_rate = 0.0
    if python_samples:
        syntax_res = evaluate_python_syntax_batch(python_samples)
        syntax_rate = syntax_res["pass_rate"]

    exec_rate = 0.0
    if execution_cases:
        exec_res = evaluate_code_execution_batch(execution_cases)
        exec_rate = exec_res["pass_rate"]

    total_count = len(python_samples or []) + len(execution_cases or [])

    return CodeEvaluationReport(
        validation_loss=val_loss,
        perplexity=perplexity,
        syntax_pass_rate=syntax_rate,
        execution_pass_rate=exec_rate,
        total_samples=total_count,
    )
