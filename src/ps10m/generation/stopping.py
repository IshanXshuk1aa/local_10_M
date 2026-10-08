from __future__ import annotations

import torch
from torch import Tensor


class StoppingCriteria:
    """Base interface for generation stopping criteria."""

    def __call__(self, input_ids: Tensor, step: int) -> bool:
        raise NotImplementedError


class MaxLengthStoppingCriteria(StoppingCriteria):
    """Stop generation once maximum step count is reached."""

    def __init__(self, max_new_tokens: int) -> None:
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        self.max_new_tokens = max_new_tokens

    def __call__(self, input_ids: Tensor, step: int) -> bool:
        return step >= self.max_new_tokens


class EosStoppingCriteria(StoppingCriteria):
    """Stop generation when all sequences in batch produce an EOS token."""

    def __init__(self, eos_token_id: int | set[int] | list[int]) -> None:
        if isinstance(eos_token_id, int):
            self.eos_ids = {eos_token_id}
        else:
            self.eos_ids = set(eos_token_id)

    def __call__(self, last_tokens: Tensor, step: int) -> bool:
        """last_tokens shape: [batch_size, 1]"""
        flat = last_tokens.squeeze(-1)
        for token_val in flat.tolist():
            if token_val not in self.eos_ids:
                return False
        return True


def should_stop(
    last_tokens: Tensor,
    step: int,
    max_new_tokens: int,
    eos_token_id: int | set[int] | list[int] | None = None,
) -> bool:
    """Check both max length and EOS stopping conditions."""
    if step >= max_new_tokens:
        return True

    if eos_token_id is not None:
        if isinstance(eos_token_id, int):
            eos_set = {eos_token_id}
        else:
            eos_set = set(eos_token_id)

        flat = last_tokens.squeeze(-1)
        all_eos = all(tok in eos_set for tok in flat.tolist())
        if all_eos:
            return True

    return False
