from __future__ import annotations

import torch
from torch import Tensor


def sample_greedy(logits: Tensor) -> Tensor:
    """Greedy decoding: select token with maximum probability/logit."""
    return torch.argmax(logits, dim=-1, keepdim=True)


def apply_temperature(logits: Tensor, temperature: float) -> Tensor:
    """Scale logits by temperature."""
    if temperature <= 0.0:
        raise ValueError("temperature must be strictly positive")
    return logits / temperature


def apply_top_k(logits: Tensor, top_k: int) -> Tensor:
    """Filter logits to keep only top-k highest values, masking others with -inf."""
    if top_k <= 0:
        raise ValueError("top_k must be strictly positive")

    k = min(top_k, logits.size(-1))
    values, indices = torch.topk(logits, k=k, dim=-1)

    filtered = torch.full_like(logits, float("-inf"))
    filtered.scatter_(-1, indices, values)
    return filtered


def apply_top_p(logits: Tensor, top_p: float) -> Tensor:
    """Filter logits to keep only tokens with cumulative probability >= top_p."""
    if top_p <= 0.0 or top_p >= 1.0:
        raise ValueError("top_p must be in (0, 1)")

    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
    cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)

    # Remove tokens with cumulative probability above the threshold (token with 0 are kept)
    sorted_indices_to_remove = cumulative_probs > top_p
    # Shift the indices to the right to keep also the first token above the threshold
    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
    sorted_indices_to_remove[..., 0] = 0

    # scatter sorted tensors to original indexing
    indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
    
    filtered = logits.masked_fill(indices_to_remove, float("-inf"))
    return filtered


def sample_multinomial(logits: Tensor) -> Tensor:
    """Sample from categorical distribution defined by softmax(logits)."""
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


def sample_next_token(
    logits: Tensor,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    do_sample: bool = True,
) -> Tensor:
    """
    Sample next token index from logits.
    Logits shape: [batch_size, vocab_size]
    Returns: [batch_size, 1]
    """
    if logits.ndim != 2:
        raise ValueError("logits must have shape [batch_size, vocab_size]")

    if not do_sample or temperature == 0.0:
        return sample_greedy(logits)

    scaled_logits = apply_temperature(logits, temperature)

    if top_k is not None and top_k > 0:
        scaled_logits = apply_top_k(scaled_logits, top_k)
        
    if top_p is not None and 0.0 < top_p < 1.0:
        scaled_logits = apply_top_p(scaled_logits, top_p)

    return sample_multinomial(scaled_logits)
