"""Autoregressive text and code generation for PS-10M."""

from .generate import generate_text, generate_tokens
from .sampler import (
    apply_temperature,
    apply_top_k,
    sample_greedy,
    sample_multinomial,
    sample_next_token,
)
from .stopping import (
    EosStoppingCriteria,
    MaxLengthStoppingCriteria,
    StoppingCriteria,
    should_stop,
)

__all__ = [
    "generate_text",
    "generate_tokens",
    "sample_next_token",
    "sample_greedy",
    "apply_temperature",
    "apply_top_k",
    "sample_multinomial",
    "StoppingCriteria",
    "MaxLengthStoppingCriteria",
    "EosStoppingCriteria",
    "should_stop",
]
