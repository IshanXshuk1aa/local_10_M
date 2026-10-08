from __future__ import annotations

from typing import Any
import torch
from torch import Tensor, nn

from .sampler import sample_next_token
from .stopping import should_stop


@torch.no_grad()
def generate_tokens(
    model: nn.Module,
    input_ids: Tensor,
    max_new_tokens: int = 128,
    temperature: float = 0.8,
    top_k: int | None = 50,
    top_p: float | None = 0.95,
    repetition_penalty: float = 1.0,
    eos_token_id: int | set[int] | list[int] | None = None,
    do_sample: bool = True,
) -> Tensor:
    """
    Autoregressive token generation.

    Args:
        model: Causal language model producing logits [B, T, V]
        input_ids: Prompt token IDs [batch_size, sequence_length]
        max_new_tokens: Maximum number of tokens to generate
        temperature: Sampling temperature
        top_k: Top-k filtering threshold
        top_p: Top-p (nucleus) filtering threshold
        repetition_penalty: Penalty for repeated tokens
        eos_token_id: EOS token ID or collection of IDs triggering termination
        do_sample: If False, uses deterministic greedy argmax decoding

    Returns:
        Tensor of shape [batch_size, prompt_len + generated_len]
    """
    if input_ids.ndim != 2:
        raise ValueError("input_ids must have shape [batch_size, sequence_length]")

    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive")

    was_training = model.training
    model.eval()

    max_pos = getattr(model, "max_position_embeddings", 2048)
    generated = input_ids.clone()

    try:
        for step in range(max_new_tokens):
            # Enforce max context length window
            context = generated[:, -max_pos:]

            outputs = model(context)
            if isinstance(outputs, Tensor):
                logits = outputs
            elif hasattr(outputs, "logits"):
                logits = outputs.logits
            elif isinstance(outputs, dict) and "logits" in outputs:
                logits = outputs["logits"]
            else:
                raise TypeError("Unsupported model output structure")

            next_token_logits = logits[:, -1, :].clone()
            
            if repetition_penalty != 1.0:
                for i in range(generated.shape[0]):
                    for token in set(generated[i].tolist()):
                        score = next_token_logits[i, token]
                        if score < 0:
                            next_token_logits[i, token] = score * repetition_penalty
                        else:
                            next_token_logits[i, token] = score / repetition_penalty

            next_token = sample_next_token(
                logits=next_token_logits,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                do_sample=do_sample,
            )

            generated = torch.cat([generated, next_token], dim=1)

            if should_stop(
                last_tokens=next_token,
                step=step + 1,
                max_new_tokens=max_new_tokens,
                eos_token_id=eos_token_id,
            ):
                break

    finally:
        if was_training:
            model.train()

    return generated


def generate_text(
    model: nn.Module,
    tokenizer: Any,
    prompt: str,
    max_new_tokens: int = 128,
    temperature: float = 0.8,
    top_k: int | None = 50,
    top_p: float | None = 0.95,
    repetition_penalty: float = 1.0,
    eos_token_id: int | None = None,
    do_sample: bool = True,
    device: torch.device | str = "cpu",
    add_bos: bool = True,
) -> str:
    """
    End-to-end string prompt to generated code string.
    """
    if hasattr(tokenizer, "encode"):
        token_ids = tokenizer.encode(prompt)
    elif callable(tokenizer):
        token_ids = tokenizer(prompt)
    else:
        raise TypeError("Tokenizer must have encode method or be callable")

    if add_bos and hasattr(tokenizer, "bos_id") and tokenizer.bos_id is not None:
        if not token_ids or token_ids[0] != tokenizer.bos_id:
            token_ids = [tokenizer.bos_id] + token_ids

    if eos_token_id is None and hasattr(tokenizer, "eos_id"):
        eos_token_id = tokenizer.eos_id

    input_tensor = torch.tensor([token_ids], dtype=torch.long, device=device)

    output_tensor = generate_tokens(
        model=model,
        input_ids=input_tensor,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        eos_token_id=eos_token_id,
        do_sample=do_sample,
    )

    generated_ids = output_tensor[0].tolist()
    prompt_len = len(token_ids)
    generated_ids = generated_ids[prompt_len:]

    if hasattr(tokenizer, "decode"):
        return tokenizer.decode(generated_ids)
    return "".join(chr(t) for t in generated_ids if t > 3)
