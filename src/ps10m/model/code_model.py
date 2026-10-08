from __future__ import annotations

import torch
from torch import Tensor

from .architecture import PS10MModel


class CodeGenerationModel(PS10MModel):
    """PS-10M specialized interface for code generation."""

    @torch.no_grad()
    def generate(
        self,
        input_ids: Tensor,
        max_new_tokens: int = 128,
        temperature: float = 0.8,
        top_k: int | None = 50,
        eos_token_id: int | None = None,
    ) -> Tensor:
        if input_ids.ndim != 2:
            raise ValueError(
                "input_ids must have shape [batch_size, sequence_length]."
            )

        if max_new_tokens <= 0:
            raise ValueError(
                "max_new_tokens must be greater than zero."
            )

        if temperature <= 0:
            raise ValueError(
                "temperature must be greater than zero."
            )

        if top_k is not None and top_k <= 0:
            raise ValueError(
                "top_k must be greater than zero."
            )

        self.eval()

        generated = input_ids.clone()

        for _ in range(max_new_tokens):
            context = generated[
                :, -self.max_position_embeddings:
            ]

            logits = self(context)

            next_token_logits = logits[:, -1, :]

            next_token_logits = (
                next_token_logits / temperature
            )

            if top_k is not None:
                k = min(top_k, next_token_logits.size(-1))

                values, indices = torch.topk(
                    next_token_logits,
                    k=k,
                    dim=-1,
                )

                filtered = torch.full_like(
                    next_token_logits,
                    float("-inf"),
                )

                filtered.scatter_(
                    -1,
                    indices,
                    values,
                )

                next_token_logits = filtered

            probabilities = torch.softmax(
                next_token_logits,
                dim=-1,
            )

            next_token = torch.multinomial(
                probabilities,
                num_samples=1,
            )

            generated = torch.cat(
                [generated, next_token],
                dim=1,
            )

            if eos_token_id is not None:
                if torch.all(
                    next_token == eos_token_id
                ):
                    break

        return generated
