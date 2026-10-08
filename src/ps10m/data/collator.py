from __future__ import annotations

import torch


class CausalLanguageModelCollator:
    """Stack tokenized examples into a training batch."""

    def __call__(
        self,
        examples: list[dict[str, torch.Tensor]],
    ) -> dict[str, torch.Tensor]:

        if not examples:
            raise ValueError(
                "examples cannot be empty"
            )

        input_ids = torch.stack(
            [
                example["input_ids"]
                for example in examples
            ]
        )

        labels = torch.stack(
            [
                example["labels"]
                for example in examples
            ]
        )

        return {
            "input_ids": input_ids,
            "labels": labels,
        }