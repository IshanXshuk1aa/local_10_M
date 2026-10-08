from pathlib import Path

import torch

from ps10m.config import load_model_config
from ps10m.data.pipeline import create_token_file


CONFIG_PATH = "configs/model/ps10m.yaml"
OUTPUT_PATH = "data/demo_tokens.pt"


def main() -> None:
    config = load_model_config(CONFIG_PATH)

    output = Path(OUTPUT_PATH)
    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Small synthetic corpus for the prototype.
    tokens = torch.randint(
        low=0,
        high=config.vocab_size,
        size=(4096,),
        dtype=torch.long,
    )

    create_token_file(
        output,
        tokens,
    )

    print(
        f"Created token dataset: {output}"
    )
    print(
        f"Token count: {tokens.numel()}"
    )
    print(
        f"Vocabulary size: {config.vocab_size}"
    )


if __name__ == "__main__":
    main()