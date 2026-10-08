from pathlib import Path

import torch

from ps10m.data.code_dataset import CodeDataset
from ps10m.tokenizer import SentencePieceTokenizer


TOKENIZER_PATH = Path(
    "artifacts/tokenizer/ps10m.model"
)

DATASET_PATH = Path(
    "data/code/train.jsonl"
)


def test_code_dataset_with_real_tokenizer():
    tokenizer = SentencePieceTokenizer(
        TOKENIZER_PATH
    )

    dataset = CodeDataset(
        path=DATASET_PATH,
        tokenizer=tokenizer,
        sequence_length=64,
    )

    assert len(dataset) == 10

    item = dataset[0]

    assert isinstance(
        item["input_ids"],
        torch.Tensor,
    )

    assert isinstance(
        item["labels"],
        torch.Tensor,
    )

    assert item["input_ids"].dtype == torch.long
    assert item["labels"].dtype == torch.long

    assert item["input_ids"].shape == (64,)
    assert item["labels"].shape == (64,)

    assert int(item["input_ids"].min()) >= 0
    assert int(item["labels"].min()) >= 0

    assert int(item["input_ids"].max()) < tokenizer.vocab_size
    assert int(item["labels"].max()) < tokenizer.vocab_size
