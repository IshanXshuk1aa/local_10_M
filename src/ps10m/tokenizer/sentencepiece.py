from __future__ import annotations

from pathlib import Path
from typing import Iterable

import sentencepiece as spm


class SentencePieceTokenizer:
    """SentencePiece tokenizer used by PS10M."""

    def __init__(
        self,
        model_path: str | Path,
    ) -> None:
        self.model_path = Path(model_path)

        if not self.model_path.exists():
            raise FileNotFoundError(
                self.model_path
            )

        self.processor = spm.SentencePieceProcessor()

        loaded = self.processor.Load(
            str(self.model_path)
        )

        if not loaded:
            raise RuntimeError(
                f"Failed to load tokenizer: "
                f"{self.model_path}"
            )

    @property
    def vocab_size(self) -> int:
        return int(
            self.processor.GetPieceSize()
        )

    @property
    def pad_id(self) -> int:
        return int(
            self.processor.pad_id()
        )

    @property
    def unk_id(self) -> int:
        return int(
            self.processor.unk_id()
        )

    @property
    def bos_id(self) -> int:
        return int(
            self.processor.bos_id()
        )

    @property
    def eos_id(self) -> int:
        return int(
            self.processor.eos_id()
        )

    def encode(
        self,
        text: str,
        *,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        if not isinstance(text, str):
            raise TypeError(
                "text must be a string"
            )

        ids = list(
            self.processor.EncodeAsIds(text)
        )

        if add_bos:
            ids.insert(0, self.bos_id)

        if add_eos:
            ids.append(self.eos_id)

        return ids

    def encode_batch(
        self,
        texts: Iterable[str],
        *,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[list[int]]:
        return [
            self.encode(
                text,
                add_bos=add_bos,
                add_eos=add_eos,
            )
            for text in texts
        ]

    def decode(
        self,
        ids: Iterable[int],
    ) -> str:
        values = list(ids)

        if not all(
            isinstance(token_id, int)
            for token_id in values
        ):
            raise TypeError(
                "token IDs must be integers"
            )

        return self.processor.DecodeIds(
            values
        )

    def decode_batch(
        self,
        batches: Iterable[Iterable[int]],
    ) -> list[str]:
        return [
            self.decode(ids)
            for ids in batches
        ]

    def token_to_id(
        self,
        token: str,
    ) -> int:
        if not isinstance(token, str):
            raise TypeError(
                "token must be a string"
            )

        return int(
            self.processor.PieceToId(token)
        )

    def id_to_token(
        self,
        token_id: int,
    ) -> str:
        if not isinstance(token_id, int):
            raise TypeError(
                "token_id must be an integer"
            )

        if token_id < 0 or token_id >= self.vocab_size:
            raise ValueError(
                f"token_id {token_id} is outside "
                f"the vocabulary"
            )

        return self.processor.IdToPiece(
            token_id
        )

    def contains_token(
        self,
        token: str,
    ) -> bool:
        return (
            self.token_to_id(token)
            != self.unk_id
        )