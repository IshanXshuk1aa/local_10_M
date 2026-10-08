from pathlib import Path

import sentencepiece as spm

from .config import TokenizerConfig


class PS10MTokenizer:
    """SentencePiece tokenizer wrapper for PS-10M."""

    def __init__(
        self,
        model_path: Path,
    ) -> None:

        self.model_path = Path(model_path)

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Tokenizer model not found: {self.model_path}"
            )

        self.processor = spm.SentencePieceProcessor(
            model_file=str(self.model_path)
        )

    @property
    def vocab_size(self) -> int:
        return self.processor.vocab_size()

    @property
    def bos_id(self) -> int:
        return self.processor.bos_id()

    @property
    def eos_id(self) -> int:
        return self.processor.eos_id()

    @property
    def unk_id(self) -> int:
        return self.processor.unk_id()

    @property
    def pad_id(self) -> int:
        return self.processor.pad_id()

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:

        tokens = self.processor.encode(
            text,
            out_type=int,
        )

        if add_bos:
            tokens.insert(0, self.bos_id)

        if add_eos:
            tokens.append(self.eos_id)

        return tokens

    def decode(
        self,
        token_ids: list[int],
    ) -> str:

        return self.processor.decode(token_ids)

    def token_to_id(self, token: str) -> int:
        return self.processor.piece_to_id(token)

    def id_to_token(self, token_id: int) -> str:
        return self.processor.id_to_piece(token_id)