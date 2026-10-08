from dataclasses import dataclass

from .special_tokens import SpecialTokens


@dataclass(frozen=True)
class TokenizerConfig:
    """Configuration for the PS-10M tokenizer."""

    name: str
    vocab_size: int

    model_type: str
    character_coverage: float

    normalization_rule: str
    max_sentence_length: int

    input_sentence_size: int
    shuffle_input_sentence: bool

    byte_fallback: bool

    special_tokens: SpecialTokens

    def validate(self) -> None:
        """Validate tokenizer configuration."""

        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive")

        if self.vocab_size < len(self.special_tokens.all_tokens):
            raise ValueError(
                "vocab_size is smaller than the number "
                "of special tokens"
            )

        if not 0 < self.character_coverage <= 1:
            raise ValueError(
                "character_coverage must be in (0, 1]"
            )

        if self.model_type.lower() not in {
            "bpe",
            "unigram",
        }:
            raise ValueError(
                "model_type must be 'bpe' or 'unigram'"
            )