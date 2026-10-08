from dataclasses import dataclass


@dataclass(frozen=True)
class TokenizerStatistics:
    """Statistics describing tokenizer efficiency."""

    total_characters: int
    total_tokens: int
    unknown_tokens: int

    @property
    def tokens_per_character(self) -> float:
        if self.total_characters == 0:
            return 0.0

        return self.total_tokens / self.total_characters

    @property
    def unknown_token_rate(self) -> float:
        if self.total_tokens == 0:
            return 0.0

        return self.unknown_tokens / self.total_tokens


def calculate_statistics(
    texts: list[str],
    encoded_texts: list[list[int]],
    unk_id: int,
) -> TokenizerStatistics:

    total_characters = sum(
        len(text)
        for text in texts
    )

    total_tokens = sum(
        len(tokens)
        for tokens in encoded_texts
    )

    unknown_tokens = sum(
        token == unk_id
        for tokens in encoded_texts
        for token in tokens
    )

    return TokenizerStatistics(
        total_characters=total_characters,
        total_tokens=total_tokens,
        unknown_tokens=unknown_tokens,
    )