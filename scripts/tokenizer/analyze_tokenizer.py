from pathlib import Path

from ps10m.tokenizer import (
    PS10MTokenizer,
    calculate_statistics,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

TOKENIZER_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "tokenizer"
    / "ps10m.model"
)


tokenizer = PS10MTokenizer(
    TOKENIZER_PATH
)


samples = [
    "Solve 25 * 48.",
    "def fibonacci(n):",
    "return n if n < 2 else fibonacci(n - 1) + fibonacci(n - 2)",
    "<tool> calculator",
    "Calculate the result and verify it.",
]


encoded = [
    tokenizer.encode(text)
    for text in samples
]


stats = calculate_statistics(
    texts=samples,
    encoded_texts=encoded,
    unk_id=tokenizer.unk_id,
)


print(
    f"Vocabulary size: {tokenizer.vocab_size}"
)

print(
    f"Tokens: {stats.total_tokens}"
)

print(
    f"Characters: {stats.total_characters}"
)

print(
    f"Tokens/character: "
    f"{stats.tokens_per_character:.4f}"
)

print(
    f"Unknown-token rate: "
    f"{stats.unknown_token_rate:.4%}"
)


for text, tokens in zip(
    samples,
    encoded,
):

    print()
    print(f"TEXT: {text}")
    print(f"IDS:  {tokens}")
    print(
        f"DECODED: {tokenizer.decode(tokens)}"
    )