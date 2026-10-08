from pathlib import Path

import sentencepiece as spm


# ============================================================
# Project paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CORPUS_PATH = (
    PROJECT_ROOT
    / "data"
    / "tokenizer"
    / "corpus.txt"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "artifacts"
    / "tokenizer"
)

MODEL_PREFIX = OUTPUT_DIR / "ps10m"


# ============================================================
# Tokenizer configuration
# ============================================================

# Final PS-10M vocabulary.
TARGET_VOCAB_SIZE = 8192

# Minimum vocabulary used for the small smoke-test corpus.
SMOKE_TEST_VOCAB_SIZE = 256

MODEL_TYPE = "bpe"

CHARACTER_COVERAGE = 1.0
NORMALIZATION_RULE = "identity"

MAX_SENTENCE_LENGTH = 8192
INPUT_SENTENCE_SIZE = 1_000_000

SHUFFLE_INPUT_SENTENCE = True
BYTE_FALLBACK = True


# ============================================================
# Special token IDs
# ============================================================

PAD_ID = 0
UNK_ID = 1
BOS_ID = 2
EOS_ID = 3

USER_DEFINED_SYMBOLS = [
    "<user>",
    "<assistant>",
    "<tool>",
    "<tool_result>",
]


# ============================================================
# Validation
# ============================================================

def validate_inputs() -> None:
    """Validate tokenizer training inputs."""

    if not CORPUS_PATH.exists():
        raise FileNotFoundError(
            f"Tokenizer corpus not found: {CORPUS_PATH}"
        )

    if CORPUS_PATH.stat().st_size == 0:
        raise ValueError(
            "Tokenizer corpus is empty."
        )


# ============================================================
# Corpus inspection
# ============================================================

def count_corpus_lines() -> int:
    """Count non-empty lines in the tokenizer corpus."""

    count = 0

    with CORPUS_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:

        for line in file:
            if line.strip():
                count += 1

    return count


# ============================================================
# Vocabulary selection
# ============================================================

def determine_vocab_size(corpus_lines: int) -> int:
    """
    Determine a vocabulary size that is valid for the current corpus.

    Small smoke-test corpora require a vocabulary large enough to
    contain all required characters and SentencePiece meta pieces.
    The production tokenizer uses the fixed PS-10M vocabulary size.
    """

    if corpus_lines < 1000:
        # Current corpus is only for pipeline validation.
        # 512 is safely above the required 314 pieces observed
        # in the current corpus.
        return 512

    return TARGET_VOCAB_SIZE
# ============================================================
# Output preparation
# ============================================================

def prepare_output_directory() -> None:
    """Create tokenizer artifact directory."""

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


# ============================================================
# Training
# ============================================================

def train_tokenizer(
    vocab_size: int,
) -> None:
    """Train the SentencePiece tokenizer."""

    spm.SentencePieceTrainer.train(
        input=str(CORPUS_PATH),

        model_prefix=str(MODEL_PREFIX),

        vocab_size=vocab_size,

        model_type=MODEL_TYPE,

        character_coverage=CHARACTER_COVERAGE,

        normalization_rule_name=NORMALIZATION_RULE,

        max_sentence_length=MAX_SENTENCE_LENGTH,

        input_sentence_size=INPUT_SENTENCE_SIZE,

        shuffle_input_sentence=SHUFFLE_INPUT_SENTENCE,

        byte_fallback=BYTE_FALLBACK,

        pad_id=PAD_ID,
        unk_id=UNK_ID,
        bos_id=BOS_ID,
        eos_id=EOS_ID,

        user_defined_symbols=USER_DEFINED_SYMBOLS,
    )


# ============================================================
# Verification
# ============================================================

def verify_tokenizer(
    expected_vocab_size: int,
) -> None:
    """Verify the generated tokenizer."""

    model_path = MODEL_PREFIX.with_suffix(".model")

    vocab_path = MODEL_PREFIX.with_suffix(".vocab")

    if not model_path.exists():
        raise RuntimeError(
            "Tokenizer training completed but "
            "the .model file was not created."
        )

    if not vocab_path.exists():
        raise RuntimeError(
            "Tokenizer training completed but "
            "the .vocab file was not created."
        )

    processor = spm.SentencePieceProcessor(
        model_file=str(model_path)
    )

    actual_vocab_size = processor.vocab_size()

    if actual_vocab_size != expected_vocab_size:
        raise RuntimeError(
            "Vocabulary size mismatch: "
            f"expected {expected_vocab_size}, "
            f"got {actual_vocab_size}"
        )

    test_texts = [
        "Calculate 25 multiplied by 48.",
        "def add(a, b): return a + b",
        "The answer is 1200.",
        "<tool> calculator <tool_result> 1200",
    ]

    for text in test_texts:

        token_ids = processor.encode(
            text,
            out_type=int,
        )

        if not token_ids:
            raise RuntimeError(
                f"Tokenizer produced zero tokens "
                f"for: {text!r}"
            )

        decoded = processor.decode(
            token_ids
        )

        if not decoded:
            raise RuntimeError(
                f"Tokenizer produced empty output "
                f"for: {text!r}"
            )

    print(
        f"Verified vocabulary size: "
        f"{actual_vocab_size}"
    )

    print(
        "Encode/decode verification passed."
    )


# ============================================================
# Entry point
# ============================================================

def main() -> None:
    """Run tokenizer training and verification."""

    print("PS-10M tokenizer training")
    print("=========================")

    validate_inputs()

    prepare_output_directory()

    corpus_lines = count_corpus_lines()

    vocab_size = determine_vocab_size(
        corpus_lines
    )

    print(
        f"Corpus lines: {corpus_lines}"
    )

    print(
        f"Target vocabulary: "
        f"{TARGET_VOCAB_SIZE}"
    )

    print(
        f"Vocabulary used for this run: "
        f"{vocab_size}"
    )

    if vocab_size != TARGET_VOCAB_SIZE:
        print(
            "Mode: SMOKE TEST"
        )
        print(
            "The corpus is too small for the "
            "final 8192-token vocabulary."
        )
    else:
        print(
            "Mode: PRODUCTION"
        )

    print()
    print("Training tokenizer...")

    train_tokenizer(
        vocab_size=vocab_size
    )

    print(
        "Tokenizer training complete."
    )

    print()
    print("Verifying tokenizer...")

    verify_tokenizer(
        expected_vocab_size=vocab_size
    )

    print()
    print(
        "Tokenizer verification passed."
    )

    print()
    print(
        f"Model: {MODEL_PREFIX}.model"
    )

    print(
        f"Vocabulary: {MODEL_PREFIX}.vocab"
    )


if __name__ == "__main__":
    main()

