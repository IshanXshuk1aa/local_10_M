from pathlib import Path

import sentencepiece as spm


ROOT = Path(__file__).resolve().parents[2]

CORPUS_PATH = ROOT / "data" / "tokenizer" / "corpus.txt"
OUTPUT_DIR = ROOT / "artifacts" / "tokenizer"
MODEL_PREFIX = OUTPUT_DIR / "ps10m"

TARGET_VOCAB_SIZE = 8192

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


if not CORPUS_PATH.exists():
    raise FileNotFoundError(
        f"Corpus not found: {CORPUS_PATH}"
    )

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

model_path = MODEL_PREFIX.with_suffix(".model")
vocab_path = MODEL_PREFIX.with_suffix(".vocab")

if model_path.exists():
    model_path.unlink()

if vocab_path.exists():
    vocab_path.unlink()


print("Training SentencePiece tokenizer...")
print(f"Corpus: {CORPUS_PATH}")
print(f"Target vocabulary: {TARGET_VOCAB_SIZE}")


try:
    spm.SentencePieceTrainer.train(
        input=str(CORPUS_PATH),
        model_prefix=str(MODEL_PREFIX),
        vocab_size=TARGET_VOCAB_SIZE,
        model_type="unigram",
        character_coverage=1.0,
        normalization_rule_name="identity",
        pad_id=PAD_ID,
        unk_id=UNK_ID,
        bos_id=BOS_ID,
        eos_id=EOS_ID,
        pad_piece="<pad>",
        unk_piece="<unk>",
        bos_piece="<s>",
        eos_piece="</s>",
        user_defined_symbols=USER_DEFINED_SYMBOLS,
        byte_fallback=True,
        shuffle_input_sentence=True,
        input_sentence_size=0,
        hard_vocab_limit=False,
        split_digits=True,
        max_sentence_length=4096,
    )

except RuntimeError as exc:
    print()
    print("SentencePiece training failed.")
    print(exc)
    raise


processor = spm.SentencePieceProcessor(
    model_file=str(model_path)
)

actual_vocab_size = processor.get_piece_size()

print()
print("=" * 60)
print("SentencePiece tokenizer training complete")
print("=" * 60)
print(f"Requested vocabulary : {TARGET_VOCAB_SIZE}")
print(f"Actual vocabulary    : {actual_vocab_size}")
print(f"Model                : {model_path}")
print(f"PAD                  : {processor.pad_id()}")
print(f"UNK                  : {processor.unk_id()}")
print(f"BOS                  : {processor.bos_id()}")
print(f"EOS                  : {processor.eos_id()}")
print("=" * 60)


text = "Hello, this is PS10M."

ids = processor.encode(
    text,
    out_type=int,
    add_bos=True,
    add_eos=True,
)

decoded = processor.decode(ids)

print()
print("Smoke test")
print("-" * 60)
print(f"Input   : {text}")
print(f"IDs     : {ids}")
print(f"Decoded : {decoded}")
print("-" * 60)

if decoded != text:
    raise RuntimeError(
        "Tokenizer encode/decode round-trip failed."
    )

print()
print("Tokenizer verification successful.")