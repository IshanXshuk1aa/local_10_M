from __future__ import annotations

import sys
from pathlib import Path
import sentencepiece as spm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CORPUS_PATH = PROJECT_ROOT / "data" / "tokenizer" / "corpus.txt"
OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "tokenizer"
MODEL_PREFIX = OUTPUT_DIR / "ps10m"

from generate_diverse_corpus import generate_synthetic_code_corpus


def run_pipeline() -> None:
    print("Step 1: Generating diverse code corpus...")
    CORPUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    lines = generate_synthetic_code_corpus(num_lines=20000)
    with CORPUS_PATH.open("w", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")
    print(f"Wrote {len(lines)} lines to {CORPUS_PATH}")

    print("Step 2: Training SentencePiece BPE tokenizer (vocab_size=8192)...")
    spm.SentencePieceTrainer.train(
        input=str(CORPUS_PATH),
        model_prefix=str(MODEL_PREFIX),
        vocab_size=8192,
        model_type="bpe",
        character_coverage=1.0,
        normalization_rule_name="identity",
        max_sentence_length=8192,
        input_sentence_size=1_000_000,
        shuffle_input_sentence=True,
        byte_fallback=True,
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,
        user_defined_symbols=[
            "<user>",
            "<assistant>",
            "<tool>",
            "<tool_result>",
        ],
    )

    print("Step 3: Verifying trained tokenizer...")
    sp = spm.SentencePieceProcessor(model_file=str(MODEL_PREFIX.with_suffix(".model")))
    vocab = sp.vocab_size()
    pad = sp.pad_id()
    unk = sp.unk_id()
    bos = sp.bos_id()
    eos = sp.eos_id()

    print(f"vocab: {vocab}")
    print(f"pad: {pad} unk: {unk} bos: {bos} eos: {eos}")

    if vocab != 8192:
        raise ValueError(f"Expected vocab_size 8192, got {vocab}")
    if (pad, unk, bos, eos) != (0, 1, 2, 3):
        raise ValueError(f"Special IDs mismatch: {(pad, unk, bos, eos)}")

    print("SUCCESS: 8192 vocabulary tokenizer is trained and verified.")


if __name__ == "__main__":
    run_pipeline()
