from pathlib import Path

from ps10m.tokenizer.corpus import prepare_corpus


PROJECT_ROOT = Path(__file__).resolve().parents[2]

SOURCE_DIR = (
    PROJECT_ROOT
    / "data"
    / "raw"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "tokenizer"
    / "corpus.txt"
)


input_files = list(
    SOURCE_DIR.glob("*.txt")
)

if not input_files:
    raise RuntimeError(
        f"No .txt files found in {SOURCE_DIR}"
    )


count = prepare_corpus(
    input_files,
    OUTPUT_PATH,
)

print(
    f"Prepared tokenizer corpus: {count} lines"
)