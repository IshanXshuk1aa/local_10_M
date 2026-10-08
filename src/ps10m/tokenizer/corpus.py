from pathlib import Path
from typing import Iterable


def normalize_text(text: str) -> str:
    """Normalize text before tokenizer training."""

    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    return text.strip()


def read_text_file(path: Path) -> Iterable[str]:
    """Yield normalized lines from a text file."""

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:

        for line in file:
            normalized = normalize_text(line)

            if normalized:
                yield normalized


def prepare_corpus(
    input_paths: list[Path],
    output_path: Path,
) -> int:
    """
    Combine source text files into a tokenizer corpus.

    Returns the number of written lines.
    """

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    line_count = 0

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as output:

        for input_path in input_paths:

            for line in read_text_file(input_path):

                output.write(line)
                output.write("\n")

                line_count += 1

    return line_count