from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def split_dataset(
    input_path: Path,
    output_dir: Path,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> dict[str, int]:
    """Split a cleaned JSONL file into train, validation, and test splits."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-4:
        raise ValueError(f"Ratios must sum to 1.0, got {total_ratio}")

    output_dir.mkdir(parents=True, exist_ok=True)

    records: list[str] = []
    with input_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(line)

    if not records:
        raise ValueError(f"No records found in {input_path}")

    rng = random.Random(seed)
    rng.shuffle(records)

    total_count = len(records)
    train_end = max(1, int(total_count * train_ratio))
    val_end = min(total_count - 1, train_end + max(1, int(total_count * val_ratio))) if total_count > 2 else train_end

    train_records = records[:train_end]
    val_records = records[train_end:val_end]
    test_records = records[val_end:]

    # Fallback for very small datasets
    if not val_records and total_count >= 2:
        val_records = [train_records.pop()]
    if not test_records and total_count >= 3:
        test_records = [train_records.pop()]

    splits = {
        "train": train_records,
        "validation": val_records,
        "test": test_records,
    }

    counts: dict[str, int] = {}
    for name, split_lines in splits.items():
        out_file = output_dir / f"{name}.jsonl"
        with out_file.open("w", encoding="utf-8") as out_f:
            for line in split_lines:
                out_f.write(line + "\n")
        counts[name] = len(split_lines)

    return counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Split dataset into train, validation, and test.")
    parser.add_argument("--input", "-i", type=Path, required=True, help="Input cleaned JSONL")
    parser.add_argument("--output-dir", "-o", type=Path, required=True, help="Output splits directory")
    parser.add_argument("--train-ratio", type=float, default=0.8, help="Train ratio")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Validation ratio")
    parser.add_argument("--test-ratio", type=float, default=0.1, help="Test ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    counts = split_dataset(
        input_path=args.input,
        output_dir=args.output_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )
    print(
        f"Splits generated at {args.output_dir}: "
        f"train={counts['train']}, validation={counts['validation']}, test={counts['test']}"
    )


if __name__ == "__main__":
    main()
