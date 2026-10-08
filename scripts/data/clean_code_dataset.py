from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any


def normalize_code_text(text: str) -> str:
    """
    Normalize line endings and whitespace while strictly preserving code indentation.
    """
    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Preserve indentation: strip trailing whitespace per line, but keep leading whitespace
    lines = [line.rstrip() for line in text.split("\n")]

    # Strip empty leading and trailing lines
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()

    return "\n".join(lines)


def is_valid_record(record: dict[str, Any]) -> bool:
    """Validate that a record contains usable code content."""
    if not isinstance(record, dict):
        return False

    if "text" in record:
        text = record["text"]
        if not isinstance(text, str) or len(text.strip()) < 5:
            return False
        return True

    if "code" in record:
        code = record["code"]
        if not isinstance(code, str) or len(code.strip()) < 5:
            return False
        return True

    if "prompt" in record and "completion" in record:
        prompt = record["prompt"]
        completion = record["completion"]
        if not isinstance(prompt, str) or not isinstance(completion, str):
            return False
        if len(prompt.strip()) < 3 or len(completion.strip()) < 3:
            return False
        return True

    return False


def clean_record(record: dict[str, Any]) -> dict[str, Any] | None:
    """Clean a single record, preserving indentation and removing empty/invalid items."""
    if not is_valid_record(record):
        return None

    cleaned: dict[str, Any] = {}

    if "text" in record:
        cleaned["text"] = normalize_code_text(str(record["text"]))
        if not cleaned["text"].strip():
            return None
    elif "code" in record:
        cleaned["code"] = normalize_code_text(str(record["code"]))
        if not cleaned["code"].strip():
            return None
    elif "prompt" in record and "completion" in record:
        cleaned["prompt"] = str(record["prompt"]).strip()
        cleaned["completion"] = normalize_code_text(str(record["completion"]))
        if not cleaned["prompt"] or not cleaned["completion"].strip():
            return None

    for key, val in record.items():
        if key not in ("text", "code", "prompt", "completion"):
            cleaned[key] = val

    return cleaned


def record_hash(record: dict[str, Any]) -> str:
    """Compute a deterministic hash for deduplication."""
    key_content = ""
    if "text" in record:
        key_content = record["text"]
    elif "code" in record:
        key_content = record["code"]
    elif "prompt" in record and "completion" in record:
        key_content = f"{record['prompt']}|||{record['completion']}"
    return hashlib.sha256(key_content.encode("utf-8")).hexdigest()


def clean_dataset_file(input_path: Path, output_path: Path) -> dict[str, int]:
    """Clean and deduplicate a JSONL dataset file."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    seen_hashes: set[str] = set()
    total_records = 0
    cleaned_records = 0
    duplicate_records = 0
    invalid_records = 0

    with input_path.open("r", encoding="utf-8") as in_f, output_path.open(
        "w", encoding="utf-8"
    ) as out_f:
        for line_num, line in enumerate(in_f, start=1):
            line = line.strip()
            if not line:
                continue
            total_records += 1

            try:
                raw_record = json.loads(line)
            except json.JSONDecodeError:
                invalid_records += 1
                continue

            cleaned = clean_record(raw_record)
            if cleaned is None:
                invalid_records += 1
                continue

            h = record_hash(cleaned)
            if h in seen_hashes:
                duplicate_records += 1
                continue

            seen_hashes.add(h)
            out_f.write(json.dumps(cleaned, ensure_ascii=False) + "\n")
            cleaned_records += 1

    stats = {
        "total": total_records,
        "cleaned": cleaned_records,
        "duplicates": duplicate_records,
        "invalid": invalid_records,
    }
    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean and deduplicate code dataset.")
    parser.add_argument("--input", "-i", type=Path, required=True, help="Input JSONL path")
    parser.add_argument("--output", "-o", type=Path, required=True, help="Output JSONL path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stats = clean_dataset_file(args.input, args.output)
    print(
        f"Cleaning complete: {stats['cleaned']} kept, "
        f"{stats['duplicates']} duplicates removed, "
        f"{stats['invalid']} invalid removed (total: {stats['total']})."
    )


if __name__ == "__main__":
    main()
