from __future__ import annotations

import json
from pathlib import Path
import sys

# Ensure scripts/data is accessible
SCRIPTS_DIR = Path(__file__).resolve().parents[3] / "scripts" / "data"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from clean_code_dataset import clean_dataset_file, clean_record, normalize_code_text
from split_code_dataset import split_dataset


def test_normalize_code_text_preserves_indentation():
    raw = "    def foo():\n        x = 1\r\n        return x   \n\n"
    normalized = normalize_code_text(raw)
    lines = normalized.split("\n")
    assert lines[0] == "    def foo():"
    assert lines[1] == "        x = 1"
    assert lines[2] == "        return x"


def test_clean_record_removes_invalid():
    assert clean_record({}) is None
    assert clean_record({"text": ""}) is None
    assert clean_record({"prompt": "hi", "completion": ""}) is None


def test_clean_and_split_pipeline(tmp_path: Path):
    raw_path = tmp_path / "raw.jsonl"
    clean_path = tmp_path / "clean.jsonl"
    splits_dir = tmp_path / "splits"

    records = [
        {"prompt": f"prompt {i}", "completion": f"def func_{i}(): return {i}"}
        for i in range(10)
    ]
    # Add a duplicate
    records.append(records[0])
    # Add invalid
    records.append({"bad_key": 123})

    with raw_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    stats = clean_dataset_file(raw_path, clean_path)
    assert stats["total"] == 12
    assert stats["duplicates"] == 1
    assert stats["invalid"] == 1
    assert stats["cleaned"] == 10

    counts = split_dataset(
        input_path=clean_path,
        output_dir=splits_dir,
        train_ratio=0.8,
        val_ratio=0.1,
        test_ratio=0.1,
        seed=42,
    )

    assert counts["train"] + counts["validation"] + counts["test"] == 10
    assert (splits_dir / "train.jsonl").exists()
    assert (splits_dir / "validation.jsonl").exists()
    assert (splits_dir / "test.jsonl").exists()
