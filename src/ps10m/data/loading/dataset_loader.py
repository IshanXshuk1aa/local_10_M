from __future__ import annotations

import json
from pathlib import Path

from ps10m.data.schema import DataRecord


def load_jsonl(
    path: str | Path,
) -> list[DataRecord]:
    """Load DataRecord objects from a JSONL file."""

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(path)

    records: list[DataRecord] = []

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        for line_number, line in enumerate(
            file,
            start=1,
        ):
            line = line.strip()

            if not line:
                continue

            try:
                data = json.loads(line)

                records.append(
                    DataRecord(
                        text=data["text"],
                        source=data.get(
                            "source",
                            "unknown",
                        ),
                        task=data.get(
                            "task",
                            "general",
                        ),
                        metadata=data.get(
                            "metadata"
                        ),
                    )
                )

            except (json.JSONDecodeError, KeyError) as exc:
                raise ValueError(
                    f"Invalid record at line "
                    f"{line_number}: {exc}"
                ) from exc

    return records


def save_jsonl(
    records: list[DataRecord],
    path: str | Path,
) -> None:
    """Save DataRecord objects as JSONL."""

    path = Path(path)
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
    ) as file:
        for record in records:
            json.dump(
                {
                    "text": record.text,
                    "source": record.source,
                    "task": record.task,
                    "metadata": record.metadata,
                },
                file,
                ensure_ascii=False,
            )

            file.write("\n")

