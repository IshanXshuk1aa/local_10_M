from __future__ import annotations

from typing import Any

from ps10m.data.schema import DataRecord


def format_record(
    text: str,
    source: str = "unknown",
    task: str = "general",
    metadata: dict[str, Any] | None = None,
) -> DataRecord:
    """
    Convert raw text into the canonical PS-10M record format.
    """

    return DataRecord(
        text=text,
        source=source,
        task=task,
        metadata=metadata,
    )


def format_instruction_example(
    instruction: str,
    response: str,
    source: str = "unknown",
    task: str = "general",
) -> DataRecord:
    """
    Format an instruction/response example.

    The format is intentionally simple and tokenizer-independent.
    """

    if not instruction.strip():
        raise ValueError("instruction cannot be empty")

    if not response.strip():
        raise ValueError("response cannot be empty")

    text = (
        "<|user|>\n"
        f"{instruction.strip()}\n"
        "<|assistant|>\n"
        f"{response.strip()}"
    )

    return DataRecord(
        text=text,
        source=source,
        task=task,
    )


def format_chat_example(
    messages: list[dict[str, str]],
    source: str = "unknown",
    task: str = "general",
) -> DataRecord:
    """Convert a chat message list into training text."""

    if not messages:
        raise ValueError("messages cannot be empty")

    sections: list[str] = []

    for message in messages:
        role = message.get("role")
        content = message.get("content")

        if not role or not content:
            raise ValueError(
                "each message requires role and content"
            )

        sections.append(
            f"<|{role}|>\n{content.strip()}"
        )

    return DataRecord(
        text="\n".join(sections),
        source=source,
        task=task,
    )

